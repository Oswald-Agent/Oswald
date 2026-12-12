"""Interactive and machine-readable entry points for local Oswald."""

import argparse
import asyncio
import json
import math
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Never

from pydantic import ValidationError
from structlog.typing import EventDict

from oswald.config import load_user_model_config
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.orchestrator.pipeline import (
    CheckpointRecoveryError,
    Orchestrator,
    RunInUseError,
    RunResult,
    SavedRunChangedError,
    pending_plan,
)
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.services.interactive import ExecutionError
from oswald.core.services.runtime import RuntimeOptions, build_orchestrator
from oswald.core.vcs.exceptions import WorktreeError
from oswald.observability.logging import configure_logging


def _options(args: argparse.Namespace) -> RuntimeOptions:
    return RuntimeOptions(
        repo=Path(args.repo),
        folder=getattr(args, "folder", False),
        output=Path(args.output).resolve(),
        base_ref=getattr(args, "base_ref", None),
        image=args.image,
        network_disabled=bool(getattr(args, "disable_network", False))
        and not getattr(args, "allow_network", False),
        wheelhouse=getattr(args, "wheelhouse", None),
        python_runner=getattr(args, "python_runner", None),
        stage_timeout=args.stage_timeout,
        progress_interval=getattr(args, "progress_interval", 10),
        plan=args.plan,
        planner=args.planner,
        user_models=load_user_model_config()
        if getattr(args, "request", None) is not None
        else None,
    )


def _emit(outcome: str, code: int, **fields: Any) -> int:
    result: dict[str, Any] = {
        "status": "CANCELLED" if outcome == "CANCELLED" else "FAILED",
        "stage": None,
        "task_id": None,
        "reason": "",
        "report_path": None,
        "input_required": None,
        "plan": None,
        "questions": [],
        "error": None,
    }
    result.update(fields)
    print(json.dumps({"outcome": outcome, **result}, indent=2))
    return code


def _error(error_code: str, message: str, *, exit_code: int = 1, task_id: str | None = None) -> int:
    print(message, file=sys.stderr)
    return _emit(
        "FAILURE",
        exit_code,
        task_id=task_id,
        reason=message,
        error={"code": error_code, "message": message},
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.print_usage(sys.stderr)
        raise SystemExit(_error("usage", message, exit_code=2))


async def run(args: argparse.Namespace) -> int:
    completed_id: str | None = None
    result: RunResult | None = None
    requested_id = getattr(args, "task_id", None)

    def capture(event: EventDict) -> None:
        nonlocal completed_id
        if event.get("event") == "run.completed":
            task_id = event.get("task_id")
            if isinstance(task_id, str) and re.fullmatch(r"[0-9a-f]{32}", task_id):
                completed_id = task_id

    try:
        options = _options(args)
        store = FileSystemArtifactStore(options.output)
        with (
            redirect_stdout(sys.stderr),
            configure_logging(
                options.output,
                verbose=getattr(args, "verbose", False),
                on_event=capture,
                console_output=True,
            ),
        ):
            if args.request == "cancel":
                result = await Orchestrator.cancel_pending_plan(options.output, args.task_id, store)
            else:
                orchestrator = await asyncio.to_thread(build_orchestrator, options)
                if getattr(args, "task_id", None):
                    result = await orchestrator.continue_task(
                        args.task_id,
                        image=options.image,
                        clarification=getattr(args, "clarification", None),
                        require_plan_approval=True,
                        approval_token=getattr(args, "approve", None),
                        auto_approve_plan=getattr(args, "auto_approve", False),
                        network_disabled=(
                            options.network_disabled
                            if getattr(args, "allow_network", False)
                            or getattr(args, "disable_network", False)
                            else None
                        ),
                    )
                else:
                    result = await orchestrator.run(
                        args.request,
                        base_ref=options.base_ref,
                        require_plan_approval=not getattr(args, "auto_approve", False),
                    )
            pending = await pending_plan(result, store)
    except asyncio.CancelledError:
        fields: dict[str, Any] = {"reason": "Interrupted."}
        if completed_id is not None:
            fields["task_id"] = completed_id
            try:
                directory = Orchestrator.saved_report_dir(options.output, completed_id)
                cancelled = await Orchestrator.read_run(directory)
                if cancelled.status == "CANCELLED":
                    fields = _report_fields(cancelled, options.output)
            except (OSError, ValueError):
                pass
        return _emit("CANCELLED", 130, **fields)
    except RunInUseError as exc:
        return _error("busy", str(exc), task_id=requested_id)
    except SavedRunChangedError as exc:
        return _error("stale_checkpoint", str(exc), task_id=requested_id)
    except (CheckpointRecoveryError, WorktreeError) as exc:
        if result is not None:
            print(str(exc), file=sys.stderr)
            return _emit(
                "FAILURE",
                1,
                **_report_fields(result, options.output),
                error={"code": "recovery_required", "message": str(exc)},
            )
        return _error("recovery_required", str(exc), task_id=requested_id)
    except ValidationError as exc:
        locations = ", ".join(
            ".".join(map(str, entry["loc"]))
            for entry in exc.errors(include_input=False, include_context=False)
        )
        return _error("invalid_configuration", f"Check the local runtime settings ({locations}).")
    except (OSError, ValueError, ImportError, SandboxError, ExecutionError) as exc:
        return _error("execution_error", str(exc), task_id=requested_id)
    except Exception as exc:
        return _error(
            "execution_error",
            f"Local execution failed ({type(exc).__name__}). Check the runtime settings and logs.",
        )

    fields = _report_fields(result, options.output)
    if result.status == "CANCELLED":
        return _emit("CANCELLED", 130, **fields)
    if result.cleanup_errors:
        return _emit(
            "FAILURE",
            1,
            **fields,
            error={"code": "recovery_required", "message": result.reason},
        )
    if result.status == "SUCCEEDED":
        return _emit("SUCCESS", 0, **fields)
    if pending is None:
        return _emit(
            "FAILURE", 1, **fields, error={"code": "execution_failed", "message": result.reason}
        )
    if pending.spec.open_questions:
        return _emit(
            "INPUT_REQUIRED",
            3,
            **fields,
            input_required="clarification",
            questions=pending.spec.open_questions,
        )
    return _emit(
        "INPUT_REQUIRED",
        3,
        **fields,
        input_required="plan_approval",
        plan={
            "path": str(store.path_for(pending.ref)),
            "version": pending.ref.version,
            "sha256": pending.ref.sha256,
            "approval_token": pending.approval_token,
        },
    )


def _report_fields(result: RunResult, output: Path) -> dict[str, Any]:
    fields = result.model_dump(mode="json", exclude={"network_disabled"})
    report = output / result.task_id / "run.json"
    fields["report_path"] = (
        str(report)
        if report.is_file()
        and not any(message.startswith("report:") for message in result.cleanup_errors)
        else None
    )
    if result.cleanup_errors:
        print(
            f"Run cleanup/persistence error ({result.task_id}): {'; '.join(result.cleanup_errors)}",
            file=sys.stderr,
        )
        if result.patch_path:
            print(f"Recoverable patch: {result.patch_path}", file=sys.stderr)
        if result.workspace_root:
            print(f"Workspace path: {result.workspace_root}", file=sys.stderr)
    return fields


def _progress_interval(value: str) -> float:
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0:
        raise argparse.ArgumentTypeError("Progress interval must be finite and positive")
    return interval


def main() -> int:
    parser = _Parser(description="Run the bounded Planner -> Coder -> Tester -> Reviewer pipeline")
    parser.add_argument(
        "request",
        nargs="?",
        help="Task request, continue to resume, or cancel to reject a saved plan",
    )
    parser.add_argument("--repo", default=".", help="Workspace folder (default: current directory)")
    parser.add_argument(
        "--base-ref",
        help="Git commit, branch, or tag to use instead of the default workspace snapshot",
    )
    parser.add_argument("--output", default=".oswald/runs")
    parser.add_argument(
        "--folder",
        action="store_true",
        help="Snapshot exactly --repo including uncommitted files, ignoring any enclosing repository",
    )
    parser.add_argument(
        "--stats",
        metavar="TASK_ID",
        help="Display timing and verification for a saved invocation without starting a model",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Prebuilt dependency image; new runs default to python:3.12-slim, continue reuses the saved image",
    )
    network = parser.add_mutually_exclusive_group()
    network.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow outbound network access during dependency setup (default; container is isolated before coder/tester)",
    )
    network.add_argument(
        "--disable-network",
        action="store_true",
        help="Use only local images and wheels; start the sandbox with --network none",
    )
    parser.add_argument(
        "--wheelhouse", type=Path, help="Read-only directory of wheels for offline setup"
    )
    parser.add_argument(
        "--python-runner", choices=("pytest", "unittest"), help="Override Python runner detection"
    )
    parser.add_argument("--stage-timeout", type=float, default=1800)
    parser.add_argument(
        "--progress-interval",
        type=_progress_interval,
        default=10,
        help="Seconds between progress logs during quiet agent operations (default: 10)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Include provider request debug logs"
    )
    planner = parser.add_mutually_exclusive_group()
    planner.add_argument(
        "--plan",
        help="Use a saved plan JSON with base_commit and spec instead of the default Planner",
    )
    planner.add_argument(
        "--planner",
        help="Override Planner with module:function; factory receives isolated workspace Path",
    )
    parser.add_argument(
        "--clarification",
        default=None,
        help="Human clarification input to resolve Planner open questions on task continuation",
    )
    parser.add_argument("--approve", metavar="VERSION:SHA256", help="Approve the exact saved plan")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Run a newly generated plan without pausing for approval",
    )
    parser.add_argument("task_id", nargs="?", help="Saved task ID for continue or cancel")
    args = parser.parse_args()
    if args.stats:
        if args.request or args.task_id:
            parser.error("--stats takes only a task ID and --output")
        try:
            result = asyncio.run(
                Orchestrator.read_run(Orchestrator.saved_report_dir(Path(args.output), args.stats))
            )
        except (OSError, ValueError, CheckpointRecoveryError) as exc:
            return _error("stats", str(exc))
        from oswald.cli.stats import dashboard

        print(dashboard(result))
        return 0
    if args.folder and args.base_ref is not None:
        parser.error("--folder and --base-ref are mutually exclusive")
    if args.request in {"continue", "cancel"} and args.folder:
        parser.error("Saved runs retain their workspace")
    if args.request in {"continue", "cancel"}:
        if not args.task_id:
            parser.error(f"{args.request} requires a task ID")
        if not re.fullmatch(r"[0-9a-f]{32}", args.task_id):
            parser.error("Expected the task ID printed by the orchestrator")
    elif args.task_id:
        parser.error("a task ID is only accepted after continue or cancel")
    if args.clarification is not None and (
        args.request != "continue" or not args.clarification.strip()
    ):
        parser.error("--clarification requires continue with a non-blank answer")
    if args.approve is not None:
        if args.request != "continue" or not re.fullmatch(
            r"[1-9][0-9]*:[0-9a-f]{64}", args.approve
        ):
            parser.error("--approve requires continue and a VERSION:SHA256 approval token")
        if args.clarification is not None or args.auto_approve:
            parser.error("--approve cannot be combined with --clarification or --auto-approve")
    if args.auto_approve and (
        args.request in {None, "cancel"}
        or (args.request == "continue" and args.clarification is None)
    ):
        parser.error("--auto-approve requires a new request or continue --clarification")
    if args.request is not None and not args.request.strip():
        parser.error("a task request must not be blank")
    if args.request is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("a task request is required outside an interactive terminal")
        from oswald.cli.tui.app import OswaldApp
        from oswald.core.services.local import LocalExecution

        app = OswaldApp(LocalExecution(_options(args), verbose=args.verbose))
        app.run()
        return app.return_code or 0
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return _emit("CANCELLED", 130, reason="Interrupted.")


if __name__ == "__main__":
    raise SystemExit(main())
