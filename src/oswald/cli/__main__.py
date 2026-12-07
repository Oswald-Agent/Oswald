"""Interactive and machine-readable entry points for local Oswald."""

import argparse
import asyncio
import math
import sys
from pathlib import Path
from typing import Any

from oswald.core.services.runtime import RuntimeOptions, build_orchestrator
from oswald.observability.logging import configure_logging


def _options(args: argparse.Namespace) -> RuntimeOptions:
    return RuntimeOptions(
        repo=Path(args.repo),
        output=Path(args.output),
        base_ref=getattr(args, "base_ref", None),
        image=args.image,
        network_disabled=bool(getattr(args, "disable_network", False))
        and not getattr(args, "allow_network", False),
        stage_timeout=args.stage_timeout,
        progress_interval=getattr(args, "progress_interval", 10),
        plan=args.plan,
        planner=args.planner,
    )


async def run(args: argparse.Namespace) -> int:
    orchestrator = await asyncio.to_thread(build_orchestrator, _options(args))
    if getattr(args, "task_id", None):
        kwargs: dict[str, Any] = {}
        if getattr(args, "image", None) is not None:
            kwargs["image"] = args.image
        clarification = getattr(args, "clarification", None)
        if clarification is not None:
            kwargs["clarification"] = clarification
        result = await orchestrator.continue_task(args.task_id, **kwargs)
    else:
        result = await orchestrator.run(args.request, base_ref=getattr(args, "base_ref", None))
    print(result.model_dump_json(indent=2, exclude={"network_disabled"}))
    if result.cleanup_errors:
        print(
            f"Run cleanup/persistence error ({result.task_id}): {'; '.join(result.cleanup_errors)}",
            file=sys.stderr,
        )
        if result.patch_path:
            print(f"Recoverable patch: {result.patch_path}", file=sys.stderr)
        if result.workspace_root:
            print(f"Workspace path: {result.workspace_root}", file=sys.stderr)
    return 0 if result.status == "SUCCEEDED" else 1


def _progress_interval(value: str) -> float:
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0:
        raise argparse.ArgumentTypeError("Progress interval must be finite and positive")
    return interval


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the bounded Planner → Coder → Tester → Reviewer pipeline"
    )
    parser.add_argument(
        "request", nargs="?", help="Task request, or continue to resume a saved task"
    )
    parser.add_argument("--repo", default=".", help="Workspace folder (default: current directory)")
    parser.add_argument(
        "--base-ref",
        help="Git commit, branch, or tag to use instead of the default workspace snapshot",
    )
    parser.add_argument("--output", default=".oswald/runs")
    parser.add_argument(
        "--image",
        default=None,
        help="Prebuilt dependency image; new runs default to python:3.12-slim, continue reuses the saved image",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow outbound network access during dependency setup (default; container is isolated before coder/tester)",
    )
    parser.add_argument(
        "--disable-network",
        action="store_true",
        help="Disable outbound network access from container start (--network none)",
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
    # Keep the existing request syntax; only the reserved "continue" command adds an ID.
    parser.add_argument("task_id", nargs="?", help="Saved task ID for the continue command")
    args = parser.parse_args()
    if args.request is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("a task request is required outside an interactive terminal")
        if args.clarification is not None:
            parser.error("--clarification requires continue and a task ID")
        from oswald.cli.tui.app import OswaldApp
        from oswald.core.services.local import LocalExecution

        app = OswaldApp(LocalExecution(_options(args), verbose=args.verbose))
        app.run()
        return app.return_code or 0
    if args.request == "continue":
        if not args.task_id:
            parser.error("continue requires a task ID")
    elif args.task_id:
        parser.error("a task ID is only accepted after continue")
    try:
        with configure_logging(Path(args.output), verbose=args.verbose):
            return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
