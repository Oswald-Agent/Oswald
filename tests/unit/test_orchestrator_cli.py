"""CLI argument handling, production composition, and machine-readable outcome."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from oswald.cli.__main__ import main, run
from oswald.core.agents.coder import CoderAgent
from oswald.core.agents.reviewer import ReviewerAgent
from oswald.core.agents.tester import TesterAgent
from oswald.core.orchestrator import PlannerAdapter, RunResult
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig
from oswald.core.services.runtime import SavedPlanPlanner
from oswald.core.vcs.workspace import FakeWorkspaceDiff


@pytest.fixture(autouse=True)
def _bypass_preflight_in_cli_unit_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub preflight_check in CLI composition tests that run without Docker or API keys."""
    monkeypatch.setattr("oswald.core.services.runtime.preflight_check", lambda *a, **kw: None)


def test_cli_defaults_to_real_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald", "Do something"])
    with patch("oswald.cli.__main__.run", new_callable=AsyncMock, return_value=0) as execute:
        assert main() == 0
    args = execute.call_args.args[0]
    assert args.plan is None and args.planner is None
    assert args.stage_timeout == 1800
    assert args.allow_network is False


def test_cli_allow_network_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald", "Do something", "--allow-network"])
    with patch("oswald.cli.__main__.run", new_callable=AsyncMock, return_value=0) as execute:
        assert main() == 0
    args = execute.call_args.args[0]
    assert args.allow_network is True


def test_cli_image_override_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald", "Do something", "--image", "custom/toolchain:v1"])
    with patch("oswald.cli.__main__.run", new_callable=AsyncMock, return_value=0) as execute:
        assert main() == 0
    args = execute.call_args.args[0]
    assert args.image == "custom/toolchain:v1"


async def test_cli_forwards_explicit_image_to_orchestrator(tmp_path: Path) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image="custom/toolchain:test",
        stage_timeout=60,
        request="Test request",
        base_ref="HEAD",
    )
    result = RunResult(
        task_id="test-task",
        status="SUCCEEDED",
        stage="reviewer",
        reason="ok",
        attempts=1,
    )
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(return_value=result)
        code = await run(args)
    assert code == 0
    assert pipeline.call_args.kwargs.get("image") == "custom/toolchain:test"


async def test_cli_forwards_none_image_when_omitted(tmp_path: Path) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image=None,
        stage_timeout=60,
        request="Test request",
        base_ref="HEAD",
    )
    result = RunResult(
        task_id="test-task",
        status="SUCCEEDED",
        stage="reviewer",
        reason="ok",
        attempts=1,
    )
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(return_value=result)
        code = await run(args)
    assert code == 0
    assert pipeline.call_args.kwargs.get("image") is None


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("saved_plan", [False, True])
async def test_cli_composes_real_agents_and_returns_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    success: bool,
    saved_plan: bool,
) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=str(tmp_path / "plan.json") if saved_plan else None,
        planner=None,
        image="python:3.12-slim",
        stage_timeout=60,
        request="Fix value",
        base_ref="HEAD",
    )
    result = RunResult(
        task_id="test",
        status="SUCCEEDED" if success else "STOPPED",
        stage="reviewer",
        reason="result",
        attempts=1,
    )
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(return_value=result)
        code = await run(args)
    assert code == (0 if success else 1)
    assert json.loads(capsys.readouterr().out)["status"] == result.status
    factory = pipeline.call_args.args[3]
    runtime = FakeSandboxRuntime(SandboxConfig(task_id="test", workspace_path=tmp_path))
    agents = factory(tmp_path, runtime, FakeWorkspaceDiff())
    if saved_plan:
        assert isinstance(agents.planner, SavedPlanPlanner)
    else:
        assert isinstance(agents.planner, PlannerAdapter)
        assert agents.planner.agent.workspace_root == tmp_path
        assert agents.planner.agent.llm is agents.coder.llm
        assert agents.planner.agent.model
    assert isinstance(agents.coder, CoderAgent)
    assert isinstance(agents.tester, TesterAgent)
    assert isinstance(agents.reviewer, ReviewerAgent)
    assert agents.coder.workspace_root == agents.tester.workspace_root == tmp_path
    assert agents.coder.sandbox is agents.tester.sandbox is runtime


def test_cli_continue_requires_task_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald", "continue"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.parametrize("image", [None, "project:prepared"])
async def test_cli_continue_dispatches_task_id(tmp_path: Path, image: str | None) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image=image,
        stage_timeout=60,
        request="continue",
        task_id="abc",
    )
    result = RunResult(task_id="abc", status="SUCCEEDED", stage="reviewer", reason="ok", attempts=1)
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.continue_task = AsyncMock(return_value=result)
        assert await run(args) == 0
        call = pipeline.return_value.continue_task.await_args
        assert call.args == ("abc",)
        assert call.kwargs["image"] == image
        assert call.kwargs["require_plan_approval"] is True
        pipeline.return_value.run.assert_not_called()


async def test_cli_continue_forwards_clarification(tmp_path: Path) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image="project:prepared",
        stage_timeout=60,
        request="continue",
        task_id="abc",
        clarification="Use port 8080",
    )
    result = RunResult(task_id="abc", status="SUCCEEDED", stage="reviewer", reason="ok", attempts=1)
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.continue_task = AsyncMock(return_value=result)
        assert await run(args) == 0
        call = pipeline.return_value.continue_task.await_args
        assert call.args == ("abc",)
        assert call.kwargs["image"] == "project:prepared"
        assert call.kwargs["clarification"] == "Use port 8080"
        assert call.kwargs["require_plan_approval"] is True


@pytest.mark.parametrize(
    "allow_network, disable_network, expected_network_disabled",
    [(False, False, False), (True, False, False), (False, True, True)],
)
async def test_cli_forwards_allow_network_to_orchestrator(
    tmp_path: Path, allow_network: bool, disable_network: bool, expected_network_disabled: bool
) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image=None,
        stage_timeout=60,
        request="Test task",
        base_ref="HEAD",
        allow_network=allow_network,
        disable_network=disable_network,
    )
    result = RunResult(task_id="abc", status="SUCCEEDED", stage="reviewer", reason="ok", attempts=1)
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(return_value=result)
        assert await run(args) == 0
        assert pipeline.call_args.kwargs["network_disabled"] is expected_network_disabled


def test_cli_does_not_open_tui_without_a_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    capture = capsys.readouterr()
    assert json.loads(capture.out)["error"]["code"] == "usage"
    assert "a task request is required outside an interactive terminal" in capture.err


async def test_cli_surfaces_report_persistence_failure_with_recoverable_candidate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image=None,
        stage_timeout=60,
        request="Test task",
        base_ref="HEAD",
    )
    result = RunResult(
        task_id="abc",
        status="FAILED",
        stage="reviewer",
        reason="Report write failed: disk full",
        attempts=1,
        workspace_root=str(tmp_path / "wt"),
        patch_path=str(tmp_path / "final.patch"),
        cleanup_errors=[
            "report: disk full",
            f"worktree retained at {tmp_path / 'wt'}",
            f"recoverable candidate: {tmp_path / 'run-candidate.json'}",
        ],
    )
    with patch("oswald.core.services.runtime.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(return_value=result)
        assert await run(args) == 1

    captured = capsys.readouterr()
    assert "report: disk full" in captured.err
    assert str(tmp_path / "final.patch") in captured.err
    assert str(tmp_path / "wt") in captured.err


@pytest.mark.parametrize("auto_approve", [False, True])
def test_cli_machine_readable_results(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    auto_approve: bool,
) -> None:
    from oswald.core.artifacts.models import PlanSpec
    from oswald.core.artifacts.storage import FileSystemArtifactStore

    output = tmp_path / "runs"
    task_id = "a" * 32
    store = FileSystemArtifactStore(output)

    async def start(
        request: str, *, base_ref: str | None, require_plan_approval: bool
    ) -> RunResult:
        assert require_plan_approval is not auto_approve
        print("Custom Planner progress")
        spec = PlanSpec(task_id=task_id, summary="Test", content=request)
        ref = await store.save(task_id, "spec", spec)
        return RunResult(
            task_id=task_id,
            status="STOPPED" if require_plan_approval else "SUCCEEDED",
            stage="planner" if require_plan_approval else "reviewer",
            reason="result",
            attempts=0,
            artifacts=[ref],
            stop_kind="plan_approval" if require_plan_approval else None,
        )

    args = ["oswald", "Task", "--output", str(output)]
    if auto_approve:
        args += ["--auto-approve"]
    monkeypatch.setattr(sys, "argv", args)
    with patch("oswald.cli.__main__.build_orchestrator") as build:
        build.return_value.run = start
        assert main() == (0 if auto_approve else 3)
    capture = capsys.readouterr()
    assert "Custom Planner progress" in capture.err
    result = json.loads(capture.out)
    if auto_approve:
        assert result["outcome"] == "SUCCESS"
    else:
        assert result["input_required"] == "plan_approval"
        checkpoint = result["plan"]
        assert checkpoint["approval_token"] == f"{checkpoint['version']}:{checkpoint['sha256']}"
        assert json.loads(Path(checkpoint["path"]).read_text())["content"] == "Task"


@pytest.mark.parametrize(
    ("exception", "error_code"),
    [(ValueError("bad local settings"), "execution_error"), (KeyboardInterrupt(), None)],
)
def test_cli_emits_startup_and_interrupt_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    exception: BaseException,
    error_code: str | None,
) -> None:
    monkeypatch.setattr(sys, "argv", ["oswald", "Task", "--output", str(tmp_path)])
    # Inject interruption before the async runner starts, as can happen before a run ID exists.
    if error_code is None:
        with patch("oswald.cli.__main__.run", side_effect=exception):
            assert main() == 130
        result = json.loads(capsys.readouterr().out)
        assert result["outcome"] == "CANCELLED"
    else:
        with patch("oswald.cli.__main__.build_orchestrator", side_effect=exception):
            assert main() == 1
        result = json.loads(capsys.readouterr().out)
        assert result["error"]["code"] == error_code
    assert result["task_id"] is None and result["report_path"] is None


def test_cli_surfaces_sandbox_preflight_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Unsupported Docker host SandboxError surfaces its diagnostic in CLI JSON and stderr."""
    diagnostic = "Unsupported Docker host configuration: daemon lacks cgroup enforcement for memory limits (--memory)."
    monkeypatch.setattr(
        sys, "argv", ["oswald", "Task", "--repo", str(tmp_path), "--output", str(tmp_path / "out")]
    )
    monkeypatch.setattr(
        "oswald.cli.__main__.build_orchestrator", lambda opts: _raising_orchestrator(diagnostic)
    )
    assert main() == 1
    capture = capsys.readouterr()
    assert diagnostic in capture.err
    result = json.loads(capture.out)
    assert result["error"]["code"] == "execution_error"
    assert result["error"]["message"] == diagnostic


def _raising_orchestrator(diagnostic: str) -> object:
    class _PreflightFailOrch:
        async def run(self, *_args: object, **_kwargs: object) -> RunResult:
            raise SandboxError(diagnostic)

    return _PreflightFailOrch()
