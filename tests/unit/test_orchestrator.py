"""Pipeline routing and resource ownership using real Git worktrees and stored reports."""

import asyncio

# Tiny fixture file operations are deliberately synchronous.
# ruff: noqa: ASYNC240
import json
import shutil
import subprocess
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from oswald.core.agents.coder import CoderInput
from oswald.core.agents.reviewer import ReviewerAgent, ReviewerInput
from oswald.core.agents.tester import TesterInput
from oswald.core.artifacts.models import (
    CodeChanges,
    DependencySpec,
    PlanSpec,
    ReviewVerdict,
    ReviewVerdictStatus,
    TestResults,
)
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.orchestrator import Agents, Orchestrator, PlannerInput, RunResult
from oswald.core.orchestrator.pipeline import (
    CheckpointRecoveryError,
    RunInUseError,
    SavedRunChangedError,
    editable_plan_fields,
    pending_plan,
)
from oswald.core.sandbox import DockerSandboxRuntime
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig, SandboxStatus
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.services.runtime import SavedPlanPlanner
from oswald.core.tools.coder.edit import edit_file
from oswald.core.vcs.workspace import WorkspaceDiff
from oswald.core.vcs.worktree import WorktreeManager


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_text("value = 1\n")
    git = shutil.which("git") or "git"
    for args in (
        ["init", "-b", "main"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "test@example.com"],
        ["add", "."],
        ["commit", "-m", "fixture"],
    ):
        subprocess.run([git, *args], cwd=root, check=True, capture_output=True)  # noqa: S603
    return root


class Harness:
    def __init__(self, repo: Path, output: Path) -> None:
        self.output = output
        self.events: list[str] = []
        self.inputs: list[object] = []
        self.value = 2
        self.questions = False
        self.escalated = False
        self.dependencies: list[DependencySpec] = []
        self.fail_tests = 0
        self.review_status: ReviewVerdictStatus = "APPROVED"
        self.execution_error: str | None = None
        self.crash = ""
        self.foreign = ""
        self.runtime: FakeSandboxRuntime | None = None
        self.store = FileSystemArtifactStore(output)
        self.pipeline = Orchestrator(repo, output, self.store, self.factory, self.sandbox)

    def sandbox(self, config: SandboxConfig) -> FakeSandboxRuntime:
        self.runtime = FakeSandboxRuntime(config)
        return self.runtime

    def factory(self, root: Path, sandbox: object, diff: WorkspaceDiff) -> Agents:
        async def plan(data: PlannerInput) -> PlanSpec:
            self.events.append("planner")
            self.inputs.append(data)
            if self.crash == "planner":
                raise RuntimeError("planner unavailable")
            assert data.workspace_root == root
            assert (root / "app.py").read_text() == "value = 1\n"
            return PlanSpec(
                task_id=data.task_id,
                summary="Change value",
                target_files=["app.py"],
                dependencies=self.dependencies,
                has_open_questions=self.questions,
                open_questions=["Which value?"] if self.questions else [],
                content="Set value to 2",
            )

        async def code(data: CoderInput) -> CodeChanges:
            self.events.append("coder")
            self.inputs.append(data)
            if self.crash == "coder":
                raise RuntimeError("coder unavailable")
            (root / "app.py").write_text(f"value = {self.value}\n")
            if self.escalated:
                return CodeChanges(
                    task_id=data.task_id,
                    status="ESCALATED",
                    escalation="Need help",
                    summary="Escalated",
                    content="Need help",
                )
            return CodeChanges(
                task_id="foreign" if self.foreign == "coder" else data.task_id,
                summary="Done",
                modified_files=["app.py"],
                diff=await diff.diff_since_base(data.task_id),
                content="Done",
            )

        async def test(data: TesterInput) -> TestResults:
            self.events.append("tester")
            self.inputs.append(data)
            if self.crash == "tester":
                raise RuntimeError("test runtime unavailable")
            (root / "test_app.py").write_text("assert True\n")
            failed = data.attempt <= self.fail_tests
            return TestResults(
                task_id=data.task_id,
                passed=not failed,
                exit_code=int(failed),
                tests_run=1,
                tests_failed=int(failed),
                content="test report",
                output="assert value == 2",
                execution_error=self.execution_error,
            )

        async def review(data: ReviewerInput) -> ReviewVerdict:
            self.events.append("reviewer")
            self.inputs.append(data)
            assert "test_app.py" in data.changes.diff
            if self.crash == "reviewer":
                raise RuntimeError("review unavailable")
            verdict = self.review_status
            if verdict == "CHANGES_REQUESTED" and data.attempt == 2:
                verdict = "APPROVED"
            if not data.test_results.passed and verdict == "APPROVED":
                verdict = "CHANGES_REQUESTED"
            return ReviewVerdict(
                task_id=data.task_id,
                verdict=verdict,
                summary="Review report",
                blocking_issues=[] if verdict == "APPROVED" else ["Fix behavior"],
                content="Review details",
            )

        return Agents(
            AsyncMock(run=plan), AsyncMock(run=code), AsyncMock(run=test), AsyncMock(run=review)
        )


@pytest.mark.parametrize("folder", [False, True])
async def test_review_checkpoint_resumes_exact_plan(
    repo: Path, tmp_path: Path, folder: bool
) -> None:
    if folder:
        shutil.rmtree(repo / ".git")
    h = Harness(repo, tmp_path / "reports")
    h.pipeline.network_disabled = True
    h.dependencies = [DependencySpec(ecosystem="python", package="urllib3")]
    pending = await h.pipeline.run("Change value", require_plan_approval=True)
    assert pending.stop_kind == "plan_approval"
    assert pending.status == "STOPPED"
    assert h.events == ["planner"]
    assert h.runtime is None
    assert not Path(pending.workspace_root).exists()
    plan = await pending_plan(pending, h.store)
    assert plan is not None
    output = h.output / pending.task_id
    report_before = (output / "run.json").read_bytes()
    assert await h.pipeline.continue_task(pending.task_id) == pending
    assert (output / "run.json").read_bytes() == report_before
    assert not list(output.glob("run-*.json"))

    with pytest.raises(SavedRunChangedError, match="no longer awaiting"):
        await h.pipeline.continue_task(pending.task_id, approval_token=f"99:{plan.ref.sha256}")

    # Both workspace kinds must execute with the reviewed baseline.
    (repo / "app.py").write_text("new caller changes")
    h.pipeline.network_disabled = False
    approved = await h.pipeline.continue_task(
        pending.task_id,
        approval_token=plan.approval_token,
        require_plan_approval=True,
    )
    assert approved.status == "SUCCEEDED"
    assert approved.task_id == pending.task_id and approved.base_commit == pending.base_commit
    assert h.events == ["planner", "coder", "tester", "reviewer"]
    assert isinstance(h.inputs[1], CoderInput)
    assert h.inputs[1].spec == plan.spec and h.inputs[1].attempt == 1
    assert h.runtime and h.runtime.config.network_disabled
    assert (repo / "app.py").read_text() == "new caller changes"
    with pytest.raises(SavedRunChangedError, match="no longer awaiting"):
        await h.pipeline.continue_task(pending.task_id, approval_token=plan.approval_token)


async def test_saved_plan_edit_changes_checkpoint_and_coder_input(
    repo: Path, tmp_path: Path
) -> None:
    h = Harness(repo, tmp_path / "reports")
    pending = await h.pipeline.run("Change value", require_plan_approval=True)
    original = await pending_plan(pending, h.store)
    assert original is not None
    fields = editable_plan_fields(original.spec)
    fields["tasks"] = [
        {"step": 1, "action": "modify", "target_file": "app.py", "description": "Edit the value"}
    ]

    async def save(fields_json: str) -> RunResult:
        return await Orchestrator.save_pending_plan(
            h.output,
            pending.task_id,
            h.store,
            approval_token=original_token,
            specification="Revised plan",
            fields_json=fields_json,
        )

    original_token = original.approval_token
    with pytest.raises(ValueError, match="valid JSON"):
        await save("{")
    with pytest.raises(ValueError, match="not permitted"):
        await save(json.dumps(fields | {"target_files": ["other.py"]}))
    assert await h.pipeline.continue_task(pending.task_id) == pending
    updated = await save(json.dumps(fields))
    plan = await pending_plan(updated, h.store)
    assert plan is not None and plan.ref.version > original.ref.version
    assert h.events == ["planner"] and h.runtime is None
    assert await h.pipeline.continue_task(pending.task_id) == updated
    with pytest.raises(SavedRunChangedError):
        await save(json.dumps(fields))
    with pytest.raises(SavedRunChangedError):
        await h.pipeline.continue_task(pending.task_id, approval_token=original_token)
    finished = await h.pipeline.continue_task(pending.task_id, approval_token=plan.approval_token)
    assert finished.status == "SUCCEEDED"
    coder = h.inputs[1]
    assert isinstance(coder, CoderInput)
    assert coder.spec.content == "Revised plan" and coder.spec.tasks[0].target_file == "app.py"


async def test_clarification_returns_before_plan_approval(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.questions = True
    waiting = await h.pipeline.run("Change value", require_plan_approval=True)
    assert waiting.stop_kind == "clarification"
    assert h.runtime is None
    plan = await pending_plan(waiting, h.store)
    assert plan is not None and plan.spec.open_questions == ["Which value?"]
    assert await h.pipeline.continue_task(waiting.task_id, require_plan_approval=True) == waiting
    h.questions = False
    review = await h.pipeline.continue_task(
        waiting.task_id,
        clarification="Value 2",
        require_plan_approval=True,
    )
    assert review.task_id == waiting.task_id and review.stop_kind == "plan_approval"
    assert h.runtime is None and h.events == ["planner", "planner"]
    updated = await pending_plan(review, h.store)
    assert updated is not None and updated.ref.version > plan.ref.version


@pytest.mark.parametrize("first_decision", ["approve", "cancel"])
async def test_pending_plan_decisions_are_serialized(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_decision: str,
) -> None:
    h = Harness(repo, tmp_path / "reports")
    pending = await h.pipeline.run("Change value", require_plan_approval=True)
    plan = await pending_plan(pending, h.store)
    assert plan is not None
    token = plan.approval_token
    archive = h.pipeline._archive_report
    archiving = asyncio.Event()
    release = asyncio.Event()

    async def pause_archive(path: Path, raw: str) -> None:
        archiving.set()
        await release.wait()
        await archive(path, raw)

    monkeypatch.setattr(Orchestrator, "_archive_report", staticmethod(pause_archive))

    def approve() -> Coroutine[Any, Any, RunResult]:
        return h.pipeline.continue_task(pending.task_id, approval_token=token)

    def cancel() -> Coroutine[Any, Any, RunResult]:
        return Orchestrator.cancel_pending_plan(h.output, pending.task_id, h.store)

    decision = asyncio.create_task(approve() if first_decision == "approve" else cancel())
    try:
        await asyncio.wait_for(archiving.wait(), 5)
        with pytest.raises(RunInUseError):
            await approve()
        with pytest.raises(RunInUseError):
            await cancel()
    finally:
        release.set()
        result = await decision
    if first_decision == "approve":
        assert result.status == "SUCCEEDED" and h.events.count("coder") == 1
        with pytest.raises(SavedRunChangedError):
            await cancel()
    else:
        assert result.status == "CANCELLED" and h.events == ["planner"]
        assert await cancel() == result
        with pytest.raises(SavedRunChangedError):
            await approve()
        assert await h.pipeline.continue_task(pending.task_id) == result


async def test_corrupt_plan_cannot_be_approved_or_reported_as_pending(
    repo: Path, tmp_path: Path
) -> None:
    h = Harness(repo, tmp_path / "reports")
    paused = await h.pipeline.run("Change value", require_plan_approval=True)
    plan = await pending_plan(paused, h.store)
    assert plan is not None
    h.store.path_for(plan.ref).write_text("{}")
    with pytest.raises(CheckpointRecoveryError):
        await h.pipeline.continue_task(paused.task_id, approval_token=plan.approval_token)
    assert h.events == ["planner"] and h.runtime is None


async def test_success_persists_cumulative_patch_and_lineage(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    # Dirty checkout must not contaminate the snapshot Planner sees.
    (repo / "app.py").write_text("uncommitted caller work\n")
    result = await h.pipeline.run("Change value")
    assert result.status == "SUCCEEDED"
    assert h.events == ["planner", "coder", "tester", "reviewer"]
    for agent_input in h.inputs[1:]:
        assert isinstance(agent_input, (CoderInput, TesterInput, ReviewerInput))
        assert agent_input.baseline_context == "Change value"
    patch_text = Path(result.patch_path).read_text()
    assert "+value = 2" in patch_text and "test_app.py" in patch_text
    assert (repo / "app.py").read_text() == "uncommitted caller work\n"
    assert not Path(result.workspace_root).exists()
    assert h.runtime and h.runtime.status == SandboxStatus.STOPPED
    assert len(result.artifacts) == 5
    for ref in result.artifacts:
        assert await h.store.exists(result.task_id, ref.name)
    manifest = json.loads((h.output / result.task_id / "run.json").read_text())
    assert manifest["status"] == "SUCCEEDED" and manifest["base_commit"]
    assert len(result.metrics.agents) == 4
    assert [entry.agent for entry in result.metrics.agents] == [
        "planner",
        "coder",
        "tester",
        "reviewer",
    ]
    assert all(entry.outcome == "completed" for entry in result.metrics.agents)
    assert result.metrics.elapsed_seconds > 0
    assert manifest["metrics"] == result.metrics.model_dump()


@pytest.mark.parametrize("continuation", [False, True], ids=["new-run", "saved-run"])
async def test_cli_continuation_is_busy_until_worktree_removal(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    continuation: bool,
) -> None:
    h = Harness(repo, tmp_path / "reports")
    if continuation:
        h.crash = "tester"
        saved = await h.pipeline.run("Change value")
        assert saved.status == "FAILED"
        h.crash = ""

    removing: asyncio.Future[str] = asyncio.Future()
    release = asyncio.Event()
    remove = WorktreeManager.remove_worktree

    async def pause_removal(
        manager: WorktreeManager, task_id: str, delete_branch: bool = True
    ) -> None:
        if manager.get_worktree_path(task_id).is_dir():
            removing.set_result(task_id)
            await release.wait()
        await remove(manager, task_id, delete_branch)

    monkeypatch.setattr("oswald.core.services.runtime.preflight_check", lambda *a, **kw: None)
    monkeypatch.setattr(WorktreeManager, "remove_worktree", pause_removal)
    owner = asyncio.create_task(
        h.pipeline.continue_task(saved.task_id) if continuation else h.pipeline.run("Change value")
    )
    try:
        task_id = await asyncio.wait_for(removing, timeout=20)
        report = h.output / task_id / "run.json"
        published = RunResult.model_validate_json(report.read_text())
        assert Path(published.workspace_root).is_dir()
        if continuation:
            owner.cancel()
            await asyncio.sleep(0)
            assert not owner.done()

        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        contender = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "oswald.cli",
            "continue",
            published.task_id,
            "--output",
            str(h.output),
            cwd=repo,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(contender.communicate(), timeout=20)
        finally:
            if contender.returncode is None:
                contender.kill()
                await contender.wait()
        assert contender.returncode == 1
        response = json.loads(stdout)
        assert response["outcome"] == "FAILURE" and response["error"]["code"] == "busy"
        assert response["task_id"] == published.task_id
        assert f"Task {published.task_id} is busy" in stderr.decode()
    finally:
        release.set()
        result = await owner
    assert result.status == "SUCCEEDED", result.reason
    assert not result.cleanup_errors
    assert not Path(result.workspace_root).exists()
    assert await h.pipeline.continue_task(result.task_id) == result


@pytest.mark.parametrize(
    "docker", [False, pytest.param(True, marks=pytest.mark.integration)], ids=["fake", "docker"]
)
@pytest.mark.parametrize("shared_output", [True, False], ids=["shared-root", "separate-roots"])
async def test_independent_tasks_on_one_repository(
    repo: Path, tmp_path: Path, docker: bool, shared_output: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime_type = DockerSandboxRuntime if docker else FakeSandboxRuntime
    if docker:
        executable = shutil.which("docker")
        if executable is None:
            pytest.skip("Docker CLI is unavailable")
        info = await asyncio.create_subprocess_exec(
            executable, "info", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        if await info.wait() != 0:
            pytest.skip("Docker daemon is unavailable")

    first = Harness(repo, tmp_path / "reports")
    second = Harness(repo, first.output if shared_output else tmp_path / "other-reports")
    second.value = 3
    # Give one run a different terminal outcome and ensure both still clean up.
    second.crash = "tester"
    first.pipeline.sandbox = second.pipeline.sandbox = runtime_type
    running: list[SandboxRuntime] = []
    barrier = asyncio.Barrier(2)
    start = runtime_type.start

    async def overlap(runtime: Any) -> None:
        await start(runtime)
        running.append(runtime)
        await asyncio.wait_for(barrier.wait(), timeout=30)

    monkeypatch.setattr(runtime_type, "start", overlap)
    results = await asyncio.gather(first.pipeline.run("Set two"), second.pipeline.run("Set three"))
    assert [result.status for result in results] == ["SUCCEEDED", "FAILED"], results
    assert len({result.task_id for result in results}) == 2
    assert len({result.patch_path for result in results}) == 2
    assert len({result.workspace_root for result in results}) == 2
    for harness, result in zip((first, second), results, strict=True):
        report_dir = harness.output / result.task_id
        assert RunResult.model_validate_json((report_dir / "run.json").read_text()) == result
        assert Path(result.patch_path).parent == report_dir
        assert f"+value = {harness.value}" in Path(result.patch_path).read_text()
        assert not result.cleanup_errors
        assert not Path(result.workspace_root).exists()
    assert len(running) == 2
    for runtime in running:
        assert not await runtime.is_running()
    assert (repo / "app.py").read_text() == "value = 1\n"
    assert not await WorktreeManager(repo).list_worktrees()


@pytest.mark.parametrize("source", ["tester", "reviewer"])
async def test_one_correction_gets_findings_and_reruns_both(
    repo: Path, tmp_path: Path, source: str
) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = int(source == "tester")
    h.review_status = "CHANGES_REQUESTED" if source == "reviewer" else "APPROVED"
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED" and result.attempts == 2
    assert h.events == ["planner", "coder", "tester", "reviewer", "coder", "tester", "reviewer"]
    coder_input = h.inputs[4]
    assert isinstance(coder_input, CoderInput)
    assert coder_input.attempt == 2
    assert source in {finding.source for finding in coder_input.findings}
    assert [(entry.agent, entry.attempt) for entry in result.metrics.agents] == [
        ("planner", 1),
        ("coder", 1),
        ("tester", 1),
        ("reviewer", 1),
        ("coder", 2),
        ("tester", 2),
        ("reviewer", 2),
    ]
    # The content-addressed store deduplicates identical test reports.
    assert len(await h.store.history(result.task_id, "test_results")) == (
        2 if source == "tester" else 1
    )


async def test_failing_tests_coerces_approved_reviewer_verdict_to_retry(
    repo: Path, tmp_path: Path
) -> None:
    """[PIPE-02]: When tests fail, prevent Reviewer ValueError by programmatically coercing
    any APPROVED verdict to CHANGES_REQUESTED and looping cleanly to Attempt 2."""
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = 1  # Fails on attempt 1, passes on attempt 2
    h.review_status = "APPROVED"  # Reviewer returns APPROVED despite failing tests
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    assert result.attempts == 2
    assert h.events == ["planner", "coder", "tester", "reviewer", "coder", "tester", "reviewer"]
    coder_input_2 = h.inputs[4]
    assert isinstance(coder_input_2, CoderInput)
    assert coder_input_2.attempt == 2
    assert "tester" in {f.source for f in coder_input_2.findings}
    assert "reviewer" in {f.source for f in coder_input_2.findings}


async def test_rejection_on_attempt_1_retries_and_succeeds_on_attempt_2(
    repo: Path, tmp_path: Path
) -> None:
    """[PIPE-03]: In pipeline.py, only abort on review.verdict == 'REJECTED' if attempts
    are exhausted; on earlier attempts, convert rejections into actionable findings for Attempt 2."""
    h = Harness(repo, tmp_path / "reports")
    original_agents = h.pipeline.agents

    def factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        agents = original_agents(root, runtime, diff)

        async def dynamic_review(data: ReviewerInput) -> ReviewVerdict:
            h.events.append("reviewer")
            h.inputs.append(data)
            verdict: ReviewVerdictStatus = "REJECTED" if data.attempt == 1 else "APPROVED"
            return ReviewVerdict(
                task_id=data.task_id,
                verdict=verdict,
                summary="Initial rejection" if verdict == "REJECTED" else "Approved on retry",
                blocking_issues=["Security concern"] if verdict == "REJECTED" else [],
                content="Review notes",
            )

        return Agents(agents.planner, agents.coder, agents.tester, AsyncMock(run=dynamic_review))

    h.pipeline.agents = factory
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    assert result.attempts == 2
    assert h.events == ["planner", "coder", "tester", "reviewer", "coder", "tester", "reviewer"]
    coder_input_2 = h.inputs[4]
    assert isinstance(coder_input_2, CoderInput)
    assert coder_input_2.attempt == 2
    reviewer_findings = [f for f in coder_input_2.findings if f.source == "reviewer"]
    assert any("Security concern" in f.problem for f in reviewer_findings)


async def test_correction_limit(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = 10
    result = await h.pipeline.run("Fix")
    assert result.status == "STOPPED" and result.attempts == 2 and result.stage == "tester"
    assert "Correction limit" in result.reason
    assert h.events.count("coder") == 2


@pytest.mark.parametrize(
    "mode,stage,events",
    [
        ("questions", "planner", ["planner"]),
        ("escalation", "coder", ["planner", "coder"]),
        (
            "rejection",
            "reviewer",
            ["planner", "coder", "tester", "reviewer", "coder", "tester", "reviewer"],
        ),
        ("runtime", "tester", ["planner", "coder", "tester"]),
        ("foreign", "coder", ["planner", "coder"]),
    ],
)
async def test_explicit_stops(
    repo: Path, tmp_path: Path, mode: str, stage: str, events: list[str]
) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.questions = mode == "questions"
    h.escalated = mode == "escalation"
    h.review_status = "REJECTED" if mode == "rejection" else "APPROVED"
    h.execution_error = "Docker unavailable" if mode == "runtime" else None
    h.foreign = "coder" if mode == "foreign" else ""
    result = await h.pipeline.run("Fix")
    assert result.status in {"STOPPED", "FAILED"}
    assert result.stage == stage and result.reason
    assert h.events == events
    assert not Path(result.workspace_root).exists()
    if mode == "questions":
        assert h.runtime is None
    else:
        assert h.runtime and h.runtime.status == SandboxStatus.STOPPED


@pytest.mark.parametrize("stage", ["planner", "coder", "tester", "reviewer"])
async def test_stage_exception(repo: Path, tmp_path: Path, stage: str) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.crash = stage
    result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and result.stage == stage
    assert "unavailable" in result.reason
    assert result.metrics.agents[-1].agent == stage
    assert result.metrics.agents[-1].outcome == "failed"
    if stage == "planner":
        assert h.runtime is None
    else:
        assert h.runtime and h.runtime.status == SandboxStatus.STOPPED
    assert not Path(result.workspace_root).exists()


async def test_partial_startup_still_stops(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    with (
        patch.object(FakeSandboxRuntime, "start", side_effect=RuntimeError("start failed")),
        patch.object(
            FakeSandboxRuntime,
            "stop",
            new_callable=AsyncMock,
        ) as stop,
    ):
        result = await h.pipeline.run("Fix")
    assert result.stage == "sandbox" and result.status == "FAILED"
    stop.assert_awaited_once()


async def test_failed_patch_preserves_workspace(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    original = Path.write_bytes

    def fail_patch(path: Path, data: Any) -> int:
        if path.name == "final.patch":
            raise OSError("disk full")
        return original(path, data)

    with patch.object(Path, "write_bytes", fail_patch):
        result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and "disk full" in result.reason
    assert Path(result.workspace_root).exists()


async def test_timeout_and_cancellation(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    entered = asyncio.Event()

    async def hang(_: PlannerInput) -> PlanSpec:
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    original = h.pipeline.agents
    planner_timeout = 0.1

    def factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        h.pipeline.stage_timeout = planner_timeout
        agents = original(root, runtime, diff)
        return Agents(AsyncMock(run=hang), agents.coder, agents.tester, agents.reviewer)

    h.pipeline.agents = factory
    result = await h.pipeline.run("Timeout")
    assert result.status == "FAILED" and result.stage == "planner"
    assert "TimeoutError" in result.reason
    planner_timeout = 10
    h.pipeline.stage_timeout = 10
    entered.clear()
    task = asyncio.create_task(h.pipeline.run("Cancel"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert h.runtime is None
    manifests = [json.loads(p.read_text()) for p in h.output.glob("*/run.json")]
    assert any(m["status"] == "CANCELLED" for m in manifests)


async def test_secondary_cancellation_shielded_teardown(repo: Path, tmp_path: Path) -> None:
    """[PIPE-01]: Shield teardown routines with asyncio.shield and catch BaseException so containers
    and worktrees always clean up on cancellation even when secondary cancellations occur."""
    h = Harness(repo, tmp_path / "reports")
    entered_stage = asyncio.Event()
    entered_cleanup = asyncio.Event()
    finish_cleanup = asyncio.Event()

    async def hang(_: CoderInput) -> CodeChanges:
        entered_stage.set()
        await asyncio.sleep(100)
        return CodeChanges.model_construct()

    original_stop = FakeSandboxRuntime.stop

    async def delayed_stop(runtime_self: FakeSandboxRuntime) -> None:
        entered_cleanup.set()
        await finish_cleanup.wait()
        await original_stop(runtime_self)

    base_agents = h.pipeline.agents

    def factory(r: Path, rt: SandboxRuntime, d: WorkspaceDiff) -> Agents:
        agents = base_agents(r, rt, d)
        return Agents(agents.planner, AsyncMock(run=hang), agents.tester, agents.reviewer)

    h.pipeline.agents = factory

    with patch.object(FakeSandboxRuntime, "stop", new=delayed_stop):
        task = asyncio.create_task(h.pipeline.run("Fix"))
        await entered_stage.wait()
        task.cancel()
        await entered_cleanup.wait()
        # Repeated cancellation while teardown is in flight
        task.cancel()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert h.runtime and h.runtime.status == SandboxStatus.STOPPED
    manifests = [json.loads(p.read_text()) for p in h.output.glob("*/run.json")]
    assert any(m["status"] == "CANCELLED" for m in manifests)


async def test_saved_plan_requires_snapshot_match(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "base_commit": "abc",
                "spec": {
                    "task_id": "template",
                    "summary": "Plan",
                    "content": "Plan",
                },
            }
        )
    )
    data = PlannerInput(task_id="new", request="Fix", workspace_root=tmp_path, base_commit="abc")
    assert (await SavedPlanPlanner(path).run(data)).task_id == "new"
    with pytest.raises(ValueError, match="snapshot"):
        await SavedPlanPlanner(path).run(data.model_copy(update={"base_commit": "def"}))


async def test_report_store_failure_is_reported_and_cleans_up(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    with patch.object(h.store, "save", side_effect=OSError("storage unavailable")):
        result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and result.stage == "planner"
    assert "storage unavailable" in result.reason
    assert h.runtime is None
    assert not Path(result.workspace_root).exists()


async def test_teardown_failure_is_visible_and_preserves_workspace(
    repo: Path, tmp_path: Path
) -> None:
    h = Harness(repo, tmp_path / "reports")
    with patch.object(FakeSandboxRuntime, "stop", side_effect=RuntimeError("stop failed")):
        result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and "stop failed" in result.reason
    assert Path(result.workspace_root).exists() and Path(result.patch_path).exists()
    assert result.cleanup_errors


@pytest.mark.parametrize("damaged_git", [False, True])
async def test_invalid_workspace_reports_workspace_failure(
    tmp_path: Path, damaged_git: bool
) -> None:
    root = tmp_path / "project"
    if damaged_git:
        (root / ".git").mkdir(parents=True)
    h = Harness(root, tmp_path / "reports")
    result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and result.stage == "workspace"
    assert (
        "Cannot inspect Git workspace" if damaged_git else "Workspace folder is unavailable"
    ) in (result.reason)


async def test_revalidation_rejects_constructed_invalid_artifact(
    repo: Path, tmp_path: Path
) -> None:
    h = Harness(repo, tmp_path / "reports")
    original = h.pipeline.agents

    async def invalid(data: PlannerInput) -> PlanSpec:
        return PlanSpec.model_construct(task_id=data.task_id, summary="", content="")

    def factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        agents = original(root, runtime, diff)
        return Agents(AsyncMock(run=invalid), agents.coder, agents.tester, agents.reviewer)

    h.pipeline.agents = factory
    result = await h.pipeline.run("Fix")
    assert result.status == "FAILED" and result.stage == "planner"
    assert "ValidationError" in result.reason
    assert h.events == []


async def test_tester_runtime_failure_stops_tool_loop(tmp_path: Path) -> None:
    from oswald.core.agents.tester import TesterAgent
    from oswald.core.llm.adapters.fake import FakeLLMClient
    from oswald.core.llm.types import LLMResponse, StopReason, ToolCall
    from oswald.core.sandbox.exceptions import SandboxError

    spec = PlanSpec(task_id="test", summary="Plan", target_files=["app.py"], content="Plan")
    changes = CodeChanges(
        task_id="test", summary="Done", modified_files=["app.py"], diff="patch", content="Done"
    )
    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="test",
                    name="run_test_command",
                    arguments={"command": ["python", "test_app.py"]},
                ),
            ],
        )
    )
    runtime = FakeSandboxRuntime(SandboxConfig(task_id="test", workspace_path=tmp_path))
    with patch.object(runtime, "exec_command", side_effect=SandboxError("daemon failed")):
        result = await TesterAgent(llm, runtime, tmp_path).run(
            TesterInput(task_id="test", spec=spec, changes=changes),
        )
    assert result.execution_error and "daemon failed" in result.execution_error
    assert not result.passed and llm.call_count == 1


@pytest.mark.parametrize("outcome", ["questions", "malformed", "provider_error"])
async def test_real_planner_stops_before_coder(repo: Path, tmp_path: Path, outcome: str) -> None:
    from oswald.core.agents.planner import PlannerAgent
    from oswald.core.artifacts.models import PlanSpec
    from oswald.core.llm.adapters.fake import FakeLLMClient
    from oswald.core.llm.exceptions import LLMError
    from oswald.core.orchestrator import PlannerAdapter

    h = Harness(repo, tmp_path / "reports")
    llm = FakeLLMClient()
    if outcome == "questions":
        llm.enqueue_text(
            json.dumps(
                {
                    "summary": "Clarification required",
                    "content": "Which value?",
                    "has_open_questions": True,
                    "open_questions": ["Which value?"],
                }
            )
        )
    elif outcome == "malformed":
        for _ in range(3):
            llm.enqueue_text("Not a specification")
    else:
        llm.enqueue(LLMError("provider unavailable"))
    original = h.pipeline.agents

    def factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        agents = original(root, runtime, diff)
        return Agents(
            PlannerAdapter(PlannerAgent(llm, root, model="fake/planner")),
            agents.coder,
            agents.tester,
            agents.reviewer,
        )

    h.pipeline.agents = factory
    result = await h.pipeline.run("Fix value")
    assert result.stage == "planner" and result.attempts == 0
    assert result.status == ("FAILED" if outcome == "provider_error" else "STOPPED")
    assert not h.events  # No Coder/Tester/Reviewer execution.
    assert h.runtime is None
    assert not Path(result.workspace_root).exists()
    if outcome != "provider_error":
        spec = await h.store.load_latest(result.task_id, "spec", PlanSpec)
        assert spec.has_open_questions and spec.open_questions


async def test_planner_adapter_rejects_wrong_snapshot(tmp_path: Path) -> None:
    from oswald.core.agents.planner import PlannerAgent
    from oswald.core.llm.adapters.fake import FakeLLMClient
    from oswald.core.orchestrator import PlannerAdapter

    llm = FakeLLMClient()
    planner = PlannerAdapter(PlannerAgent(llm, tmp_path, model="fake/planner"))
    data = PlannerInput(
        task_id="task", request="Fix", workspace_root=tmp_path / "other", base_commit="abc"
    )
    with pytest.raises(ValueError, match="isolated task worktree"):
        await planner.run(data)
    assert llm.call_count == 0


@pytest.mark.parametrize(
    "stage,expected",
    [
        ("coder", ["coder", "tester", "reviewer"]),
        ("tester", ["tester", "reviewer"]),
        ("reviewer", ["reviewer"]),
    ],
)
async def test_continue_retries_only_unfinished_stage(
    repo: Path, tmp_path: Path, stage: str, expected: list[str]
) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.crash = stage
    result = await h.pipeline.run("Fix")
    assert result.status == "FAILED"
    h.crash = ""
    h.events.clear()
    # A new instance models a separate CLI invocation; source HEAD may have moved.
    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, h.sandbox)
    (repo / "app.py").write_text("caller edits\n")
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED"
    assert continued.task_id == result.task_id
    assert continued.base_commit == result.base_commit
    assert h.events == expected
    assert "+value = 2" in Path(continued.patch_path).read_text()
    assert "test_app.py" in Path(continued.patch_path).read_text()
    assert (repo / "app.py").read_text() == "caller edits\n"
    assert not Path(continued.workspace_root).exists()
    assert list((h.output / result.task_id).glob("run-*.json"))


async def test_continue_after_limit_passes_saved_findings(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = 10
    result = await h.pipeline.run("Fix")
    assert result.status == "STOPPED"
    h.fail_tests = 0
    h.events.clear()
    # First continuation fails at Coder, and the next must keep its findings.
    h.crash = "coder"
    failed = await h.pipeline.continue_task(result.task_id)
    assert failed.status == "FAILED" and failed.attempts == 3
    h.crash = ""
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED" and continued.attempts == 3
    assert h.events == ["coder", "tester", "reviewer"]
    coder_input = next(x for x in reversed(h.inputs) if isinstance(x, CoderInput))
    assert {f.source for f in coder_input.findings} == {"tester", "reviewer"}


async def test_continue_execution_error_retries_tester(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.execution_error = "Docker unavailable"
    result = await h.pipeline.run("Fix")
    h.execution_error = None
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED"
    assert h.events == ["tester", "reviewer"]


async def test_continue_succeeded_is_noop(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    result = await h.pipeline.run("Fix")
    h.events.clear()
    assert await h.pipeline.continue_task(result.task_id) == result
    assert not h.events


async def test_continue_invalid_or_missing_id(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    with pytest.raises(ValueError):
        await h.pipeline.continue_task("../outside")
    with pytest.raises(FileNotFoundError):
        await h.pipeline.continue_task("0" * 32)


async def test_continue_restore_failure_preserves_patch(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.crash = "tester"
    result = await h.pipeline.run("Fix")
    patch_path = Path(result.patch_path)
    patch_path.write_text("invalid patch\n")
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "FAILED" and continued.cleanup_errors
    assert patch_path.read_text() == "invalid patch\n"
    assert not h.events
    assert Path(continued.workspace_root).exists()
    with pytest.raises(ValueError, match="cleanup"):
        await h.pipeline.continue_task(result.task_id)


async def test_continue_sandbox_failure_keeps_resume_stage(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.crash = "reviewer"
    result = await h.pipeline.run("Fix")
    h.crash = ""
    with patch.object(FakeSandboxRuntime, "start", side_effect=RuntimeError("Docker unavailable")):
        failed = await h.pipeline.continue_task(result.task_id)
    assert failed.stage == "sandbox" and failed.resume_stage == "reviewer"
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED" and h.events == ["reviewer"]


@pytest.mark.parametrize("override_image", [None, "project:prepared"])
async def test_continue_remembers_repo_and_image(
    repo: Path, tmp_path: Path, override_image: str | None
) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.pipeline.image = "project:test"
    h.crash = "tester"
    result = await h.pipeline.run("Fix")
    h.crash = ""
    h.pipeline = Orchestrator(tmp_path / "wrong-repo", h.output, h.store, h.factory, h.sandbox)
    continued = await h.pipeline.continue_task(result.task_id, image=override_image)
    assert continued.status == "SUCCEEDED"
    assert h.runtime and h.runtime.config.image == (override_image or "project:test")
    assert continued.image == (override_image or "project:test")


async def test_continue_legacy_report_and_pinned_commit(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.crash = "tester"
    result = await h.pipeline.run("Fix")
    manifest = h.output / result.task_id / "run.json"
    legacy = json.loads(manifest.read_text())
    for field in ("repo_path", "workspace_kind", "image", "resume_stage", "findings"):
        legacy.pop(field)
    manifest.write_text(json.dumps(legacy))
    (repo / "app.py").write_text("value = 999\n")
    git = shutil.which("git") or "git"
    await asyncio.to_thread(
        subprocess.run, [git, "add", "."], cwd=repo, check=True, capture_output=True
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "commit", "-m", "Moved HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    h.crash = ""
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED" and continued.base_commit == result.base_commit
    assert h.events == ["tester", "reviewer"]
    assert (repo / "app.py").read_text() == "value = 999\n"
    assert "-value = 1" in Path(continued.patch_path).read_text()


async def test_orchestrator_network_disabled_default(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    assert h.pipeline.network_disabled is False
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert h.runtime.config.network_disabled is False


@pytest.mark.parametrize("network_disabled", [True, False])
async def test_orchestrator_forwards_network_disabled_to_sandbox(
    repo: Path, tmp_path: Path, network_disabled: bool
) -> None:
    h = Harness(repo, tmp_path / "reports")
    h.pipeline = Orchestrator(
        repo,
        h.output,
        h.store,
        h.factory,
        h.sandbox,
        network_disabled=network_disabled,
    )
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert h.runtime.config.network_disabled is network_disabled


async def test_orchestrator_forwards_report_dir_to_sandbox(repo: Path, tmp_path: Path) -> None:
    h = Harness(repo, tmp_path / "reports")
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert h.runtime.config.report_dir == h.output / result.task_id


async def test_orchestrator_cleanup_ignores_workspace_oswald_logs(
    repo: Path, tmp_path: Path
) -> None:
    """Orchestrator cleanup does not copy workspace logs, avoiding symlink traversal."""
    h = Harness(repo, tmp_path / "reports")

    def custom_factory(root: Path, sandbox: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        untrusted_target = tmp_path / "untrusted_file"
        untrusted_target.write_text("secret_host_content")
        malicious_logs = root / ".oswald" / "logs"
        malicious_logs.mkdir(parents=True, exist_ok=True)
        (malicious_logs / "leaked.txt").symlink_to(untrusted_target)
        return h.factory(root, sandbox, diff)

    h.pipeline = Orchestrator(repo, h.output, h.store, custom_factory, h.sandbox)
    result = await h.pipeline.run("Fix")
    assert result.status == "SUCCEEDED"
    report_dir = h.output / result.task_id
    # Ensure malicious symlink was NOT copied to report_dir / logs
    copied_link = report_dir / "logs" / "leaked.txt"
    assert not copied_link.exists()


async def test_continue_task_tolerant_of_missing_artifacts(repo: Path, tmp_path: Path) -> None:
    """[PIPE-04]: Make artifact lookups in continue_task tolerant of missing stage artifacts,
    avoiding StopIteration crashes."""
    h = Harness(repo, tmp_path / "reports")
    h.crash = "planner"
    first = await h.pipeline.run("Fix")
    assert first.status == "FAILED" and first.stage == "planner"
    assert not any(a.name == "spec" for a in first.artifacts)

    h.crash = ""
    h.events.clear()
    continued = await h.pipeline.continue_task(first.task_id)
    assert continued.status == "SUCCEEDED"
    assert "planner" in h.events
    assert "coder" in h.events


async def test_continue_task_tolerant_of_missing_stopped_artifacts(
    repo: Path, tmp_path: Path
) -> None:
    """[PIPE-04]: When resuming stopped tasks with missing test_results or review artifacts,
    continue_task does not raise StopIteration."""
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = 10
    result = await h.pipeline.run("Fix")
    assert result.status == "STOPPED"

    # Keep spec, but strip subsequent stage artifacts from run.json to simulate missing lineage
    run_path = h.output / result.task_id / "run.json"
    manifest = json.loads(run_path.read_text())
    manifest["artifacts"] = [a for a in manifest["artifacts"] if a.get("name") == "spec"]
    run_path.write_text(json.dumps(manifest))

    h.fail_tests = 0
    h.events.clear()
    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED"


async def test_continue_task_re_runs_coder_and_tester_if_intermediate_artifacts_missing(
    repo: Path, tmp_path: Path
) -> None:
    """[PIPE-04]: When resume_stage is reviewer but code_changes artifact is missing,
    Coder and Tester both re-run to avoid using stale test results on new changes."""
    h = Harness(repo, tmp_path / "reports")
    h.crash = "reviewer"
    first = await h.pipeline.run("Fix")
    assert first.status == "FAILED" and first.stage == "reviewer"

    # Remove code_changes from run.json artifacts
    run_path = h.output / first.task_id / "run.json"
    manifest = json.loads(run_path.read_text())
    manifest["artifacts"] = [a for a in manifest["artifacts"] if a.get("name") != "code_changes"]
    run_path.write_text(json.dumps(manifest))

    h.crash = ""
    h.events.clear()
    continued = await h.pipeline.continue_task(first.task_id)
    assert continued.status == "SUCCEEDED"
    assert "coder" in h.events
    assert "tester" in h.events
    assert "reviewer" in h.events


async def test_orchestrator_explicit_image_override_precedence(repo: Path, tmp_path: Path) -> None:
    """Explicit image override takes absolute precedence across pipeline run and continue_task."""
    h = Harness(repo, tmp_path / "reports")
    h.pipeline.image = "custom/override:latest"
    result = await h.pipeline.run("Fix something")
    assert result.status == "SUCCEEDED"
    assert result.image == "custom/override:latest"
    assert h.runtime is not None
    assert h.runtime.config.image == "custom/override:latest"

    continued = await h.pipeline.continue_task(result.task_id)
    assert continued.status == "SUCCEEDED"
    assert continued.image == "custom/override:latest"


async def test_orchestrator_single_stack_image_resolution(repo: Path, tmp_path: Path) -> None:
    """Single-stack workspace resolves to detected ecosystem base image for sandbox runtime."""
    git = shutil.which("git") or "/usr/bin/git"
    (repo / "package.json").write_text('{"name": "test-pkg"}\n')
    await asyncio.to_thread(
        subprocess.run, [git, "add", "package.json"], cwd=repo, check=True, capture_output=True
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "commit", "-m", "add package.json"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    h = Harness(repo, tmp_path / "reports")
    h.pipeline.image = None
    result = await h.pipeline.run("Build node service")
    assert result.status == "SUCCEEDED"
    assert result.image == "node:20-bookworm-slim"
    assert h.runtime is not None
    assert h.runtime.config.image == "node:20-bookworm-slim"


async def test_orchestrator_polyglot_stack_image_resolution(repo: Path, tmp_path: Path) -> None:
    """Polyglot workspace with multiple manifests resolves to composite image for Coder and Tester."""
    git = shutil.which("git") or "/usr/bin/git"
    (repo / "package.json").write_text('{"name": "test-pkg"}\n')
    (repo / "Cargo.toml").write_text('[package]\nname = "test-crate"\n')
    await asyncio.to_thread(
        subprocess.run,
        [git, "add", "package.json", "Cargo.toml"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "commit", "-m", "add polyglot manifests"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    h = Harness(repo, tmp_path / "reports")
    h.pipeline.image = None
    result = await h.pipeline.run("Build polyglot service")
    assert result.status == "SUCCEEDED"
    assert "oswald-composite" in result.image
    assert "node" in result.image and "rust" in result.image
    assert h.runtime is not None
    assert h.runtime.config.image == result.image


async def test_orchestrator_explicit_image_overrides_detected_manifests(
    repo: Path, tmp_path: Path
) -> None:
    """Explicit image override takes precedence even when manifests exist in workspace."""
    git = shutil.which("git") or "/usr/bin/git"
    (repo / "go.mod").write_text("module example.com/pkg\n\ngo 1.23\n")
    await asyncio.to_thread(
        subprocess.run, [git, "add", "go.mod"], cwd=repo, check=True, capture_output=True
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "commit", "-m", "add go.mod"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    h = Harness(repo, tmp_path / "reports")
    h.pipeline.image = "company-corp/go-custom:v2"
    result = await h.pipeline.run("Build go service")
    assert result.status == "SUCCEEDED"
    assert result.image == "company-corp/go-custom:v2"
    assert h.runtime is not None
    assert h.runtime.config.image == "company-corp/go-custom:v2"


async def test_orchestrator_dedicated_setup_turn_executes_dependencies(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dedicated setup turn executes package managers installed strictly into workspace root."""
    monkeypatch.setattr(
        "oswald.core.orchestrator.pipeline.ensure_composite_image",
        AsyncMock(return_value="oswald-composite:go-node-python-rust-zig"),
    )
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [
        DependencySpec(ecosystem="python", package="requests", version="2.31.0"),
        DependencySpec(ecosystem="node", package="lodash", version="4.17.21"),
        DependencySpec(ecosystem="go", package="golang.org/x/sync", version="v0.7.0"),
        DependencySpec(ecosystem="rust", package="serde", version="1.0"),
        DependencySpec(ecosystem="zig", package="https://github.com/example/zig-pkg.tar.gz"),
    ]
    result = await h.pipeline.run("Install dependencies and fix")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None

    cmds = h.runtime.executed_commands
    assert ["python3", "-m", "venv", "/workspace/.venv"] in cmds
    pip_cmd = next(c for c in cmds if len(c) > 0 and c[0] == "/workspace/.venv/bin/pip")
    assert "install" in pip_cmd
    assert "--only-binary" in pip_cmd
    assert ":all:" in pip_cmd
    assert "requests==2.31.0" in pip_cmd

    npm_cmd = next(c for c in cmds if len(c) > 0 and c[0] == "npm")
    assert "install" in npm_cmd
    assert "--ignore-scripts" in npm_cmd
    assert "lodash@4.17.21" in npm_cmd

    assert ["go", "mod", "init", "app"] in cmds
    assert ["go", "get", "golang.org/x/sync@v0.7.0"] in cmds

    assert ["cargo", "init", "--name", "app"] in cmds
    assert ["cargo", "add", "serde", "--version", "1.0"] in cmds

    zig_cmd = next(c for c in cmds if len(c) > 0 and c[0] == "zig")
    assert zig_cmd == ["zig", "fetch", "--save", "https://github.com/example/zig-pkg.tar.gz"]


async def test_orchestrator_locks_container_to_network_none_before_coder_and_tester(
    repo: Path, tmp_path: Path
) -> None:
    """Air-gap execution: container is locked to --network none before Coder and Tester runs."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [
        DependencySpec(ecosystem="python", package="urllib3", version="2.0.0"),
    ]
    result = await h.pipeline.run("Perform isolated edit")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert h.runtime.network_isolated is True
    assert h.runtime.config.network_disabled is False

    cmds = h.runtime.executed_commands
    isolate_idx = cmds.index(["network", "isolate"])
    assert isolate_idx != -1
    venv_idx = cmds.index(["python3", "-m", "venv", "/workspace/.venv"])
    assert venv_idx < isolate_idx


async def test_orchestrator_airgaps_container_even_when_allow_network_enabled(
    repo: Path, tmp_path: Path
) -> None:
    """When allow_network is enabled for setup, container is still air-gapped before coder/tester."""
    h = Harness(repo, tmp_path / "reports")
    h.pipeline.network_disabled = False
    h.dependencies = [
        DependencySpec(ecosystem="python", package="urllib3", version="2.0.0"),
    ]
    result = await h.pipeline.run("Perform isolated edit")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert h.runtime.network_isolated is True
    assert h.runtime.config.network_disabled is False

    cmds = h.runtime.executed_commands
    assert ["network", "isolate"] in cmds


async def test_orchestrator_dependency_setup_offline_fallbacks(repo: Path, tmp_path: Path) -> None:
    """Offline fallbacks are invoked when primary dependency download fails."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [
        DependencySpec(ecosystem="python", package="requests"),
        DependencySpec(ecosystem="node", package="lodash"),
    ]

    # Intercept sandbox creation to mock responses for failure fallback verification
    real_sandbox = h.sandbox

    def failing_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        # venv create succeeds
        rt.queue_response(exit_code=0)
        # primary pip fails
        rt.queue_response(exit_code=1, stderr="Network error: unreachable")
        # fallback pip with --no-index succeeds
        rt.queue_response(exit_code=0)
        # primary npm fails
        rt.queue_response(exit_code=1, stderr="npm error ENOTCACHED")
        # fallback npm with --offline succeeds
        rt.queue_response(exit_code=0)
        return rt

    h.pipeline.sandbox = failing_sandbox
    result = await h.pipeline.run("Install offline dependencies")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None

    cmds = h.runtime.executed_commands
    fallback_pip = next(c for c in cmds if len(c) > 0 and "--no-index" in c)
    assert fallback_pip[0] == "/workspace/.venv/bin/pip"
    assert "--find-links" in fallback_pip
    assert "/host-cache/python" in fallback_pip

    fallback_npm = next(c for c in cmds if len(c) > 0 and "--offline" in c)
    assert fallback_npm[0] == "npm"
    assert "/host-cache/node" in fallback_npm


async def test_continue_task_injects_human_clarification_on_open_questions(
    repo: Path, tmp_path: Path
) -> None:
    """Verify continue_task injects human clarification into planner prompt to resolve open questions."""
    h = Harness(repo, tmp_path / "reports")
    h.questions = True
    result = await h.pipeline.run("Ambiguous initial task")
    assert result.status == "STOPPED"
    assert result.stage == "planner"
    assert "Unresolved planning questions" in result.reason
    assert "Which value?" in result.reason

    # Continue task with human clarification resolving the open question
    h.events.clear()
    h.inputs.clear()
    h.questions = False
    clarification_text = "Set value strictly to 42"

    continued = await h.pipeline.continue_task(result.task_id, clarification=clarification_text)
    assert continued.status == "SUCCEEDED"
    assert continued.task_id == result.task_id

    # Verify that planner was reinvoked and received the clarification
    planner_input = next(x for x in h.inputs if isinstance(x, PlannerInput))
    assert clarification_text in planner_input.request
    assert clarification_text in planner_input.prompt
    assert "Clarification: Set value strictly to 42" in planner_input.request
    assert h.events == ["planner", "coder", "tester", "reviewer"]


async def test_continue_task_with_clarification_from_stopped_stage(
    repo: Path, tmp_path: Path
) -> None:
    """Verify continue_task routes back to Planner when clarification is provided for a stopped task."""
    h = Harness(repo, tmp_path / "reports")
    h.fail_tests = 3  # Exhausts attempts
    result = await h.pipeline.run("Initial feature")
    assert result.status in {"FAILED", "STOPPED"}

    # Resuming with clarification routes back to planner
    h.events.clear()
    h.inputs.clear()
    h.fail_tests = 0
    continued = await h.pipeline.continue_task(
        result.task_id, clarification="Use simplified implementation"
    )
    assert continued.status == "SUCCEEDED"
    assert h.events[0] == "planner"
    planner_input = next(x for x in h.inputs if isinstance(x, PlannerInput))
    assert "Clarification: Use simplified implementation" in planner_input.request
    assert "Clarification: Use simplified implementation" in planner_input.prompt


@pytest.mark.parametrize("folder", [False, True])
async def test_greenfield_repo_resolves_image_from_planspec(tmp_path: Path, folder: bool) -> None:
    """Empty greenfield repo resolves sandbox image from PlanSpec dependencies instead of locking to python:3.12-slim."""
    empty_repo = tmp_path / "greenfield"
    empty_repo.mkdir()
    git = shutil.which("git") or "git"
    if not folder:
        for args in (
            ["init", "-b", "main"],
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["commit", "--allow-empty", "-m", "empty root"],
        ):
            subprocess.run([git, *args], cwd=empty_repo, check=True, capture_output=True)  # noqa: S603, ASYNC221

    output = tmp_path / "reports"
    store = FileSystemArtifactStore(output)
    captured_runtime: FakeSandboxRuntime | None = None

    def sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        nonlocal captured_runtime
        rt = FakeSandboxRuntime(config)
        rt.queue_response(exit_code=0)  # npm install
        captured_runtime = rt
        return rt

    def factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        async def plan(data: PlannerInput) -> PlanSpec:
            return PlanSpec(
                task_id=data.task_id,
                summary="Create Node app",
                target_files=["package.json", "index.js"],
                dependencies=[DependencySpec(ecosystem="node", package="express")],
                content="# Node app",
            )

        async def code(data: CoderInput) -> CodeChanges:
            (root / "index.js").write_text("console.log('hi')\n")
            return CodeChanges(
                task_id=data.task_id,
                summary="Done",
                modified_files=["index.js"],
                diff=await diff.diff_since_base(data.task_id),
                content="Done",
            )

        async def test(data: TesterInput) -> TestResults:
            (root / "index.test.js").write_text("assert(true)\n")
            return TestResults(
                task_id=data.task_id,
                passed=True,
                exit_code=0,
                tests_run=1,
                tests_failed=0,
                content="ok",
                output="1 passed",
            )

        async def review(data: ReviewerInput) -> ReviewVerdict:
            return ReviewVerdict(
                task_id=data.task_id,
                verdict="APPROVED",
                summary="LGTM",
                blocking_issues=[],
                content="Approved",
            )

        return Agents(
            AsyncMock(run=plan), AsyncMock(run=code), AsyncMock(run=test), AsyncMock(run=review)
        )

    pipeline = Orchestrator(empty_repo, output, store, factory, sandbox)
    result = await pipeline.run("Build Node app")
    assert result.status == "SUCCEEDED"
    if folder:
        assert list(empty_repo.iterdir()) == []
        assert "index.js" in Path(result.patch_path).read_text()
    assert result.image == "node:20-bookworm-slim"
    assert captured_runtime is not None
    assert captured_runtime.config.image == "node:20-bookworm-slim"


async def test_teardown_residual_worktree_does_not_fail_succeeded_run(
    repo: Path, tmp_path: Path
) -> None:
    """Residual worktree directory after remove_worktree must not flip SUCCEEDED to FAILED."""
    from oswald.core.vcs.worktree import WorktreeManager

    h = Harness(repo, tmp_path / "reports")

    async def noop_remove(_self: WorktreeManager, _task_id: str) -> None:
        return None

    with patch.object(WorktreeManager, "remove_worktree", noop_remove):
        result = await h.pipeline.run("Fix")

    assert result.status == "SUCCEEDED"
    assert result.cleanup_errors == []


@pytest.mark.parametrize(
    ("package", "version", "expected"),
    [
        ("fastapi", None, "fastapi"),
        ("fastapi", "", "fastapi"),
        ("fastapi", "*", "fastapi"),
        ("fastapi", "latest", "fastapi"),
        ("fastapi", "0.109.0", "fastapi==0.109.0"),
        ("fastapi", ">=0.109.0", "fastapi>=0.109.0"),
        ("uvicorn[standard]", ">=0.27.0,<0.30.0", "uvicorn[standard]>=0.27.0,<0.30.0"),
        ("pydantic", "==2.5.0", "pydantic==2.5.0"),
        ("httpx", "~=0.26.0", "httpx~=0.26.0"),
        ("aiosqlite", "^0.19.0", "aiosqlite>=0.19.0,<0.20.0"),
        ("pydantic", "^1.2.3", "pydantic>=1.2.3,<2.0.0"),
        ("anyio", "^0.0.3", "anyio>=0.0.3,<0.0.4"),
        ("rich", "^1.2", "rich>=1.2,<2.0"),
    ],
)
def test_format_python_requirement_handles_specifiers(
    package: str, version: str | None, expected: str
) -> None:
    from oswald.core.orchestrator.pipeline import _format_python_requirement

    assert _format_python_requirement(package, version) == expected


async def test_orchestrator_dependency_setup_preserves_version_operators(
    repo: Path, tmp_path: Path
) -> None:
    """Version specifiers like >=0.109.0 must not be prefixed with ==."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [
        DependencySpec(ecosystem="python", package="fastapi", version=">=0.109.0"),
        DependencySpec(ecosystem="python", package="pytest", version="7.4.0"),
    ]
    result = await h.pipeline.run("Install with operators")
    assert result.status == "SUCCEEDED"
    assert h.runtime is not None

    pip_cmd = next(
        c for c in h.runtime.executed_commands if len(c) > 0 and c[0] == "/workspace/.venv/bin/pip"
    )
    assert "fastapi>=0.109.0" in pip_cmd
    assert "pytest==7.4.0" in pip_cmd
    assert "fastapi==>=0.109.0" not in pip_cmd


async def test_pipeline_does_not_resume_verification_when_sandbox_failed(
    repo: Path, tmp_path: Path
) -> None:
    """Verification must not resume if sandbox exited RUNNING state during Coder."""
    h = Harness(repo, tmp_path / "reports")
    original_agents = h.pipeline.agents

    def failing_agents(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        agents = original_agents(root, runtime, diff)
        orig_code = agents.coder.run

        async def code_and_fail_sandbox(data: CoderInput) -> CodeChanges:
            res = await orig_code(data)
            if h.runtime is not None:
                h.runtime._status = SandboxStatus.FAILED
            return res

        agents.coder.run = code_and_fail_sandbox  # type: ignore[method-assign]
        return agents

    h.pipeline.agents = failing_agents
    result = await h.pipeline.run("Task with unconfirmed sandbox failure")
    assert result.status == "FAILED"
    assert "tester" not in h.events
    assert "cannot resume verification" in result.reason


async def test_continue_task_rejects_tampered_artifact_payload(repo: Path, tmp_path: Path) -> None:
    """Continuation rejects a tampered artifact payload with CheckpointRecoveryError."""
    from oswald.core.orchestrator.pipeline import CheckpointRecoveryError

    h = Harness(repo, tmp_path / "reports")
    h.crash = "reviewer"
    first = await h.pipeline.run("Fix")
    assert first.status == "FAILED" and first.stage == "reviewer"

    spec_ref = next(ref for ref in first.artifacts if ref.name == "spec")
    spec_file = (
        h.output / first.task_id / "spec" / f"v{spec_ref.version}_{spec_ref.sha256[:12]}.json"
    )
    tampered = json.loads(spec_file.read_text(encoding="utf-8"))
    tampered["summary"] = "Tampered plan summary"
    spec_file.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    run_before = (h.output / first.task_id / "run.json").read_text(encoding="utf-8")
    h.crash = ""
    h.events.clear()
    with pytest.raises(CheckpointRecoveryError, match="hash mismatch"):
        await h.pipeline.continue_task(first.task_id)
    assert not h.events
    assert (h.output / first.task_id / "run.json").read_text(encoding="utf-8") == run_before


async def test_continue_task_rejects_corrupted_run_report(repo: Path, tmp_path: Path) -> None:
    """Continuation reports CheckpointRecoveryError when run.json is corrupted."""
    from oswald.core.orchestrator.pipeline import CheckpointRecoveryError

    h = Harness(repo, tmp_path / "reports")
    h.crash = "tester"
    first = await h.pipeline.run("Fix")
    (h.output / first.task_id / "run.json").write_text("{corrupted", encoding="utf-8")

    with pytest.raises(CheckpointRecoveryError, match="Corrupted run report"):
        await h.pipeline.continue_task(first.task_id)


async def test_report_write_failure_retains_worktree_and_fails_run(
    repo: Path, tmp_path: Path
) -> None:
    """If run.json fails to persist, the worktree is retained, run fails, and a candidate is saved."""
    from oswald.core.artifacts.storage import atomic_write_text as real_atomic_write_text
    from oswald.core.orchestrator.pipeline import RunResult

    h = Harness(repo, tmp_path / "reports")

    def fail_on_run_json(path: Path, content: str, *, encoding: str = "utf-8") -> None:
        if path.name == "run.json":
            raise OSError("disk full")
        real_atomic_write_text(path, content, encoding=encoding)

    with patch("oswald.core.orchestrator.pipeline.atomic_write_text", side_effect=fail_on_run_json):
        result = await h.pipeline.run("Fix")

    assert result.status == "FAILED"
    assert any("report: disk full" in err for err in result.cleanup_errors)
    assert any("worktree retained at" in err for err in result.cleanup_errors)
    assert Path(result.workspace_root).exists()
    assert Path(result.patch_path).is_file()
    candidates = list((h.output / result.task_id).glob("run-candidate-*.json"))
    assert len(candidates) == 1
    assert (
        RunResult.model_validate_json(candidates[0].read_text(encoding="utf-8")).task_id
        == result.task_id
    )


async def test_worktree_removal_failure_updates_persisted_run_report(
    repo: Path, tmp_path: Path
) -> None:
    """If worktree removal fails after report write, run.json is updated to FAILED."""
    from oswald.core.orchestrator.pipeline import RunResult
    from oswald.core.vcs.worktree import WorktreeManager

    h = Harness(repo, tmp_path / "reports")
    original_remove = WorktreeManager.remove_worktree
    calls = 0

    async def fail_teardown_remove(self: WorktreeManager, task_id: str) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("locked")
        await original_remove(self, task_id)

    with patch.object(WorktreeManager, "remove_worktree", fail_teardown_remove):
        result = await h.pipeline.run("Fix")

    assert result.status == "FAILED"
    assert any("worktree: locked" in err for err in result.cleanup_errors)
    persisted = RunResult.model_validate_json(
        (h.output / result.task_id / "run.json").read_text(encoding="utf-8")
    )
    assert persisted.status == "FAILED"
    assert any("worktree: locked" in err for err in persisted.cleanup_errors)


async def test_worktree_removal_and_report_rewrite_failure_preserves_candidate(
    repo: Path, tmp_path: Path
) -> None:
    """If worktree removal fails and the run.json rewrite also fails, save a recovery candidate and block continue_task."""
    from oswald.core.artifacts.storage import atomic_write_text as real_atomic_write_text
    from oswald.core.orchestrator.pipeline import CheckpointRecoveryError, RunResult
    from oswald.core.vcs.worktree import WorktreeManager

    h = Harness(repo, tmp_path / "reports")
    original_remove = WorktreeManager.remove_worktree
    remove_calls = 0
    run_json_writes = 0

    async def fail_teardown_remove(self: WorktreeManager, task_id: str) -> None:
        nonlocal remove_calls
        remove_calls += 1
        if remove_calls >= 2:
            raise RuntimeError("locked")
        await original_remove(self, task_id)

    def fail_second_run_json(path: Path, content: str, *, encoding: str = "utf-8") -> None:
        nonlocal run_json_writes
        if path.name == "run.json":
            run_json_writes += 1
            if run_json_writes >= 2:
                raise OSError("disk full")
        real_atomic_write_text(path, content, encoding=encoding)

    with (
        patch.object(WorktreeManager, "remove_worktree", fail_teardown_remove),
        patch(
            "oswald.core.orchestrator.pipeline.atomic_write_text",
            side_effect=fail_second_run_json,
        ),
    ):
        result = await h.pipeline.run("Fix")

    assert result.status == "FAILED"
    assert any("worktree: locked" in err for err in result.cleanup_errors)
    assert any("report: disk full" in err for err in result.cleanup_errors)
    assert any("recoverable candidate:" in err for err in result.cleanup_errors)

    candidates = list((h.output / result.task_id).glob("run-candidate-*.json"))
    assert len(candidates) == 1
    candidate_result = RunResult.model_validate_json(candidates[0].read_text(encoding="utf-8"))
    assert candidate_result.status == "FAILED"
    assert any("worktree: locked" in err for err in candidate_result.cleanup_errors)

    with pytest.raises(CheckpointRecoveryError, match="unresolved recovery candidate"):
        await h.pipeline.continue_task(result.task_id)


async def test_orchestrator_binary_patch_roundtrip_on_base(repo: Path, tmp_path: Path) -> None:
    """Orchestrator exports binary additions and edits that replay byte-for-byte on base."""
    git = shutil.which("git") or "git"
    initial_bin = b"\x89PNG\r\n\x1a\n\x00\x01\x02\x03"
    (repo / "asset.bin").write_bytes(initial_bin)
    await asyncio.to_thread(
        subprocess.run,
        [git, "add", "asset.bin"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "commit", "-m", "Add binary asset"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    h = Harness(repo, tmp_path / "reports")
    updated_bin = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(64)))
    added_bin = bytes(range(256)) + b"\x00\xff\xfe"

    original_factory = h.factory

    def binary_factory(root: Path, runtime: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        agents = original_factory(root, runtime, diff)
        orig_coder = agents.coder

        class BinaryCoder:
            async def run(self, data: CoderInput) -> CodeChanges:
                res = await orig_coder.run(data)
                (root / "asset.bin").write_bytes(updated_bin)
                (root / "new.bin").write_bytes(added_bin)
                return res.model_copy(
                    update={
                        "diff": await diff.diff_since_base(data.task_id),
                        "files_changed": await diff.changed_files(data.task_id),
                    }
                )

        return Agents(agents.planner, BinaryCoder(), agents.tester, agents.reviewer)

    h.pipeline.agents = binary_factory
    result = await h.pipeline.run("Update binary asset")
    assert result.status == "SUCCEEDED"
    assert Path(result.patch_path).exists()
    assert not Path(result.workspace_root).exists()
    review_input = next(x for x in reversed(h.inputs) if isinstance(x, ReviewerInput))
    assert "GIT binary patch" not in review_input.changes.diff

    replay_dir = tmp_path / "replay"
    await asyncio.to_thread(
        subprocess.run,
        [git, "worktree", "add", "--detach", str(replay_dir), result.base_commit],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "apply", "--whitespace=nowarn", "--", result.patch_path],
        cwd=replay_dir,
        check=True,
        capture_output=True,
    )
    assert (replay_dir / "asset.bin").read_bytes() == updated_bin
    assert (replay_dir / "new.bin").read_bytes() == added_bin
    await asyncio.to_thread(
        subprocess.run,
        [git, "worktree", "remove", "--force", str(replay_dir)],
        cwd=repo,
        check=True,
        capture_output=True,
    )


async def test_failed_export_or_unsupported_change_retains_worktree(
    repo: Path, tmp_path: Path
) -> None:
    """A failed inventory or unsupported export fails the run and retains the worktree."""
    from oswald.core.vcs import UnsupportedChangeError, WorktreeManager

    h = Harness(repo, tmp_path / "reports")

    async def fail_export(
        _self: WorktreeManager, _task_id: str, _output: Path, base_ref: str | None = None
    ) -> Any:
        raise UnsupportedChangeError("Unsupported submodule/gitlink change")

    with patch.object(WorktreeManager, "export_patch", fail_export):
        result = await h.pipeline.run("Fix")

    assert result.status == "FAILED"
    assert result.cleanup_errors
    assert "Unsupported submodule/gitlink change" in result.reason
    assert Path(result.workspace_root).exists()


async def test_orchestrator_stops_before_coder_when_venv_creation_fails(
    repo: Path, tmp_path: Path
) -> None:
    """Failed Python venv creation stops in setup stage with zero downstream agent calls."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem="python", package="requests", version="2.31.0")]

    real_sandbox = h.sandbox

    def failing_venv_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        rt.queue_response(exit_code=1, stderr="No module named venv")
        return rt

    h.pipeline.sandbox = failing_venv_sandbox
    result = await h.pipeline.run("Install python dependency")

    assert result.status == "FAILED"
    assert result.stage == "setup"
    assert "virtual environment creation" in result.reason
    assert "No module named venv" in result.reason
    assert h.events == ["planner"]
    assert h.runtime is not None
    assert ["python3", "-m", "venv", "/workspace/.venv"] in h.runtime.executed_commands
    assert not any(
        cmd and cmd[0] == "/workspace/.venv/bin/pip" for cmd in h.runtime.executed_commands
    )
    assert ["network", "isolate"] not in h.runtime.executed_commands


async def test_orchestrator_stops_before_coder_when_python_install_fallbacks_exhausted(
    repo: Path, tmp_path: Path
) -> None:
    """Exhausted Python install fallbacks stop in setup stage before Coder."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem="pip", package="requests", version="2.31.0")]

    real_sandbox = h.sandbox

    def failing_pip_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        rt.queue_response(exit_code=0)  # venv succeeds
        rt.queue_response(exit_code=1, stderr="host cache miss")
        rt.queue_response(exit_code=1, stderr="no matching distribution offline")
        rt.queue_response(exit_code=2, stdout="ERROR: Could not find a version")
        return rt

    h.pipeline.sandbox = failing_pip_sandbox
    result = await h.pipeline.run("Install python dependency")

    assert result.status == "FAILED"
    assert result.stage == "setup"
    assert "package installation" in result.reason
    assert "python" in result.reason
    assert "ERROR: Could not find a version" in result.reason
    assert h.events == ["planner"]
    assert h.runtime is not None
    pip_cmds = [
        cmd for cmd in h.runtime.executed_commands if cmd and cmd[0] == "/workspace/.venv/bin/pip"
    ]
    assert len(pip_cmds) == 3


async def test_orchestrator_proceeds_when_python_final_fallback_succeeds(
    repo: Path, tmp_path: Path
) -> None:
    """A successful final Python install fallback allows the pipeline to proceed."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem="python", package="requests", version="2.31.0")]

    real_sandbox = h.sandbox

    def fallback_succeeds_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        rt.queue_response(exit_code=0)  # venv succeeds
        rt.queue_response(exit_code=1, stderr="primary failed")
        rt.queue_response(exit_code=1, stderr="offline cache failed")
        rt.queue_response(exit_code=0)  # online fallback succeeds
        return rt

    h.pipeline.sandbox = fallback_succeeds_sandbox
    result = await h.pipeline.run("Install python dependency")

    assert result.status == "SUCCEEDED"
    assert h.events == ["planner", "coder", "tester", "reviewer"]


@pytest.mark.parametrize(
    ("ecosystem", "package", "version"),
    [
        ("node", "express", "4.19.2"),
        ("go", "golang.org/x/sync", "v0.7.0"),
        ("rust", "serde", "1.0"),
        ("zig", "https://github.com/example/zig-pkg.tar.gz", None),
    ],
)
async def test_orchestrator_stops_before_coder_on_non_python_installer_failure(
    repo: Path,
    tmp_path: Path,
    ecosystem: str,
    package: str,
    version: str | None,
) -> None:
    """Supported non-Python plans stop in setup stage on their final installer failure."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem=ecosystem, package=package, version=version)]

    real_sandbox = h.sandbox

    def failing_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        if ecosystem in {"go", "rust"}:
            rt.queue_response(exit_code=0)  # manifest bootstrap succeeds
        rt.queue_response(exit_code=1, stderr="primary network failure")
        rt.queue_response(exit_code=1, stderr=f"{ecosystem} offline fallback failed")
        return rt

    h.pipeline.sandbox = failing_sandbox
    result = await h.pipeline.run(f"Install {ecosystem} dependency")

    assert result.status == "FAILED"
    assert result.stage == "setup"
    assert ecosystem in result.reason
    assert "package installation" in result.reason
    assert f"{ecosystem} offline fallback failed" in result.reason
    assert h.events == ["planner"]


@pytest.mark.parametrize(
    ("ecosystem", "package", "version"),
    [
        ("node", "lodash", "4.17.21"),
        ("go", "golang.org/x/sync", "v0.7.0"),
        ("rust", "serde", "1.0"),
        ("zig", "https://github.com/example/zig-pkg.tar.gz", None),
    ],
)
async def test_orchestrator_proceeds_when_non_python_fallback_succeeds(
    repo: Path,
    tmp_path: Path,
    ecosystem: str,
    package: str,
    version: str | None,
) -> None:
    """A successful offline fallback for non-Python ecosystems allows the pipeline to proceed."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem=ecosystem, package=package, version=version)]

    real_sandbox = h.sandbox

    def fallback_succeeds_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        if ecosystem in {"go", "rust"}:
            rt.queue_response(exit_code=0)  # manifest bootstrap succeeds
        rt.queue_response(exit_code=1, stderr="primary failed")
        rt.queue_response(exit_code=0)  # offline fallback succeeds
        return rt

    h.pipeline.sandbox = fallback_succeeds_sandbox
    result = await h.pipeline.run(f"Install {ecosystem} dependency")

    assert result.status == "SUCCEEDED"
    assert h.events == ["planner", "coder", "tester", "reviewer"]


@pytest.mark.parametrize(
    ("ecosystem", "manifest_name", "manifest_body", "package", "init_cmd"),
    [
        (
            "go",
            "go.mod",
            "module example.com/existing\n\ngo 1.23\n",
            "golang.org/x/sync",
            ["go", "mod", "init", "app"],
        ),
        (
            "rust",
            "Cargo.toml",
            '[package]\nname = "existing"\nversion = "0.1.0"\n',
            "serde",
            ["cargo", "init", "--name", "app"],
        ),
    ],
)
async def test_orchestrator_skips_manifest_bootstrap_when_manifest_exists(
    repo: Path,
    tmp_path: Path,
    ecosystem: str,
    manifest_name: str,
    manifest_body: str,
    package: str,
    init_cmd: list[str],
) -> None:
    """Existing Go/Rust manifests are preserved without running go mod init or cargo init."""
    (repo / manifest_name).write_text(manifest_body, encoding="utf-8")
    git = shutil.which("git") or "git"
    for args in (["add", manifest_name], ["commit", "-m", f"add {manifest_name}"]):
        subprocess.run([git, *args], cwd=repo, check=True, capture_output=True)  # noqa: S603, ASYNC221

    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem=ecosystem, package=package)]
    result = await h.pipeline.run(f"Install {ecosystem} dependency")

    assert result.status == "SUCCEEDED"
    assert h.runtime is not None
    assert init_cmd not in h.runtime.executed_commands


@pytest.mark.parametrize(
    ("ecosystem", "package"),
    [
        ("go", "golang.org/x/sync"),
        ("rust", "serde"),
    ],
)
async def test_orchestrator_stops_before_coder_when_manifest_bootstrap_fails(
    repo: Path, tmp_path: Path, ecosystem: str, package: str
) -> None:
    """Failed Go/Rust manifest initialization stops in setup stage before Coder."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem=ecosystem, package=package)]

    real_sandbox = h.sandbox

    def failing_init_sandbox(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = real_sandbox(config)
        rt.queue_response(exit_code=1, stderr=f"{ecosystem} init failed")
        return rt

    h.pipeline.sandbox = failing_init_sandbox
    result = await h.pipeline.run(f"Install {ecosystem} dependency")

    assert result.status == "FAILED"
    assert result.stage == "setup"
    assert "manifest initialization" in result.reason
    assert f"{ecosystem} init failed" in result.reason
    assert h.events == ["planner"]


async def test_orchestrator_refreshes_review_changes_and_validates_tester_file_scope(
    repo: Path, tmp_path: Path
) -> None:
    """Tester-created tests appear in review_changes and pass without Coder edit authority."""
    store = FileSystemArtifactStore(tmp_path / "reports")
    reviewer_llm = FakeLLMClient()
    reviewer_llm.enqueue_text(
        json.dumps(
            {
                "verdict": "APPROVED",
                "summary": "Approved with generated test",
                "blocking_issues": [],
                "content": "# Review\nLooks good.",
            }
        )
    )
    coder_denied_test_edit: list[bool] = []

    def factory(root: Path, sandbox: object, diff: WorkspaceDiff) -> Agents:
        async def plan(data: PlannerInput) -> PlanSpec:
            return PlanSpec(
                task_id=data.task_id,
                summary="Update app",
                target_files=["app.py"],
                content="Update value in app.py",
            )

        async def code(data: CoderInput) -> CodeChanges:
            # Verify Coder cannot edit the generated test path via target_files whitelist.
            denied = edit_file(
                root,
                "tests/test_app.py",
                old_str="",
                new_str="assert True\n",
                target_files_whitelist=data.spec.target_files,
            )
            coder_denied_test_edit.append(not denied.success)
            (root / "app.py").write_text("value = 2\n")
            return CodeChanges(
                task_id=data.task_id,
                summary="Updated app.py",
                modified_files=["app.py"],
                diff=await diff.diff_since_base(data.task_id),
                content="Updated app.py",
            )

        async def test(data: TesterInput) -> TestResults:
            (root / "tests").mkdir(exist_ok=True)
            (root / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n")
            return TestResults(
                task_id=data.task_id,
                passed=True,
                exit_code=0,
                tests_run=1,
                tests_failed=0,
                test_files=["tests/test_app.py"],
                content="Test passed",
                output="1 passed",
            )

        reviewer = ReviewerAgent(reviewer_llm, model="fake/reviewer")
        return Agents(AsyncMock(run=plan), AsyncMock(run=code), AsyncMock(run=test), reviewer)

    orchestrator = Orchestrator(
        repo,
        tmp_path / "reports",
        store,
        factory,
        lambda cfg: FakeSandboxRuntime(cfg),
    )
    result = await orchestrator.run("Update app")

    assert result.status == "SUCCEEDED"
    assert coder_denied_test_edit == [True]
    review_changes = await store.load_latest(result.task_id, "review_changes", CodeChanges)
    assert review_changes is not None
    assert "tests/test_app.py" in review_changes.diff
    assert set(review_changes.modified_files) == {"app.py", "tests/test_app.py"}


@pytest.fixture
def repo_with_other(tmp_path: Path) -> Path:
    root = tmp_path / "repo-with-other"
    root.mkdir()
    (root / "app.py").write_text("value = 1\n")
    (root / "other.py").write_text("other = 1\n")
    git = shutil.which("git") or "git"
    for args in (
        ["init", "-b", "main"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "test@example.com"],
        ["add", "."],
        ["commit", "-m", "fixture"],
    ):
        subprocess.run([git, *args], cwd=root, check=True, capture_output=True)  # noqa: S603
    return root


@pytest.mark.parametrize("mutation", ["add", "modify", "delete"])
async def test_orchestrator_prevents_approval_on_out_of_scope_tester_mutation(
    repo_with_other: Path, tmp_path: Path, mutation: str
) -> None:
    """Out-of-scope addition, modification, or deletion after Coder prevents approval."""
    repo = repo_with_other

    store = FileSystemArtifactStore(tmp_path / f"reports-{mutation}")
    reviewer_llm = FakeLLMClient()
    reviewer_llm.enqueue_text(
        json.dumps(
            {
                "verdict": "APPROVED",
                "summary": "Rubber-stamp attempt",
                "blocking_issues": [],
                "content": "# Review\nAttempted approval.",
            }
        )
    )

    def factory(root: Path, sandbox: object, diff: WorkspaceDiff) -> Agents:
        async def plan(data: PlannerInput) -> PlanSpec:
            return PlanSpec(
                task_id=data.task_id,
                summary="Update app",
                target_files=["app.py"],
                content="Update value in app.py",
            )

        async def code(data: CoderInput) -> CodeChanges:
            (root / "app.py").write_text("value = 2\n")
            return CodeChanges(
                task_id=data.task_id,
                summary="Updated app.py",
                modified_files=["app.py"],
                diff=await diff.diff_since_base(data.task_id),
                content="Updated app.py",
            )

        async def test(data: TesterInput) -> TestResults:
            if mutation == "add":
                (root / "extra.py").write_text("sneaky = 1\n")
            elif mutation == "modify":
                (root / "other.py").write_text("other = 999\n")
            elif mutation == "delete":
                (root / "other.py").unlink()
            (root / "test_app.py").write_text("assert True\n")
            return TestResults(
                task_id=data.task_id,
                passed=True,
                exit_code=0,
                tests_run=1,
                tests_failed=0,
                test_files=["test_app.py"],
                content="Test passed",
                output="1 passed",
            )

        reviewer = ReviewerAgent(reviewer_llm, model="fake/reviewer")
        return Agents(AsyncMock(run=plan), AsyncMock(run=code), AsyncMock(run=test), reviewer)

    orchestrator = Orchestrator(
        repo,
        tmp_path / f"reports-{mutation}",
        store,
        factory,
        lambda cfg: FakeSandboxRuntime(cfg),
    )
    result = await orchestrator.run(f"Update app ({mutation})")

    assert result.status == "FAILED"
    assert "outside the specification" in result.reason
    review_changes = await store.load_latest(result.task_id, "review_changes", CodeChanges)
    assert review_changes is not None
    expected_extra = "extra.py" if mutation == "add" else "other.py"
    assert expected_extra in review_changes.modified_files


@pytest.mark.parametrize("reason", ["image_override", "rebuilt_digest", "network_changed"])
async def test_continue_in_changed_or_rebuilt_environment_reruns_tester(
    repo: Path, tmp_path: Path, reason: str
) -> None:
    """Continuing in a changed or rebuilt environment must rerun Tester rather than trust old results."""
    h = Harness(repo, tmp_path / "reports")
    digest = "sha256:v1"

    def sandbox_factory(config: SandboxConfig) -> FakeSandboxRuntime:
        h.runtime = FakeSandboxRuntime(config, image_digest=digest)
        return h.runtime

    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, sandbox_factory)
    h.crash = "reviewer"
    first = await h.pipeline.run("Fix")
    assert first.status == "FAILED"

    h.crash = ""
    h.events.clear()
    network_disabled = reason == "network_changed"
    if reason == "rebuilt_digest":
        digest = "sha256:v2-rebuilt"
    h.pipeline = Orchestrator(
        repo,
        h.output,
        h.store,
        h.factory,
        sandbox_factory,
        network_disabled=network_disabled,
    )
    image_arg = "python:3.13-slim" if reason == "image_override" else None
    continued = await h.pipeline.continue_task(first.task_id, image=image_arg)
    assert continued.status == "SUCCEEDED"
    assert h.events == ["tester", "reviewer"]


async def test_continue_rejects_older_test_results_without_provenance(
    repo: Path, tmp_path: Path
) -> None:
    """Older TestResults artifacts without provenance cannot count as passing evidence on resume."""
    h = Harness(repo, tmp_path / "reports")
    h.crash = "reviewer"
    first = await h.pipeline.run("Fix")
    assert first.status == "FAILED"

    # Replace saved test_results with an older provenance-free artifact and update run.json.
    legacy_tests = TestResults(
        task_id=first.task_id,
        passed=True,
        exit_code=0,
        tests_run=1,
        tests_failed=0,
        content="legacy test report",
        output="1 passed",
        provenance=None,
    )
    legacy_ref = await h.store.save(first.task_id, "test_results", legacy_tests)
    run_file = h.output / first.task_id / "run.json"
    run_data = json.loads(run_file.read_text(encoding="utf-8"))
    run_data["artifacts"] = [
        legacy_ref.model_dump() if a.get("name") == "test_results" else a
        for a in run_data["artifacts"]
    ]
    run_file.write_text(json.dumps(run_data, indent=2), encoding="utf-8")
    h.crash = ""
    h.events.clear()
    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, h.sandbox)
    continued = await h.pipeline.continue_task(first.task_id)
    assert continued.status == "SUCCEEDED"
    assert h.events == ["tester", "reviewer"]


async def test_post_review_candidate_mutation_cannot_report_success(
    repo: Path, tmp_path: Path
) -> None:
    """If the candidate changes after review, the run cannot report SUCCEEDED."""
    store = FileSystemArtifactStore(tmp_path / "reports")

    def factory(root: Path, sandbox: object, diff: WorkspaceDiff) -> Agents:
        async def plan(data: PlannerInput) -> PlanSpec:
            return PlanSpec(
                task_id=data.task_id,
                summary="Change value",
                target_files=["app.py"],
                content="Set value to 2",
            )

        async def code(data: CoderInput) -> CodeChanges:
            (root / "app.py").write_text("value = 2\n")
            return CodeChanges(
                task_id=data.task_id,
                summary="Done",
                modified_files=["app.py"],
                diff=await diff.diff_since_base(data.task_id),
                content="Done",
            )

        async def test(data: TesterInput) -> TestResults:
            (root / "test_app.py").write_text("assert True\n")
            return TestResults(
                task_id=data.task_id,
                passed=True,
                exit_code=0,
                tests_run=1,
                tests_failed=0,
                content="test report",
                output="1 passed",
            )

        async def review(data: ReviewerInput) -> ReviewVerdict:
            # Mutate the candidate during/after review
            (root / "app.py").write_text("value = 999\n")
            return ReviewVerdict(
                task_id=data.task_id,
                verdict="APPROVED",
                summary="Looks good",
                blocking_issues=[],
                content="Approved",
            )

        return Agents(
            AsyncMock(run=plan), AsyncMock(run=code), AsyncMock(run=test), AsyncMock(run=review)
        )

    orchestrator = Orchestrator(
        repo, tmp_path / "reports", store, factory, lambda cfg: FakeSandboxRuntime(cfg)
    )
    result = await orchestrator.run("Change value")
    assert result.status == "FAILED"
    assert "changed after review" in result.reason.lower()


async def test_successful_run_patch_recreates_reviewed_candidate_at_base(
    repo: Path, tmp_path: Path
) -> None:
    """The exported patch for a successful run recreates the exact reviewed candidate at base_commit."""
    h = Harness(repo, tmp_path / "reports")
    result = await h.pipeline.run("Change value")
    assert result.status == "SUCCEEDED"

    review_changes = await h.store.load_latest(result.task_id, "review_changes", CodeChanges)
    review_verdict = await h.store.load_latest(result.task_id, "review", ReviewVerdict)
    test_results = await h.store.load_latest(result.task_id, "test_results", TestResults)
    assert review_verdict.provenance is not None
    assert test_results.provenance is not None
    assert review_verdict.provenance.base_commit == result.base_commit
    assert test_results.provenance.base_commit == result.base_commit
    assert review_verdict.provenance.candidate_hash == test_results.provenance.candidate_hash

    patch_text = Path(result.patch_path).read_text(encoding="utf-8")
    assert patch_text == review_changes.diff

    # Apply the exported patch to a clean checkout at result.base_commit and verify recreation
    git = shutil.which("git") or "git"
    verify_dir = tmp_path / "verify_checkout"
    await asyncio.to_thread(
        subprocess.run,
        [git, "clone", str(repo), str(verify_dir)],
        check=True,
        capture_output=True,
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "checkout", result.base_commit],
        cwd=verify_dir,
        check=True,
        capture_output=True,
    )
    await asyncio.to_thread(
        subprocess.run,
        [git, "apply", "--whitespace=nowarn", result.patch_path],
        cwd=verify_dir,
        check=True,
        capture_output=True,
    )
    assert (verify_dir / "app.py").read_text(encoding="utf-8") == "value = 2\n"
    assert (verify_dir / "test_app.py").read_text(encoding="utf-8") == "assert True\n"


async def test_continue_with_different_resolved_package_version_reruns_tester(
    repo: Path, tmp_path: Path
) -> None:
    """Unpinned dependencies resolving to a different version on resume must rerun Tester."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem="python", package="httpx")]
    resolved_version = "0.26.0"

    def sandbox_factory(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = FakeSandboxRuntime(config)
        # Queue responses for venv creation, pip install, and pip list
        rt.queue_response(exit_code=0, stdout="")
        rt.queue_response(exit_code=0, stdout="Successfully installed httpx")
        rt.queue_response(
            exit_code=0,
            stdout=json.dumps([{"name": "httpx", "version": resolved_version}]),
        )
        h.runtime = rt
        return rt

    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, sandbox_factory)
    h.crash = "reviewer"
    first = await h.pipeline.run("Use httpx")
    assert first.status == "FAILED"

    h.crash = ""
    h.events.clear()
    resolved_version = "0.27.0"
    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, sandbox_factory)
    continued = await h.pipeline.continue_task(first.task_id)
    assert continued.status == "SUCCEEDED"
    assert h.events == ["tester", "reviewer"]


async def test_continue_with_unverifiable_package_versions_fails_closed(
    repo: Path, tmp_path: Path
) -> None:
    """When installed package versions cannot be verified, continuation fails closed and reruns Tester."""
    h = Harness(repo, tmp_path / "reports")
    h.dependencies = [DependencySpec(ecosystem="python", package="httpx")]

    def sandbox_factory(config: SandboxConfig) -> FakeSandboxRuntime:
        rt = FakeSandboxRuntime(config)
        # venv + pip install succeed, pip list fails / returns empty
        rt.queue_response(exit_code=0, stdout="")
        rt.queue_response(exit_code=0, stdout="Successfully installed httpx")
        rt.queue_response(exit_code=1, stderr="pip unavailable")
        h.runtime = rt
        return rt

    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, sandbox_factory)
    h.crash = "reviewer"
    first = await h.pipeline.run("Use httpx")
    assert first.status == "FAILED"

    h.crash = ""
    h.events.clear()
    h.pipeline = Orchestrator(repo, h.output, h.store, h.factory, sandbox_factory)
    continued = await h.pipeline.continue_task(first.task_id)
    assert continued.status == "SUCCEEDED"
    assert h.events == ["tester", "reviewer"]
