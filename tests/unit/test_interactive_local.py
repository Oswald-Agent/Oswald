"""Exercise committed workspace discovery and loading real saved report formats."""

# Fixture filesystem operations are small and synchronous.

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Never
from unittest.mock import patch
from uuid import uuid4

import pytest
import structlog
from filelock import FileLock

from oswald.core.artifacts.models import PlanSpec
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMRequest, LLMResponse
from oswald.core.orchestrator import PlannerInput, RunResult
from oswald.core.orchestrator.pipeline import Orchestrator, RunInUseError, SavedRunChangedError
from oswald.core.services.interactive import AttemptProgress, ExecutionError, LogEvent, Project
from oswald.core.services.local import LocalExecution
from oswald.core.services.progress import publish_progress
from oswald.core.services.runtime import RuntimeOptions


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(  # noqa: S603
        [shutil.which("git") or "git", *args], cwd=repo, text=True
    ).strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "prototype")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "user.email", "fixture@example.com")
    return repo


async def test_workspace_uses_pinned_commit_and_excludes_unsafe_paths(checkout: Path) -> None:
    (checkout / "docs").mkdir()
    (checkout / "docs" / "é notes.md").touch()
    (checkout / ".env").touch()
    (checkout / ".gitignore").write_text("ignored.ini\n")
    (checkout / "ignored.ini").touch()
    (checkout / "node_modules").mkdir()
    (checkout / "node_modules" / "example.js").touch()
    (checkout / "reports").mkdir()
    (checkout / "reports" / "saved.json").touch()
    if os.name != "nt":
        (checkout / "external").symlink_to(checkout.parent, target_is_directory=True)
        (checkout / 'quotes".md').touch()
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")
    base = git(checkout, "rev-parse", "HEAD")
    (checkout / "added-later.py").touch()
    git(checkout, "add", "added-later.py")
    git(checkout, "commit", "-m", "Next")
    execution = LocalExecution(
        RuntimeOptions(checkout / "docs", checkout / "reports", base_ref=base)
    )
    workspace = await execution.workspace()
    assert workspace.project.name == "repo"
    assert workspace.project.reference == base
    assert ("docs/é notes.md", False) in workspace.paths
    assert ("docs", True) in workspace.paths
    assert {p for p, _ in workspace.paths}.isdisjoint(
        {
            "added-later.py",
            "external",
            "node_modules",
            "reports",
            ".env",
            "ignored.ini",
        }
    )
    git(checkout, "checkout", "--detach", base)
    detached = await LocalExecution(RuntimeOptions(checkout, checkout / ".oswald")).workspace()
    assert detached.project.reference == f"detached {base[:12]}"


async def test_discovery_and_clarification_handle_recovery_and_legacy(checkout: Path) -> None:
    git(checkout, "commit", "--allow-empty", "-m", "Base")
    base = git(checkout, "rev-parse", "HEAD")
    output = checkout.parent / "reports"
    execution = LocalExecution(RuntimeOptions(checkout, output))

    def make_report(**overrides: str) -> tuple[RunResult, Path]:
        run_id = uuid4().hex
        directory = output / run_id
        directory.mkdir(parents=True)
        record = {
            "status": "STOPPED",
            "stage": "planner",
            "reason": "Deliberately unrelated to the actual questions",
            "repo_path": str(checkout),
            "base_commit": base,
        } | overrides
        result = RunResult.model_validate(dict(task_id=run_id, attempts=1, **record))
        (directory / "run.json").write_text(result.model_dump_json())
        request = PlannerInput(
            task_id=run_id,
            request="Fix retry logic\nFurther detail",
            base_commit=base,
            workspace_root=checkout,
        )
        (directory / "request.json").write_text(request.model_dump_json())
        return result, directory

    result, directory = make_report()
    artifact = PlanSpec(
        task_id=result.task_id,
        summary="Need input",
        content="Waiting",
        has_open_questions=True,
        open_questions=["What is the retry limit?"],
    )
    reference = await execution.store.save(result.task_id, "spec", artifact)
    (directory / "run.json").write_text(
        result.model_copy(update={"artifacts": [reference]}).model_dump_json()
    )
    legacy, legacy_directory = make_report(stage="tester", repo_path="")
    raw = json.loads((legacy_directory / "run.json").read_text())
    del raw["network_disabled"]
    (legacy_directory / "run.json").write_text(json.dumps(raw))
    malformed, malformed_directory = make_report()
    (malformed_directory / "run.json").write_text("{")
    incomplete, incomplete_directory = make_report()
    (incomplete_directory / "run.json").unlink()
    completed, _ = make_report(status="SUCCEEDED", stage="reviewer")
    failed, _ = make_report(status="FAILED", stage="coder")

    summaries = {item.id: item for item in await execution.runs()}
    pending = summaries[result.task_id]
    assert pending.title == "Fix retry logic" and pending.current_project
    assert pending.state == "Awaiting clarification"
    assert summaries[completed.task_id].state == "Succeeded"
    assert summaries[failed.task_id].state == "Failed"
    for bad in (legacy, malformed, incomplete):
        assert summaries[bad.task_id].state == "Recovery required"
        assert summaries[bad.task_id].unavailable

    reopened = await execution.resume(result.task_id, lambda event: None)
    assert reopened.clarification is not None
    assert reopened.clarification.questions == ("What is the retry limit?",)
    next((directory / "spec").glob("v*.json")).write_text("{}")
    with pytest.raises(ExecutionError, match="Restore its artifact"):
        await execution.resume(result.task_id, lambda event: None)
    with pytest.raises(ExecutionError, match="Invalid saved run"):
        await execution.resume("../elsewhere", lambda event: None)


async def test_pipeline_declines_locked_or_changed_run(checkout: Path) -> None:
    output = checkout.parent / "reports"
    execution = LocalExecution(RuntimeOptions(checkout, output))

    def never_construct(*args: object) -> Never:
        raise AssertionError("Run lock must be checked before allocating execution resources")

    pipeline = Orchestrator(checkout, output, execution.store, never_construct, never_construct)
    task_id = uuid4().hex
    directory = output / task_id
    directory.mkdir(parents=True)
    old_result = RunResult(
        task_id=task_id, status="STOPPED", stage="coder", reason="paused", attempts=1
    )
    new_result = old_result.model_copy(update={"reason": "updated"})
    (directory / "run.json").write_text(new_result.model_dump_json())
    with (
        FileLock(directory / ".continue.lock"),
        pytest.raises(RunInUseError, match="already being continued"),
    ):
        await pipeline.continue_task(task_id)
    with pytest.raises(SavedRunChangedError, match="saved run has changed"):
        await pipeline.continue_task(task_id, expected_report=old_result)


async def test_adapter_cancellation_persists_before_returning(checkout: Path) -> None:
    git(checkout, "commit", "--allow-empty", "-m", "Base")
    output = checkout.parent / "reports"
    reached_model = asyncio.Event()

    class PendingModel(FakeLLMClient):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            reached_model.set()
            return await asyncio.Future[LLMResponse]()

    execution = LocalExecution(RuntimeOptions(checkout, output))
    previous_logging = structlog.get_config()
    with (
        patch(
            "oswald.core.llm.adapters.litellm_adapter.LiteLLMAdapter", return_value=PendingModel()
        ),
        patch("oswald.core.services.runtime.DockerSandboxRuntime") as sandbox,
    ):
        task = asyncio.create_task(execution.submit("Task to cancel", lambda event: None))
        await asyncio.wait_for(reached_model.wait(), 5)
        task.cancel()
        outcome = await task
    sandbox.assert_not_called()
    assert outcome.state == "Cancelled"
    result = await Orchestrator.read_run(Path(outcome.report).parent)
    assert result.status == "CANCELLED"
    assert not await asyncio.to_thread(Path(result.workspace_root).exists)
    assert await asyncio.to_thread(Path(outcome.patch).is_file)
    assert structlog.get_config() == previous_logging


def test_structured_event_translation_never_emits_provider_fields() -> None:
    events: list[Project | AttemptProgress | LogEvent] = []
    scope = {"agent": "coder", "attempt": 2}
    publish_progress(dict(scope, event="agent.started", tokens_in=0, tokens_out=0), events.append)
    publish_progress(
        dict(
            scope,
            event="agent.llm_completed",
            tokens_in=200,
            tokens_out=12,
            messages="raw-model-request",
        ),
        events.append,
    )
    publish_progress(
        dict(
            scope,
            event="agent.failed",
            tokens_in=None,
            tokens_out=None,
            level="error",
            error="credential",
        ),
        events.append,
    )
    publish_progress(dict(event="run.completed", tokens_in=500, tokens_out=100), events.append)
    assert [event for event in events if isinstance(event, AttemptProgress)] == [
        AttemptProgress("coder", 2, 0, 0),
        AttemptProgress("coder", 2, 200, 12),
        AttemptProgress("coder", 2, None, None),
    ]
    assert [event.text for event in events if isinstance(event, LogEvent)] == [
        "Started",
        "Model response received",
        "Failed. See the saved report.",
    ]
