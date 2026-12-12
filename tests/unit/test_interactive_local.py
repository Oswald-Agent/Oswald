"""Exercise committed workspace discovery and loading real saved report formats."""

# Fixture filesystem operations are small and synchronous.

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Never, cast
from unittest.mock import patch
from uuid import uuid4

import pytest
import structlog
from filelock import FileLock
from pydantic_settings import SettingsConfigDict

from oswald.cli.tui.app import OswaldApp
from oswald.cli.tui.review import ReviewScreen
from oswald.config import Settings
from oswald.core.agents.coder import CoderAgent
from oswald.core.agents.reviewer import ReviewerAgent
from oswald.core.agents.tester import TesterAgent
from oswald.core.artifacts.models import PlanSpec
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMRequest, LLMResponse
from oswald.core.orchestrator import PlannerInput, RunResult
from oswald.core.orchestrator.pipeline import Orchestrator, RunInUseError, SavedRunChangedError
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.services.interactive import (
    AttemptProgress,
    ExecutionError,
    LogEvent,
    ModelEntryInput,
    Outcome,
    Project,
)
from oswald.core.services.local import LocalExecution
from oswald.core.services.progress import publish_progress
from oswald.core.services.runtime import RuntimeOptions, build_orchestrator
from oswald.core.vcs.folder import create_folder_baseline, private_git_env
from oswald.core.vcs.worktree import WorktreeManager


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


@pytest.mark.parametrize("unborn", [False, True])
async def test_folder_launch_and_path_completion(
    tmp_path: Path, unborn: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    root = tmp_path / "demo"
    root.mkdir()
    if unborn:
        git(root, "init", "-b", "main")
    output = root / "reports"
    execution = LocalExecution(RuntimeOptions(root, output))
    empty = await execution.workspace()
    assert empty.project == Project("demo", "Folder")
    assert empty.paths == ()
    assert not output.exists()

    (root / ".gitignore").write_text("ignored.txt\n")
    (root / "ignored.txt").touch()
    (root / ".env").touch()
    (root / "secrets.pem").touch()
    output.mkdir()
    (output / "saved.json").touch()
    if hasattr(os, "mkfifo"):
        (root / "outside").symlink_to(tmp_path, target_is_directory=True)
        os.mkfifo(root / "named-pipe")
    assert (await execution.workspace()).paths == ((".gitignore", False),)

    app = OswaldApp(execution)
    async with app.run_test() as pilot:
        await app.workers.wait_for_complete()
        assert "demo" in str(app.heading.content)
        assert "Folder" in str(app.heading.content)
        assert not app.log_view.lines
        (root / "new.py").touch()
        await pilot.press("at", "n", "e", "w")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert ("new.py", False) in app.composer.paths
        assert app.composer.suggestions.option_count == 1
        await pilot.press("tab")
        assert app.composer.prompt.text == "@new.py "
    explicit = LocalExecution(RuntimeOptions(root, output, base_ref="missing"))
    with pytest.raises(ExecutionError, match=r"requires a Git repository|Cannot resolve Git base"):
        await explicit.submit("Check the folder", lambda event: None)
    assert not (root / ".git").exists() or unborn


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
    saved = result.model_copy(update={"artifacts": [reference]})
    (directory / "run.json").write_text(saved.model_dump_json(exclude={"workspace_kind"}))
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
        pytest.raises(RunInUseError, match=f"Task {task_id} is busy"),
    ):
        await pipeline.continue_task(task_id)
    with pytest.raises(SavedRunChangedError, match="saved run has changed"):
        await pipeline.continue_task(task_id, expected_report=old_result)


@pytest.mark.parametrize("folder", [False, True])
async def test_adapter_cancellation_persists_before_returning(checkout: Path, folder: bool) -> None:
    if folder:
        root = checkout.parent / "demo"
        root.mkdir()
    else:
        root = checkout
        git(checkout, "commit", "--allow-empty", "-m", "Base")
    output = checkout.parent / "reports"
    reached_model = asyncio.Event()

    class PendingModel(FakeLLMClient):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            reached_model.set()
            return await asyncio.Future[LLMResponse]()

    execution = LocalExecution(RuntimeOptions(root, output))
    previous_logging = structlog.get_config()
    with (
        patch(
            "oswald.core.llm.adapters.litellm_adapter.LiteLLMAdapter", return_value=PendingModel()
        ),
        patch("oswald.core.services.runtime.DockerSandboxRuntime") as sandbox,
        patch("oswald.core.services.runtime.preflight_check"),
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
    if folder:
        assert (Path(outcome.report).parent / "baseline" / ".git").is_dir()
        assert not (root / ".git").exists()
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


async def _patch_report(
    repo: Path,
    edit: Callable[[Path], None],
    *,
    current_repo: Path | None = None,
    folder: bool = False,
) -> tuple[LocalExecution, Path, Outcome]:
    run_id = uuid4().hex
    output = repo / ".oswald" / "runs" if folder else repo.parent / "reports"
    report = output / run_id
    report.mkdir(parents=True)
    baseline = repo
    if folder:
        baseline, _ = await create_folder_baseline(repo, output, report)
    manager = WorktreeManager(
        baseline,
        worktree_base_dir=report / "workspace",
        git_env=private_git_env() if folder else None,
    )
    context = await manager.create_worktree(run_id)
    try:
        edit(context.worktree_path)
        diff = await manager.get_diff(run_id, include_binary=True)
    finally:
        await manager.remove_worktree(run_id)
    artifact = report / "final.patch"
    artifact.write_bytes(diff.patch_bytes)
    result = RunResult(
        task_id=run_id,
        status="SUCCEEDED",
        stage="reviewer",
        reason="complete",
        attempts=1,
        base_commit=context.base_ref,
        repo_path=str(repo),
        workspace_kind="folder" if folder else "git",
        patch_path=str(artifact),
    )
    (report / "run.json").write_text(result.model_dump_json())
    execution = LocalExecution(RuntimeOptions(current_repo or repo, output))
    outcome = await execution.resume(run_id, lambda _: None)
    return execution, artifact, outcome


async def test_saved_folder_run_can_review_and_apply_selected_files(tmp_path: Path) -> None:
    folder = tmp_path / "demo"
    folder.mkdir()
    existing = folder / "existing.txt"
    existing.write_bytes(b"original\r\n")

    def edit(tree: Path) -> None:
        (tree / "added.txt").write_text("accepted addition\n")
        (tree / "existing.txt").write_bytes(b"generated\r\n")
        (tree / "rejected.txt").write_text("rejected addition\n")

    execution, artifact, outcome = await _patch_report(folder, edit, folder=True)
    assert outcome.review is not None, outcome.review_error
    baseline_index = artifact.parent / "baseline" / ".git" / "index"
    index = baseline_index.read_bytes()
    patch_data = artifact.read_bytes()

    app = OswaldApp(execution)
    async with app.run_test() as pilot:
        app.composer.prompt.load_text("/resume")
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        assert isinstance(app.screen, ReviewScreen)
        screen = app.screen
        await pilot.press("a", "down", "a", "down", "r")
        existing.write_bytes(b"user edit\r\n")
        await pilot.click("#review-apply")
        await app.workers.wait_for_complete()
        assert app.screen is screen
        assert "Git preflight failed" in str(screen.error.content)
        assert existing.read_bytes() == b"user edit\r\n"
        assert not (folder / "added.txt").exists()
        assert not (folder / "rejected.txt").exists()

        existing.write_bytes(b"original\r\n")
        await pilot.pause(0.25)
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.screen is not screen

    assert existing.read_bytes() == b"generated\r\n"
    assert (folder / "added.txt").read_text() == "accepted addition\n"
    assert not (folder / "rejected.txt").exists()
    assert not (folder / ".git").exists()
    assert artifact.read_bytes() == patch_data
    assert baseline_index.read_bytes() == index


async def test_review_mixed_application_preserves_index_and_artifacts(checkout: Path) -> None:
    file_names = ("a.py", "b.py", "c.py", "d.py")
    for name in (*file_names, "staged", "unstaged"):
        (checkout / name).write_text("original\n")
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")

    def edit(tree: Path) -> None:
        for name in file_names:
            (tree / name).write_text(f"generated {name}\n")

    other_repo = checkout.parent / "other"
    other_repo.mkdir()
    git(other_repo, "init")
    execution, artifact, outcome = await _patch_report(checkout, edit, current_repo=other_repo)
    assert outcome.review is not None, outcome.review_error
    review = outcome.review
    assert [file.destination for file in review.files] == list(file_names)
    assert review.repository == str(checkout)

    (checkout / "staged").write_text("staged edit\n")
    git(checkout, "add", "staged")
    (checkout / "unstaged").write_text("unstaged edit\n")
    (checkout / "untracked").write_text("untracked edit\n")
    index = (checkout / ".git" / "index").read_bytes()
    patch_bytes = artifact.read_bytes()
    report_bytes = artifact.with_name("run.json").read_bytes()
    assert all((checkout / name).read_text() == "original\n" for name in file_names)

    await execution.complete_review(review.run_id, (True, False, True, False))
    assert [(checkout / name).read_text() for name in file_names] == [
        "generated a.py\n",
        "original\n",
        "generated c.py\n",
        "original\n",
    ]
    assert (checkout / ".git" / "index").read_bytes() == index
    for name in ("staged", "unstaged", "untracked"):
        assert (checkout / name).read_text() == f"{name} edit\n"
    assert not (other_repo / "a.py").exists()
    assert artifact.read_bytes() == patch_bytes
    assert artifact.with_name("run.json").read_bytes() == report_bytes
    with pytest.raises(ExecutionError, match="already complete"):
        await execution.complete_review(review.run_id, (True, False, True, False))


async def test_review_conflict_leaves_every_file_unchanged_and_can_retry(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER_KEY", "test-key")
    for name in ("a.py", "b.py"):
        (checkout / name).write_text("original\n")
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")

    def edit(tree: Path) -> None:
        for name in ("a.py", "b.py"):
            (tree / name).write_text("generated\n")

    execution, _, outcome = await _patch_report(checkout, edit)
    assert outcome.review is not None, outcome.review_error
    (checkout / "b.py").write_text("user edit\n")

    # Supply the completed run at the pipeline boundary. The review uses the real
    # local service, saved artifacts, and both Git commands.
    with patch.object(execution, "submit", return_value=outcome):
        app = OswaldApp(execution)
        async with app.run_test() as pilot:
            app.composer.prompt.load_text("Generate changes")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert isinstance(app.screen, ReviewScreen)
            screen = app.screen
            await pilot.press("a", "down", "a")
            await pilot.click("#review-apply")
            await app.workers.wait_for_complete()
            assert app.screen is screen
            assert "Git preflight failed" in str(screen.error.content)
            assert "b.py" in str(screen.error.content)
            assert "2 Accepted · 0 Rejected · 0 Pending" in str(screen.counts.content)
            assert not screen.apply_button.disabled
            assert (checkout / "a.py").read_text() == "original\n"
            assert (checkout / "b.py").read_text() == "user edit\n"

            (checkout / "b.py").write_text("original\n")
            await pilot.pause(0.25)  # Allow Textual's button press animation to finish.
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.screen is not screen
            assert all((checkout / name).read_text() == "generated\n" for name in ("a.py", "b.py"))


@pytest.mark.skipif(os.name == "nt", reason="Executable file modes require POSIX")
async def test_review_applies_renames_modes_and_git_quoted_paths(checkout: Path) -> None:
    for name in ('é "old" name.py', "delete.py", "script", "tab\tfile", "type-change"):
        (checkout / name).write_bytes(b"no final newline")
    (checkout / "delete.py").write_bytes(b"deleted content")
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")

    def edit(tree: Path) -> None:
        (tree / 'é "old" name.py').rename(tree / 'é "new" name.py')
        (tree / "delete.py").unlink()
        (tree / "another b/path").parent.mkdir()
        (tree / "another b/path").write_bytes(b"added without newline")
        (tree / "script").chmod(0o755)
        (tree / "tab\tfile").write_bytes(b"changed without newline")
        (tree / "type-change").unlink()
        (tree / "type-change").symlink_to("script")

    execution, artifact, outcome = await _patch_report(checkout, edit)
    assert outcome.review is not None, outcome.review_error
    assert {(file.source, file.destination, file.kind) for file in outcome.review.files} == {
        (None, "another b/path", "Added"),
        ("delete.py", None, "Deleted"),
        ('é "old" name.py', 'é "new" name.py', "Renamed"),
        ("script", "script", "Mode changed"),
        ("tab\tfile", "tab\tfile", "Modified"),
        ("type-change", "type-change", "Replaced"),
    }
    assert b"\\ No newline at end of file" in artifact.read_bytes()
    await execution.complete_review(outcome.review.run_id, (True,) * 6)
    assert not (checkout / "delete.py").exists()
    assert not (checkout / 'é "old" name.py').exists()
    assert (checkout / 'é "new" name.py').read_bytes() == b"no final newline"
    assert (checkout / "another b/path").read_bytes() == b"added without newline"
    assert (checkout / "tab\tfile").read_bytes() == b"changed without newline"
    assert (checkout / "script").stat().st_mode & 0o111
    assert (checkout / "type-change").readlink() == Path("script")


async def test_review_validates_patch_and_repository_before_apply(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (checkout / "a.py").write_text("original\n")
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")

    def edit(tree: Path) -> None:
        (tree / "a.py").write_text("generated\n")

    execution, artifact, outcome = await _patch_report(checkout, edit)
    assert outcome.review is not None, outcome.review_error
    run_id = outcome.review.run_id
    original = artifact.read_bytes()
    artifact.write_bytes(original.replace(b"+generated", b"+tampered"))
    with pytest.raises(ExecutionError, match=r"final\.patch changed"):
        await execution.complete_review(run_id, (True,))
    artifact.write_bytes(original)

    moved = checkout.with_name("relocated")
    await asyncio.to_thread(checkout.rename, moved)
    with pytest.raises(ExecutionError, match="original Git repository"):
        await execution.complete_review(run_id, (True,))
    await asyncio.to_thread(checkout.mkdir)
    with pytest.raises(ExecutionError, match="original Git repository"):
        await execution.complete_review(run_id, (True,))
    await asyncio.to_thread(checkout.rmdir)
    await asyncio.to_thread(moved.rename, checkout)
    assert (checkout / "a.py").read_text() == "original\n"

    monkeypatch.setenv("GIT_DIR", str(checkout.parent / "unrelated.git"))
    await execution.complete_review(run_id, (True,))
    assert (checkout / "a.py").read_text() == "generated\n"


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        (b"", ""),
        (b"not a patch\n", "Expected a Git unified diff"),
        (b"diff --git a/a.py b/a.py\nindex 123..456 100644\n", "no changes"),
        (
            b"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1 @@\n-old\n+new\n",
            "line counts",
        ),
        (
            b"diff --git a/a.py b/a.py\nindex 123..456 100644\nBinary files a/a.py and b/a.py differ\n",
            "Binary changes",
        ),
        (
            b"diff --git a/../a.py b/../a.py\nold mode 100644\nnew mode 100755\n",
            "Unsafe repository-relative path",
        ),
    ],
)
async def test_unreviewable_artifacts_have_no_review(
    checkout: Path, replacement: bytes, error: str
) -> None:
    git(checkout, "commit", "--allow-empty", "-m", "Base")
    execution, artifact, original = await _patch_report(checkout, lambda _: None)
    assert original.review is None
    artifact.write_bytes(replacement)
    reloaded = await execution.resume(artifact.parent.name, lambda _: None)
    assert reloaded.state == "Succeeded"
    assert reloaded.review is None
    if error:
        assert error in reloaded.review_error
    else:
        assert not reloaded.review_error


async def test_review_reports_structural_dependencies_and_allows_rejecting_everything(
    checkout: Path,
) -> None:
    (checkout / "path").write_text("original\n")
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "Base")

    def edit(tree: Path) -> None:
        (tree / "path").unlink()
        (tree / "path").mkdir()
        (tree / "path" / "child").write_text("generated\n")

    execution, artifact, outcome = await _patch_report(checkout, edit)
    assert outcome.review is not None, outcome.review_error
    index = (checkout / ".git" / "index").read_bytes()
    patch = artifact.read_bytes()
    with pytest.raises(ExecutionError, match="overlap"):
        await execution.complete_review(outcome.review.run_id, (True, False))
    await execution.complete_review(outcome.review.run_id, (False, False))
    assert (checkout / "path").read_text() == "original\n"
    assert (checkout / ".git" / "index").read_bytes() == index
    assert artifact.read_bytes() == patch
    with pytest.raises(ExecutionError, match="already complete"):
        await execution.complete_review(outcome.review.run_id, (False, False))


async def test_local_execution_model_crud_persistence_and_orchestrator_wiring(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LocalExecution manages multiple model keys/URLs, masks secrets, and wires agents."""
    for env in (
        "LLM_PROVIDER_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SUBQ_API_KEY",
        "EXPLABS_API_KEY",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(env, raising=False)

    monkeypatch.setattr(Settings, "model_config", SettingsConfigDict(env_file=None, extra="ignore"))
    models_file = tmp_path / "config" / "models.json"
    execution = LocalExecution(
        RuntimeOptions(checkout, tmp_path / "runs"),
        settings=Settings(),
        models_path=models_file,
    )

    initial = await execution.model_state()
    assert not initial.providers_ready
    assert not initial.has_unsaved_changes

    with pytest.raises(ExecutionError, match="Model identifier"):
        await execution.save_model_entry(ModelEntryInput(None, "Bad", "   ", "sk-1", None))
    with pytest.raises(ExecutionError, match="http://"):
        await execution.save_model_entry(
            ModelEntryInput(None, "Bad URL", "openai/gpt-4o", "sk-1", "ftp://invalid")
        )

    after_first = await execution.save_model_entry(
        ModelEntryInput(
            id=None,
            label="Work OpenAI",
            model="openai/gpt-4o",
            api_key="sk-work-openai-1234",
            base_url="https://proxy.example.com/v1",
            targets=("planner", "coder"),
        )
    )
    assert after_first.has_unsaved_changes
    assert not after_first.providers_ready  # tester & reviewer still lack credentials
    assert after_first.entries[0].masked_key == "****1234"
    assert "sk-work-openai-1234" not in str(after_first)

    after_second = await execution.save_model_entry(
        ModelEntryInput(
            id=None,
            label="Local Ollama",
            model="ollama/qwen3.5:9b",
            api_key="",
            base_url="http://localhost:11434",
            targets=("tester", "reviewer"),
        )
    )
    assert after_second.providers_ready

    # Edit preserves key when api_key=None
    first_id = after_second.entries[0].id
    after_edit = await execution.save_model_entry(
        ModelEntryInput(
            id=first_id,
            label="Work OpenAI Renamed",
            model="openai/gpt-4o",
            api_key=None,
            base_url="https://proxy.example.com/v1",
            targets=("planner", "coder"),
        )
    )
    assert after_edit.entries[0].label == "Work OpenAI Renamed"
    assert after_edit.entries[0].masked_key == "****1234"

    persisted = await execution.persist_models()
    assert not persisted.has_unsaved_changes
    assert models_file.is_file()

    # Build orchestrator with persisted config and verify per-agent model wiring
    reloaded = LocalExecution(
        RuntimeOptions(checkout, tmp_path / "runs"),
        settings=Settings(),
        models_path=models_file,
    )
    reloaded_state = await reloaded.model_state()
    assert reloaded_state.providers_ready
    assert {a.role: a.model for a in reloaded_state.agents} == {
        "planner": "openai/gpt-4o",
        "coder": "openai/gpt-4o",
        "tester": "ollama/qwen3.5:9b",
        "reviewer": "ollama/qwen3.5:9b",
    }

    orch = build_orchestrator(
        RuntimeOptions(
            checkout,
            tmp_path / "runs",
            settings=reloaded._settings,
            user_models=reloaded._user_models,
        )
    )
    agents = orch.agents(checkout, cast(Any, object()), cast(Any, object()))
    assert isinstance(agents.coder, CoderAgent)
    assert isinstance(agents.tester, TesterAgent)
    assert isinstance(agents.reviewer, ReviewerAgent)
    assert agents.coder.model == "openai/gpt-4o"
    assert agents.tester.model == "ollama/qwen3.5:9b"
    assert agents.reviewer.model == "ollama/qwen3.5:9b"

    # Deleting an entry unbinds its agents
    after_delete = await reloaded.delete_model_entry(first_id)
    assert not after_delete.providers_ready


async def test_local_execution_surfaces_sandbox_preflight_diagnostic(tmp_path: Path) -> None:
    """SandboxError raised during preflight surfaces to the TUI as ExecutionError with details."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    execution = LocalExecution(RuntimeOptions(repo, tmp_path / "runs"))
    diagnostic = (
        "Unsupported Docker host OS 'windows': Oswald V1 sandboxes require a Linux Docker daemon."
    )
    with (
        patch("oswald.core.services.runtime.preflight_check", side_effect=SandboxError(diagnostic)),
        pytest.raises(ExecutionError, match="Unsupported Docker host OS 'windows'"),
    ):
        await execution.submit("Do task", lambda _event: None)
