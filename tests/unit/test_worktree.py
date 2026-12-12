"""Unit tests for Git Worktree Manager."""

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from oswald.core.vcs import (
    DiffResult,
    UnsupportedChangeError,
    WorktreeContext,
    WorktreeError,
    WorktreeManager,
)

_GIT_BIN = shutil.which("git") or "git"


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Create a clean local git repository with an initial commit."""
    repo = tmp_path / "test_repo"
    repo.mkdir()

    def run_git(*args: str) -> None:
        subprocess.run([_GIT_BIN, *args], cwd=str(repo), check=True, capture_output=True)  # noqa: S603

    # Configure local git repository
    run_git("init", "-b", "main")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@oswald.local")

    # Initial commit
    readme = repo / "README.md"
    readme.write_text("# Test Repo\nInitial content\n", encoding="utf-8")

    src = repo / "src"
    src.mkdir()
    (src / "app.py").write_text("def run():\n    return 42\n", encoding="utf-8")

    run_git("add", ".")
    run_git("commit", "-m", "Initial commit")

    return repo


@pytest.fixture
def manager(git_repo: Path, tmp_path: Path) -> WorktreeManager:
    """Provide a WorktreeManager targeting a temporary worktree root."""
    wt_root = tmp_path / "worktrees"
    return WorktreeManager(repo_path=git_repo, worktree_base_dir=wt_root)


# Creation & Context Tests


async def test_create_worktree_success(manager: WorktreeManager, git_repo: Path) -> None:
    """Creates a worktree with the dedicated branch and correct directory layout."""
    ctx = await manager.create_worktree("task-100")

    assert isinstance(ctx, WorktreeContext)
    assert ctx.task_id == "task-100"
    assert ctx.branch_name == "oswald/task-task-100"
    assert ctx.worktree_path.is_dir()
    assert (ctx.worktree_path / "README.md").exists()
    assert (ctx.worktree_path / "src" / "app.py").exists()


async def test_invalid_task_id_rejected(manager: WorktreeManager) -> None:
    """Rejects malformed task IDs with directory traversal characters."""
    with pytest.raises(WorktreeError, match="Invalid task_id"):
        await manager.create_worktree("../escape_dir")

    with pytest.raises(WorktreeError, match="Invalid task_id"):
        await manager.create_worktree("task with spaces")

    with pytest.raises(WorktreeError, match="Invalid task_id"):
        await manager.create_worktree(" task-1 ")

    with pytest.raises(WorktreeError, match="Invalid task_id"):
        await manager.create_worktree("")


async def test_invalid_repo_path_raises(tmp_path: Path) -> None:
    """Raises WorktreeError if target path is not a git repository."""
    non_git_dir = tmp_path / "empty_dir"
    non_git_dir.mkdir()

    with pytest.raises(WorktreeError, match="not a valid Git repository"):
        WorktreeManager(repo_path=non_git_dir)


# Concurrency & Worktree Isolation Tests


async def test_concurrent_worktrees_isolation(manager: WorktreeManager) -> None:
    """Two concurrent worktrees mutate files independently without cross-talk."""
    wt1 = await manager.create_worktree("task-A")
    wt2 = await manager.create_worktree("task-B")

    # Modify file in Task A
    (wt1.worktree_path / "src" / "app.py").write_text("def run():\n    return 'from_A'\n")

    # Add new file in Task B
    (wt2.worktree_path / "new_feature.py").write_text("# Feature B")

    # Assert Task A changes do not exist in Task B
    assert (wt1.worktree_path / "src" / "app.py").read_text() == "def run():\n    return 'from_A'\n"
    assert (wt2.worktree_path / "src" / "app.py").read_text() == "def run():\n    return 42\n"
    assert not (wt1.worktree_path / "new_feature.py").exists()
    assert (wt2.worktree_path / "new_feature.py").exists()

    # Cleanup
    await manager.remove_worktree("task-A")
    await manager.remove_worktree("task-B")


@pytest.mark.integration
async def test_cross_process_worktree_stress(git_repo: Path, tmp_path: Path) -> None:
    script = """
import asyncio, sys
from pathlib import Path
from oswald.core.vcs.worktree import WorktreeManager

async def main():
    manager=WorktreeManager(Path(sys.argv[1]),Path(sys.argv[2]))
    for i in range(3):
        task=f"peer-{sys.argv[3]}-{i}"
        ctx=await manager.create_worktree(task)
        assert (ctx.worktree_path/"README.md").is_file()
        await manager.remove_worktree(task)

asyncio.run(main())
"""

    async def peer(index: int) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, str(git_repo), str(tmp_path / f"out-{index}"), str(index)
        )
        assert await proc.wait() == 0

    await asyncio.gather(*(peer(i) for i in range(4)))
    assert not await WorktreeManager(git_repo).list_worktrees()


# Diff Capture Tests


async def test_get_diff_modified_and_new_files(manager: WorktreeManager) -> None:
    """Captures unified diff for both modified existing files and untracked new files."""
    ctx = await manager.create_worktree("task-diff")

    # Modify existing file
    (ctx.worktree_path / "README.md").write_text("# Modified Header\nNew line\n")

    # Add brand-new file
    (ctx.worktree_path / "src" / "extra.py").write_text("X = 100\n")

    diff_result: DiffResult = await manager.get_diff("task-diff")

    assert diff_result.task_id == "task-diff"
    assert "README.md" in diff_result.files_changed
    assert "src/extra.py" in [f.replace("\\", "/") for f in diff_result.files_changed]
    assert "+# Modified Header" in diff_result.diff
    assert "+X = 100" in diff_result.diff

    await manager.remove_worktree("task-diff")


async def test_get_diff_captures_committed_changes(manager: WorktreeManager) -> None:
    """Captures unified diff against base commit even when changes have been committed."""
    ctx = await manager.create_worktree("task-committed")

    # Modify and commit a file inside the worktree
    (ctx.worktree_path / "README.md").write_text("# Committed Change\n")
    await manager._run_git(["add", "README.md"], cwd=ctx.worktree_path)
    await manager._run_git(
        ["commit", "-m", "Agent commit inside worktree"],
        cwd=ctx.worktree_path,
    )

    # Add an uncommitted file
    (ctx.worktree_path / "uncommitted.txt").write_text("unstaged content\n")

    diff_result: DiffResult = await manager.get_diff("task-committed")

    assert diff_result.task_id == "task-committed"
    assert "README.md" in diff_result.files_changed
    assert "uncommitted.txt" in diff_result.files_changed
    assert "+# Committed Change" in diff_result.diff
    assert "+unstaged content" in diff_result.diff

    await manager.remove_worktree("task-committed")


async def test_get_diff_excludes_oswald_internal_dir(manager: WorktreeManager) -> None:
    """get_diff ignores files inside .oswald directory such as execution logs."""
    ctx = await manager.create_worktree("task-oswald-logs")

    (ctx.worktree_path / "src" / "app.py").write_text(
        "def run():\n    return 99\n", encoding="utf-8"
    )

    logs_dir = ctx.worktree_path / ".oswald" / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "exec_stdout.log").write_text("internal log output\n", encoding="utf-8")

    diff_result: DiffResult = await manager.get_diff("task-oswald-logs")

    assert "src/app.py" in [f.replace("\\", "/") for f in diff_result.files_changed]
    assert not any(".oswald" in f for f in diff_result.files_changed)
    assert ".oswald" not in diff_result.diff
    assert "internal log output" not in diff_result.diff

    await manager.remove_worktree("task-oswald-logs")


async def test_get_diff_nonexistent_worktree_raises(manager: WorktreeManager) -> None:
    """Raises WorktreeError if trying to capture diff on nonexistent task."""
    with pytest.raises(WorktreeError, match="worktree directory does not exist"):
        await manager.get_diff("nonexistent-task")


# Listing and Removal Tests


async def test_list_and_remove_worktree(manager: WorktreeManager) -> None:
    """Lists active worktrees and cleans them up completely."""
    wt = await manager.create_worktree("task-listing")

    active_worktrees = await manager.list_worktrees()
    assert any(w.task_id == "task-listing" for w in active_worktrees)

    # Remove worktree
    await manager.remove_worktree("task-listing")

    assert not wt.worktree_path.exists()
    active_after = await manager.list_worktrees()
    assert not any(w.task_id == "task-listing" for w in active_after)


# Context Manager Lifecycle


async def test_session_context_manager(manager: WorktreeManager) -> None:
    """Async session context manager creates and automatically cleans up worktrees."""
    saved_path: Path | None = None

    async with manager.session("task-ctx") as wt:
        assert wt.worktree_path.is_dir()
        saved_path = wt.worktree_path

    assert saved_path is not None
    assert not saved_path.exists()


async def test_session_context_manager_cleans_on_exception(manager: WorktreeManager) -> None:
    """Async session cleans up resources even if an error is raised inside the block."""
    saved_path: Path | None = None

    with pytest.raises(RuntimeError, match="Simulated agent failure"):
        async with manager.session("task-err") as wt:
            saved_path = wt.worktree_path
            assert saved_path.is_dir()
            raise RuntimeError("Simulated agent failure")

    assert saved_path is not None
    assert not saved_path.exists()


async def test_create_worktree_with_stale_branch(manager: WorktreeManager, git_repo: Path) -> None:
    """create_worktree cleans up leftover branch from an aborted run and succeeds."""
    task_id = "task-stale-branch"
    branch_name = manager.get_branch_name(task_id)

    # Manually create a conflicting branch in git repository without a worktree directory
    await manager._run_git(["branch", branch_name])

    # create_worktree should clean the branch up and succeed
    ctx = await manager.create_worktree(task_id)
    assert ctx.branch_name == branch_name
    assert ctx.worktree_path.is_dir()

    await manager.remove_worktree(task_id)


async def test_remove_worktree_task_scoped_without_global_prune(
    manager: WorktreeManager,
) -> None:
    """Verify remove_worktree uses task-scoped git worktree remove and avoids global prune."""
    task_id = "task-scoped-removal"
    ctx = await manager.create_worktree(task_id)
    assert ctx.worktree_path.is_dir()

    executed_git_commands: list[list[str]] = []
    original_run_git = manager._run_git

    async def tracking_run_git(
        args: list[str], check: bool = True, cwd: Path | None = None
    ) -> tuple[int, str, str]:
        executed_git_commands.append(list(args))
        return await original_run_git(args, check=check, cwd=cwd)

    manager._run_git = tracking_run_git  # type: ignore[assignment]
    await manager.remove_worktree(task_id)

    # Verify task-scoped remove was called
    assert any(
        cmd[:3] == ["worktree", "remove", "--force"] and str(ctx.worktree_path) in cmd
        for cmd in executed_git_commands
    )
    # Verify global prune was NEVER called
    assert not any(cmd[:2] == ["worktree", "prune"] for cmd in executed_git_commands)
    assert not ctx.worktree_path.exists()


async def test_create_worktree_failure_rollback_task_scoped_without_prune(
    manager: WorktreeManager,
) -> None:
    """Verify create_worktree rollback cleans up using task-scoped remove without global prune."""
    task_id = "task-rollback-scoped"
    executed_git_commands: list[list[str]] = []
    original_run_git = manager._run_git

    async def failing_run_git(
        args: list[str], check: bool = True, cwd: Path | None = None
    ) -> tuple[int, str, str]:
        executed_git_commands.append(list(args))
        if args[:2] == ["worktree", "add"]:
            from oswald.core.vcs.exceptions import WorktreeError

            # Simulate worktree add partially creating directory then failing
            target_path = Path(args[4])
            await asyncio.to_thread(target_path.mkdir, parents=True, exist_ok=True)
            raise WorktreeError("Simulated worktree add failure", task_id=task_id)
        return await original_run_git(args, check=check, cwd=cwd)

    manager._run_git = failing_run_git  # type: ignore[assignment]
    with pytest.raises(WorktreeError, match="Failed to create worktree"):
        await manager.create_worktree(task_id)

    # Verify task-scoped remove was called during rollback
    assert any(
        cmd[:3] == ["worktree", "remove", "--force"] and task_id in " ".join(cmd)
        for cmd in executed_git_commands
    )
    # Verify global prune was NEVER called during rollback
    assert not any(cmd[:2] == ["worktree", "prune"] for cmd in executed_git_commands)


async def test_get_diff_excludes_venv_and_node_modules(manager: WorktreeManager) -> None:
    """get_diff ignores .venv and node_modules directories inside the worktree."""
    ctx = await manager.create_worktree("task-deps-exclude")

    (ctx.worktree_path / "src" / "app.py").write_text(
        "def run():\n    return 123\n", encoding="utf-8"
    )
    venv_pkg = ctx.worktree_path / ".venv" / "lib" / "pkg.py"
    venv_pkg.parent.mkdir(parents=True)
    venv_pkg.write_text("X = 1\n", encoding="utf-8")

    nm_pkg = ctx.worktree_path / "node_modules" / "pkg" / "index.js"
    nm_pkg.parent.mkdir(parents=True)
    nm_pkg.write_text("module.exports = 1;\n", encoding="utf-8")

    diff_result = await manager.get_diff("task-deps-exclude")
    normalized = [f.replace("\\", "/") for f in diff_result.files_changed]
    assert "src/app.py" in normalized
    assert not any(f.startswith(".venv") for f in normalized)
    assert not any(f.startswith("node_modules") for f in normalized)
    assert "module.exports" not in diff_result.diff

    await manager.remove_worktree("task-deps-exclude")


async def test_remove_worktree_fallback_handles_readonly_and_prunes(
    manager: WorktreeManager,
) -> None:
    """Fallback rmtree removes read-only files and runs git worktree prune when remove leaves dir."""
    import os
    import stat

    task_id = "task-fallback-prune"
    ctx = await manager.create_worktree(task_id)
    ro_file = ctx.worktree_path / "readonly.txt"
    ro_file.write_text("locked", encoding="utf-8")
    os.chmod(ro_file, stat.S_IREAD)

    executed_git_commands: list[list[str]] = []
    original_run_git = manager._run_git

    async def fake_remove_leaves_dir(
        args: list[str], check: bool = True, cwd: Path | None = None
    ) -> tuple[int, str, str]:
        executed_git_commands.append(list(args))
        if args[:3] == ["worktree", "remove", "--force"]:
            return 1, "", "simulated lock"
        return await original_run_git(args, check=check, cwd=cwd)

    manager._run_git = fake_remove_leaves_dir  # type: ignore[assignment]
    await manager.remove_worktree(task_id)

    assert not ctx.worktree_path.exists()
    assert any(cmd[:2] == ["worktree", "prune"] for cmd in executed_git_commands)


async def test_cancelled_git_operation_exits_before_teardown(
    manager: WorktreeManager,
) -> None:
    """Cancelling an in-flight git operation kills and reaps the child before teardown runs."""
    import sys
    from typing import Any

    task_id = "task-cancel-git"
    ctx = await manager.create_worktree(task_id)

    started = asyncio.Event()
    captured_procs: list[asyncio.subprocess.Process] = []
    original_create = asyncio.create_subprocess_exec

    async def tracking_create_subprocess_exec(
        *args: Any, **kwargs: Any
    ) -> asyncio.subprocess.Process:
        proc = await original_create(*args, **kwargs)
        captured_procs.append(proc)
        started.set()
        return proc

    delayed_file = ctx.worktree_path / "delayed_git.txt"
    slow_cmd = (
        f'! "{sys.executable}" -c "import pathlib, time; time.sleep(1.0); '
        f"pathlib.Path(r'{delayed_file}').write_text('late')\""
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(asyncio, "create_subprocess_exec", tracking_create_subprocess_exec)
        git_task = asyncio.create_task(
            manager._run_git(["-c", f"alias.slow={slow_cmd}", "slow"], cwd=ctx.worktree_path)
        )
        await started.wait()
        await asyncio.sleep(0.05)
        git_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await git_task

    assert captured_procs
    assert all(p.returncode is not None for p in captured_procs)
    assert not any(manager._active_procs.values())

    await manager.remove_worktree(task_id)
    assert not ctx.worktree_path.exists()
    await asyncio.sleep(0.1)
    assert not delayed_file.exists()


async def test_remove_worktree_blocked_when_termination_unconfirmed(
    manager: WorktreeManager,
) -> None:
    """Worktree teardown refuses to proceed if a prior git process could not be confirmed stopped."""
    import sys

    task_id = "task-unconfirmed-git"
    ctx = await manager.create_worktree(task_id)

    async def fake_terminate(
        proc: asyncio.subprocess.Process,
        working_dir: Path,
        wait_timeout: float = 5.0,
    ) -> bool:
        proc.kill()
        await proc.wait()
        manager._unconfirmed_paths.add(ctx.worktree_path.resolve())
        return False

    original_terminate = manager._terminate_git_process
    manager._terminate_git_process = fake_terminate  # type: ignore[method-assign]
    manager._timeout = 0.05

    hang_cmd = f'! "{sys.executable}" -c "import time; time.sleep(1)"'
    with pytest.raises(WorktreeError, match="could not be confirmed"):
        await manager._run_git(
            ["-c", f"alias.hang={hang_cmd}", "hang"],
            cwd=ctx.worktree_path,
        )

    with pytest.raises(WorktreeError, match="did not confirm termination"):
        await manager.remove_worktree(task_id)

    assert ctx.worktree_path.exists()
    manager._unconfirmed_paths.clear()
    manager._terminate_git_process = original_terminate  # type: ignore[method-assign]
    manager._timeout = 30.0
    await manager.remove_worktree(task_id)


async def test_terminate_git_process_signals_group_even_when_parent_exited(
    manager: WorktreeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_terminate_git_process still signals the POSIX process group if proc.returncode is already set."""
    import os
    import signal
    import sys
    from unittest.mock import MagicMock

    fake_proc = MagicMock(spec=asyncio.subprocess.Process)
    fake_proc.pid = 424242
    fake_proc.returncode = 0

    killpg_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(os, "killpg", fake_killpg, raising=False)

    confirmed = await manager._terminate_git_process(fake_proc, manager.repo_path)
    assert confirmed is True
    assert any(pgid == 424242 and sig != 0 for pgid, sig in killpg_calls)
    assert (424242, 0) in killpg_calls


async def test_export_patch_binary_and_text_roundtrip(
    manager: WorktreeManager, git_repo: Path, tmp_path: Path
) -> None:
    """export_patch preserves binary additions, modifications, deletions, and text changes."""
    # Seed a tracked binary file and a file to delete in base commit
    tracked_bin = git_repo / "assets" / "logo.bin"
    tracked_bin.parent.mkdir(parents=True, exist_ok=True)
    tracked_bin.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01\x02\x03")
    doomed_bin = git_repo / "assets" / "old.bin"
    doomed_bin.write_bytes(b"\xde\xad\xbe\xef" * 4)
    doomed_txt = git_repo / "obsolete.txt"
    doomed_txt.write_text("remove me\n", encoding="utf-8")
    await manager._run_git(["add", "."], cwd=git_repo)
    await manager._run_git(["commit", "-m", "Add binary and text fixtures"], cwd=git_repo)

    ctx = await manager.create_worktree("task-binary-roundtrip")

    # Binary addition, modification, deletion
    added_bin_bytes = bytes(range(256)) + b"\x00\xff\xfe\r\n"
    modified_bin_bytes = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(64)))
    (ctx.worktree_path / "assets" / "new.bin").write_bytes(added_bin_bytes)
    (ctx.worktree_path / "assets" / "logo.bin").write_bytes(modified_bin_bytes)
    (ctx.worktree_path / "assets" / "old.bin").unlink()

    # Text addition, modification, deletion
    (ctx.worktree_path / "README.md").write_text("# Updated\n", encoding="utf-8")
    (ctx.worktree_path / "src" / "added.py").write_text("VAL = 1\n", encoding="utf-8")
    (ctx.worktree_path / "obsolete.txt").unlink()

    patch_file = tmp_path / "final.patch"
    diff_result = await manager.export_patch("task-binary-roundtrip", patch_file)
    assert "GIT binary patch" not in diff_result.diff
    assert "Binary files" in diff_result.diff
    assert b"GIT binary patch" in diff_result.patch_bytes
    assert patch_file.read_bytes() == diff_result.patch_bytes

    # Replay onto a fresh worktree at the pinned base commit
    replay_dir = tmp_path / "replay"
    await manager._run_git(
        ["worktree", "add", "--detach", str(replay_dir), ctx.base_ref],
        cwd=git_repo,
    )
    await manager._run_git(
        ["apply", "--whitespace=nowarn", "--", str(patch_file)],
        cwd=replay_dir,
    )

    assert (replay_dir / "assets" / "new.bin").read_bytes() == added_bin_bytes
    assert (replay_dir / "assets" / "logo.bin").read_bytes() == modified_bin_bytes
    assert not (replay_dir / "assets" / "old.bin").exists()
    assert (replay_dir / "README.md").read_text(encoding="utf-8") == "# Updated\n"
    assert (replay_dir / "src" / "added.py").read_text(encoding="utf-8") == "VAL = 1\n"
    assert not (replay_dir / "obsolete.txt").exists()

    await manager._run_git(["worktree", "remove", "--force", str(replay_dir)], cwd=git_repo)
    await manager.remove_worktree("task-binary-roundtrip")


async def test_get_diff_intent_to_add_failure_raises(manager: WorktreeManager) -> None:
    """get_diff raises WorktreeError instead of ignoring git add -N failures."""
    await manager.create_worktree("task-add-n-fail")
    original_run_git_bytes = manager._run_git_bytes

    async def failing_add_n(
        args: list[str],
        cwd: Path | None = None,
        check: bool = True,
        env: dict[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> tuple[int, bytes, str]:
        if args[:2] == ["add", "-N"]:
            if check:
                raise WorktreeError("fatal: index.lock exists", details="index.lock exists")
            return 128, b"", "fatal: index.lock exists"
        return await original_run_git_bytes(
            args, cwd=cwd, check=check, env=env, input_bytes=input_bytes
        )

    manager._run_git_bytes = failing_add_n  # type: ignore[method-assign]
    with pytest.raises(WorktreeError, match=r"index\.lock"):
        await manager.get_diff("task-add-n-fail")

    await manager.remove_worktree("task-add-n-fail")


async def test_get_diff_rejects_unsupported_gitlink_change(manager: WorktreeManager) -> None:
    """get_diff raises UnsupportedChangeError when a nested gitlink/submodule is present."""
    ctx = await manager.create_worktree("task-gitlink")
    nested = ctx.worktree_path / "subrepo"
    nested.mkdir()
    await manager._run_git(["init", "-b", "main"], cwd=nested)
    await manager._run_git(["config", "user.name", "T"], cwd=nested)
    await manager._run_git(["config", "user.email", "t@t"], cwd=nested)
    (nested / "inner.txt").write_text("inner\n", encoding="utf-8")
    await manager._run_git(["add", "."], cwd=nested)
    await manager._run_git(["commit", "-m", "nested commit"], cwd=nested)
    await manager._run_git(["add", "subrepo"], cwd=ctx.worktree_path)

    with pytest.raises(UnsupportedChangeError, match="submodule/gitlink"):
        await manager.get_diff("task-gitlink")

    await manager.remove_worktree("task-gitlink")


async def test_export_patch_rejects_unreplayable_patch(
    manager: WorktreeManager, tmp_path: Path
) -> None:
    """verify_patch raises UnsupportedChangeError when patch cannot replay on base."""
    await manager.create_worktree("task-unreplayable")
    with pytest.raises(UnsupportedChangeError, match="cannot be replayed cleanly"):
        await manager.verify_patch(
            "HEAD",
            b"diff --git a/missing.txt b/missing.txt\n"
            b"--- a/missing.txt\n+++ b/missing.txt\n"
            b"@@ -1 +1 @@\n-old\n+new\n",
            task_id="task-unreplayable",
        )
    await manager.remove_worktree("task-unreplayable")


async def test_get_diff_rejects_unmerged_index_conflict(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """get_diff raises UnsupportedChangeError when the worktree has unmerged index stages."""
    # Create a branch with a conflicting change on README.md
    await manager._run_git(["checkout", "-b", "other"], cwd=git_repo)
    (git_repo / "README.md").write_text("# Other Branch\nConflict line\n", encoding="utf-8")
    await manager._run_git(["add", "README.md"], cwd=git_repo)
    await manager._run_git(["commit", "-m", "Other change"], cwd=git_repo)
    await manager._run_git(["checkout", "main"], cwd=git_repo)

    ctx = await manager.create_worktree("task-unmerged")
    (ctx.worktree_path / "README.md").write_text(
        "# Task Branch\nDifferent line\n", encoding="utf-8"
    )
    await manager._run_git(["add", "README.md"], cwd=ctx.worktree_path)
    await manager._run_git(["commit", "-m", "Task change"], cwd=ctx.worktree_path)

    # Trigger an unresolved merge conflict in the task worktree
    code, _, _ = await manager._run_git(["merge", "other"], cwd=ctx.worktree_path, check=False)
    assert code != 0

    with pytest.raises(UnsupportedChangeError, match="Unmerged conflict"):
        await manager.get_diff("task-unmerged")

    await manager.remove_worktree("task-unmerged")


async def test_diff_inventory_uses_rename_destination(manager: WorktreeManager) -> None:
    ctx = await manager.create_worktree("rename")
    assert not (await manager.get_diff("rename")).files_changed
    destination = "new name ü.md"
    (ctx.worktree_path / "README.md").rename(ctx.worktree_path / destination)
    diff = await manager.get_diff("rename")
    assert diff.files_changed == [destination]
    assert "rename to" in diff.diff
