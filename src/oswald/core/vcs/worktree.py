"""Git worktree manager for task-level workspace and branch isolation.

Creates, inspects, diffs, and cleans up task-specific Git worktrees in a designated
temporary directory, allowing concurrent agent tasks on the same repository with zero
filesystem collision or lock contention.
"""

import asyncio
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import structlog

from oswald.core.vcs.exceptions import WorktreeError
from oswald.core.vcs.models import DiffResult, WorktreeContext

_TASK_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.]+$")
_DIFF_EXCLUDES = (
    ":!.oswald",
    ":!.venv",
    ":!node_modules",
    ":(exclude)__pycache__",
    ":!.pytest_cache",
)
_IGNORED_DIFF_PREFIXES = (
    ".oswald",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
)


def _handle_rmtree_exc(func: Callable[[str], object], path: str, exc: BaseException) -> None:
    """Clear read-only attribute on Windows PermissionError and retry removal."""
    if isinstance(exc, PermissionError):
        with suppress(OSError):
            os.chmod(path, stat.S_IWRITE)
            func(path)
            return
    raise exc


def _rmtree_windows_safe(path: Path, retries: int = 3, delay_seconds: float = 0.1) -> None:
    """Remove a directory tree with read-only handling and brief retries for Windows locks."""
    for attempt in range(retries):
        if not path.exists():
            return
        try:
            shutil.rmtree(path, onexc=_handle_rmtree_exc)
            return
        except OSError:
            if attempt + 1 < retries:
                time.sleep(delay_seconds)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


class WorktreeManager:
    """Manages task-isolated Git worktrees and branches.

    Each task gets its own dedicated worktree directory and branch
    (oswald/task-<task_id>). All mutations and tests occur strictly inside this
    isolated folder.
    """

    def __init__(
        self,
        repo_path: Path,
        worktree_base_dir: Path | None = None,
        command_timeout_seconds: float = 30.0,
    ) -> None:
        self.repo_path = repo_path.resolve()
        if not (self.repo_path / ".git").exists():
            raise WorktreeError(f"Provided path is not a valid Git repository: {self.repo_path}")

        if worktree_base_dir is not None:
            self.worktree_base_dir = worktree_base_dir.resolve()
        else:
            self.worktree_base_dir = Path(tempfile.gettempdir()) / "oswald_worktrees"

        self.worktree_base_dir.mkdir(parents=True, exist_ok=True)
        self._timeout = command_timeout_seconds
        self._log = structlog.get_logger(component="vcs.worktree")
        self._active_contexts: dict[str, WorktreeContext] = {}
        self._active_procs: dict[Path, set[asyncio.subprocess.Process]] = {}
        self._unconfirmed_paths: set[Path] = set()

    def _track_proc(self, working_dir: Path, proc: asyncio.subprocess.Process) -> None:
        key = working_dir.resolve()
        self._active_procs.setdefault(key, set()).add(proc)

    def _untrack_proc(self, working_dir: Path, proc: asyncio.subprocess.Process) -> None:
        key = working_dir.resolve()
        procs = self._active_procs.get(key)
        if procs is not None:
            procs.discard(proc)
            if not procs:
                self._active_procs.pop(key, None)

    def _assert_path_clean(self, path: Path, task_id: str = "") -> None:
        resolved = path.resolve()
        for candidate in (resolved, self.repo_path):
            if candidate in self._unconfirmed_paths:
                raise WorktreeError(
                    f"Previous git operation did not confirm termination on '{candidate}'",
                    task_id=task_id,
                )
        active = self._active_procs.get(resolved)
        if active and any(p.returncode is None for p in active):
            raise WorktreeError(
                f"Git operation is still active on '{resolved}'",
                task_id=task_id,
            )

    async def _terminate_git_process(
        self,
        proc: asyncio.subprocess.Process,
        working_dir: Path,
        wait_timeout: float = 5.0,
    ) -> bool:
        """Terminate a git subprocess and its process group, confirming all processes exited."""
        if sys.platform != "win32":
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)

        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=wait_timeout)
            except (TimeoutError, OSError):
                self._unconfirmed_paths.add(working_dir)
                return False

        if sys.platform != "win32":
            deadline = time.monotonic() + wait_timeout
            while True:
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                except OSError:
                    self._unconfirmed_paths.add(working_dir)
                    return False
                if time.monotonic() >= deadline:
                    self._unconfirmed_paths.add(working_dir)
                    return False
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await asyncio.sleep(0.02)

        return proc.returncode is not None

    def _validate_task_id(self, task_id: str) -> None:
        """Enforce strict safe naming for task IDs to prevent path traversal."""
        if not task_id or not _TASK_ID_PATTERN.match(task_id):
            raise WorktreeError(
                f"Invalid task_id '{task_id}'. Must be alphanumeric with dashes/underscores/dots only."
            )

    def get_worktree_path(self, task_id: str) -> Path:
        """Derive the deterministic filesystem path for a task worktree."""
        self._validate_task_id(task_id)
        return self.worktree_base_dir / f"task-{task_id}"

    def get_branch_name(self, task_id: str) -> str:
        """Derive the deterministic Git branch name for a task worktree."""
        self._validate_task_id(task_id)
        return f"oswald/task-{task_id}"

    async def _run_git(
        self,
        args: list[str],
        cwd: Path | None = None,
        check: bool = True,
    ) -> tuple[int, str, str]:
        """Execute a git command asynchronously with timeout and error capturing."""
        working_dir = (cwd or self.repo_path).resolve()
        self._assert_path_clean(working_dir)
        cmd = ["git", *args]
        proc: asyncio.subprocess.Process | None = None

        try:
            spawn_kwargs: dict[str, Any] = {}
            if os.name != "nt":
                spawn_kwargs["start_new_session"] = True
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(working_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,
            )
            self._track_proc(working_dir, proc)
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self._timeout,
            )
        except TimeoutError as exc:
            confirmed = True
            if proc is not None:
                confirmed = await self._terminate_git_process(proc, working_dir)
            if not confirmed:
                raise WorktreeError(
                    f"Git command timed out after {self._timeout}s and process termination "
                    f"could not be confirmed for '{working_dir}': {' '.join(cmd)}"
                ) from exc
            raise WorktreeError(
                f"Git command timed out after {self._timeout}s: {' '.join(cmd)}"
            ) from exc
        except asyncio.CancelledError:
            if proc is not None:
                await self._terminate_git_process(proc, working_dir)
            raise
        except OSError as exc:
            raise WorktreeError(f"Failed to execute git process: {exc}") from exc
        finally:
            if proc is not None:
                self._untrack_proc(working_dir, proc)

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        exit_code = proc.returncode if proc.returncode is not None else 1

        if check and exit_code != 0:
            raise WorktreeError(
                f"Git command failed ({exit_code}): {' '.join(cmd)}\nStderr: {stderr.strip()}",
                details=stderr.strip(),
            )

        return exit_code, stdout, stderr

    async def create_worktree(
        self,
        task_id: str,
        base_ref: str = "HEAD",
    ) -> WorktreeContext:
        """Create a dedicated Git worktree and branch for a task.

        Args:
            task_id: Unique task identifier.
            base_ref: Commit SHA, branch, or tag to branch from (defaults to HEAD).

        Returns:
            WorktreeContext representing the active worktree.

        Raises:
            WorktreeError: If creation fails or task_id is invalid.
        """
        self._validate_task_id(task_id)
        worktree_path = self.get_worktree_path(task_id)
        self._assert_path_clean(worktree_path, task_id=task_id)
        branch_name = self.get_branch_name(task_id)

        # Clean up any leftover previous run with the same task_id
        await self.remove_worktree(task_id)

        # Resolve base commit SHA
        _, base_sha, _ = await self._run_git(["rev-parse", base_ref])
        base_commit = base_sha.strip()

        self._log.info(
            "worktree.creating",
            task_id=task_id,
            branch=branch_name,
            path=str(worktree_path),
            base_commit=base_commit,
        )

        try:
            await self._run_git(
                [
                    "worktree",
                    "add",
                    "-b",
                    branch_name,
                    str(worktree_path),
                    base_commit,
                ]
            )
        except WorktreeError as exc:
            # Rollback: remove task worktree and delete task branch
            await self._run_git(
                ["worktree", "remove", "--force", str(worktree_path)],
                check=False,
            )
            if worktree_path.exists():
                await asyncio.to_thread(_rmtree_windows_safe, worktree_path)
            await self._run_git(["branch", "-D", branch_name], check=False)
            raise WorktreeError(
                f"Failed to create worktree for task '{task_id}': {exc.message}",
                task_id=task_id,
                details=exc.details,
            ) from exc

        # Save base commit metadata so diff against base survives process restarts
        base_meta_path = self.worktree_base_dir / f".task-{task_id}.base"
        with suppress(OSError):
            base_meta_path.write_text(base_commit, encoding="utf-8")

        context = WorktreeContext(
            task_id=task_id,
            worktree_path=worktree_path,
            branch_name=branch_name,
            base_ref=base_commit,
        )
        self._active_contexts[task_id] = context
        return context

    async def apply_patch(self, task_id: str, patch_path: Path) -> None:
        """Restore a saved cumulative patch in the task's isolated worktree."""
        if task_id not in self._active_contexts:
            raise WorktreeError(
                "Patch restoration requires an active task worktree", task_id=task_id
            )
        resolved_patch = await asyncio.to_thread(patch_path.resolve)
        await self._run_git(
            ["apply", "--whitespace=nowarn", "--", str(resolved_patch)],
            cwd=self.get_worktree_path(task_id),
        )

    async def get_diff(self, task_id: str, base_ref: str | None = None) -> DiffResult:
        """Capture the unified git diff and modified files list for a task.

        Runs inside the task worktree. Uses `git add -N .` to ensure newly
        created untracked files are included in the diff. Compares against the
        original base commit the worktree was branched from, ensuring committed
        changes are preserved in the diff.

        Args:
            task_id: Unique task identifier.
            base_ref: Optional explicit base commit/ref to diff against. If omitted,
                uses the base commit the worktree was created with.

        Returns:
            DiffResult containing unified diff text and list of touched files.
        """
        self._validate_task_id(task_id)
        worktree_path = self.get_worktree_path(task_id)
        if not worktree_path.is_dir():
            raise WorktreeError(
                f"Cannot capture diff: worktree directory does not exist for task '{task_id}'",
                task_id=task_id,
            )

        # Resolve target base commit
        target_base = base_ref
        if not target_base:
            if task_id in self._active_contexts:
                target_base = self._active_contexts[task_id].base_ref
            else:
                base_meta_path = self.worktree_base_dir / f".task-{task_id}.base"
                if base_meta_path.exists():
                    with suppress(OSError):
                        target_base = base_meta_path.read_text(encoding="utf-8").strip()

        if not target_base:
            target_base = "HEAD"

        # Intent-to-add so git diff includes newly added files, excluding internal/dependency dirs
        await self._run_git(
            ["add", "-N", "--", ".", *_DIFF_EXCLUDES], cwd=worktree_path, check=False
        )

        # Capture raw unified diff against the base commit
        _, diff_text, _ = await self._run_git(
            ["diff", target_base, "--", ".", *_DIFF_EXCLUDES],
            cwd=worktree_path,
        )

        # Capture file names
        _, name_list, _ = await self._run_git(
            ["diff", "--name-only", target_base, "--", ".", *_DIFF_EXCLUDES],
            cwd=worktree_path,
        )
        files_changed = [
            f.strip()
            for f in name_list.splitlines()
            if f.strip()
            and f.strip().replace("\\", "/").split("/", 1)[0] not in _IGNORED_DIFF_PREFIXES
        ]

        return DiffResult(
            task_id=task_id,
            diff=diff_text,
            files_changed=files_changed,
        )

    async def remove_worktree(
        self,
        task_id: str,
        delete_branch: bool = True,
    ) -> None:
        """Remove a task worktree and optionally delete its branch.

        Args:
            task_id: Unique task identifier.
            delete_branch: Whether to delete the task branch (defaults to True).
        """
        self._validate_task_id(task_id)
        worktree_path = self.get_worktree_path(task_id)
        self._assert_path_clean(worktree_path, task_id=task_id)
        branch_name = self.get_branch_name(task_id)

        self._active_contexts.pop(task_id, None)
        base_meta_path = self.worktree_base_dir / f".task-{task_id}.base"
        if base_meta_path.exists():
            with suppress(OSError):
                base_meta_path.unlink()

        self._log.info("worktree.removing", task_id=task_id, path=str(worktree_path))

        # Attempt clean git worktree remove
        await self._run_git(
            ["worktree", "remove", "--force", str(worktree_path)],
            check=False,
        )

        # Filesystem fallback if git worktree remove left artifacts (e.g., Windows file locks)
        if worktree_path.exists():
            await asyncio.to_thread(_rmtree_windows_safe, worktree_path)
            await self._run_git(["worktree", "prune"], check=False)

        # Delete task branch
        if delete_branch:
            await self._run_git(["branch", "-D", branch_name], check=False)

    async def list_worktrees(self) -> list[WorktreeContext]:
        """List all currently active OSWALD task worktrees."""
        _, output, _ = await self._run_git(["worktree", "list", "--porcelain"])

        results: list[WorktreeContext] = []
        current_path: Path | None = None
        current_branch: str = ""
        current_head: str = ""

        for line in output.splitlines():
            line = line.strip()
            if not line:
                if current_path and current_branch.startswith("refs/heads/oswald/task-"):
                    branch_clean = current_branch.removeprefix("refs/heads/")
                    task_id = branch_clean.removeprefix("oswald/task-")
                    results.append(
                        WorktreeContext(
                            task_id=task_id,
                            worktree_path=current_path,
                            branch_name=branch_clean,
                            base_ref=current_head,
                        )
                    )
                current_path = None
                current_branch = ""
                current_head = ""
                continue

            if line.startswith("worktree "):
                current_path = Path(line.split(" ", 1)[1])
            elif line.startswith("HEAD "):
                current_head = line.split(" ", 1)[1]
            elif line.startswith("branch "):
                current_branch = line.split(" ", 1)[1]

        # Handle final entry if output didn't end with empty line
        if current_path and current_branch.startswith("refs/heads/oswald/task-"):
            branch_clean = current_branch.removeprefix("refs/heads/")
            task_id = branch_clean.removeprefix("oswald/task-")
            results.append(
                WorktreeContext(
                    task_id=task_id,
                    worktree_path=current_path,
                    branch_name=branch_clean,
                    base_ref=current_head,
                )
            )

        return results

    @asynccontextmanager
    async def session(
        self,
        task_id: str,
        base_ref: str = "HEAD",
    ) -> AsyncIterator[WorktreeContext]:
        """Async context manager handling creation and safe teardown of a worktree."""
        context = await self.create_worktree(task_id, base_ref=base_ref)
        try:
            yield context
        finally:
            await self.remove_worktree(task_id)


def checkout_file_from_ref(
    repo_path: Path,
    base_ref: str,
    rel_path: str,
    timeout: float = 30.0,
) -> bool:
    """Check out a specific file path from a base Git reference."""
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    try:
        res = subprocess.run(  # noqa: S603
            [git_bin, "checkout", base_ref, "--", rel_path],
            cwd=str(repo_path),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False
