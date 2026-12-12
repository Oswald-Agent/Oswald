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
from contextlib import asynccontextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

import structlog
from filelock import FileLock
from filelock import Timeout as LockTimeout

from oswald.core.vcs.exceptions import GitUnavailableError, UnsupportedChangeError, WorktreeError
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


async def run_git(
    cwd: Path,
    args: list[str],
    *,
    timeout_seconds: float | None = 30,
    check: bool = True,
    input_bytes: bytes | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    cmd = ["git", *args]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        if await asyncio.to_thread(cwd.is_dir):
            raise GitUnavailableError(
                "Git is required to run tasks. Install git and retry."
            ) from exc
        raise WorktreeError(f"Workspace folder is unavailable: {cwd}") from exc
    except OSError as exc:
        raise WorktreeError(f"Failed to execute git process: {exc}") from exc

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input_bytes),
            timeout=timeout_seconds,
        )
    except (TimeoutError, asyncio.CancelledError) as exc:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise WorktreeError(
            f"Git command timed out after {timeout_seconds}s: {' '.join(cmd)}"
        ) from exc

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    exit_code = proc.returncode if proc.returncode is not None else 1

    if check and exit_code != 0:
        raise WorktreeError(
            f"Git command failed ({exit_code}): {' '.join(cmd)}\nStderr: {stderr.strip()}",
            details=stderr.strip(),
        )

    return exit_code, stdout, stderr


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
        *,
        git_env: dict[str, str] | None = None,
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
        self._git_env = git_env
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

    async def _run_git_bytes(
        self,
        args: list[str],
        cwd: Path | None = None,
        check: bool = True,
        env: dict[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> tuple[int, bytes, str]:
        """Execute Git asynchronously, returning raw stdout and capturing errors."""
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
                stdin=asyncio.subprocess.PIPE if input_bytes is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._git_env if env is None else env,
                **spawn_kwargs,
            )
            self._track_proc(working_dir, proc)
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=input_bytes),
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
        except FileNotFoundError as exc:
            if await asyncio.to_thread(working_dir.is_dir):
                raise GitUnavailableError(
                    "Git is required to run tasks. Install git and retry."
                ) from exc
            raise WorktreeError(f"Workspace folder is unavailable: {working_dir}") from exc
        except OSError as exc:
            raise WorktreeError(f"Failed to execute git process: {exc}") from exc
        finally:
            if proc is not None:
                self._untrack_proc(working_dir, proc)

        stderr = stderr_bytes.decode("utf-8", errors="replace")
        exit_code = proc.returncode if proc.returncode is not None else 1

        if check and exit_code != 0:
            raise WorktreeError(
                f"Git command failed ({exit_code}): {' '.join(cmd)}\nStderr: {stderr.strip()}",
                details=stderr.strip(),
            )

        return exit_code, stdout_bytes, stderr

    @asynccontextmanager
    async def _worktree_lock(self) -> AsyncIterator[None]:
        """Keep peers from reading a partially registered Git worktree."""
        _, common, _ = await self._run_git(["rev-parse", "--git-common-dir"])
        lock = FileLock(self.repo_path / common.strip() / "oswald-worktrees.lock")
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                lock.acquire(timeout=0)
                break
            except LockTimeout as exc:
                if time.monotonic() >= deadline:
                    raise WorktreeError("Timed out waiting for Git worktree metadata") from exc
                await asyncio.sleep(0.05)
        try:
            yield
        finally:
            lock.release()

    async def _run_git(
        self,
        args: list[str],
        cwd: Path | None = None,
        check: bool = True,
    ) -> tuple[int, str, str]:
        """Execute a git command asynchronously with timeout and error capturing."""
        shared_metadata = args[:1] == ["worktree"] or args[:2] == ["branch", "-D"]
        async with self._worktree_lock() if shared_metadata else nullcontext():
            exit_code, stdout_bytes, stderr = await self._run_git_bytes(args, cwd=cwd, check=check)
        return exit_code, stdout_bytes.decode("utf-8", errors="replace"), stderr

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

    def _resolve_base_ref(self, task_id: str, base_ref: str | None = None) -> str:
        """Resolve the base commit/ref for diffing or verifying a task's patch."""
        target_base = base_ref
        if not target_base:
            if task_id in self._active_contexts:
                target_base = self._active_contexts[task_id].base_ref
            else:
                base_meta_path = self.worktree_base_dir / f".task-{task_id}.base"
                if base_meta_path.exists():
                    with suppress(OSError):
                        target_base = base_meta_path.read_text(encoding="utf-8").strip()
        return target_base or "HEAD"

    async def _check_unmerged_entries(self, task_id: str, worktree_path: Path) -> None:
        """Fail before mutating the index if the worktree has unresolved merge conflicts."""
        _, unmerged_bytes, _ = await self._run_git_bytes(
            ["ls-files", "-u", "-z", "--", ".", *_DIFF_EXCLUDES],
            cwd=worktree_path,
        )
        if unmerged_bytes:
            first_entry = unmerged_bytes.split(b"\x00", 1)[0]
            _, _, path_bytes = first_entry.partition(b"\t")
            conflict_path = (path_bytes or first_entry).decode("utf-8", errors="replace")
            raise UnsupportedChangeError(
                f"Unmerged conflict at '{conflict_path}' for task '{task_id}'",
                task_id=task_id,
            )

    async def _validate_diff_inventory(
        self,
        task_id: str,
        worktree_path: Path,
        target_base: str,
    ) -> list[str]:
        """Validate changes and collect destination paths from the same NUL-delimited diff."""
        _, raw_bytes, _ = await self._run_git_bytes(
            ["diff", "--raw", "-z", target_base, "--", ".", *_DIFF_EXCLUDES],
            cwd=worktree_path,
        )
        tokens = raw_bytes.split(b"\x00")
        files: list[str] = []
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            idx += 1
            if not token:
                continue
            if not token.startswith(b":"):
                continue
            parts = token[1:].decode("utf-8", errors="replace").split()
            if len(parts) < 5:
                continue
            old_mode, new_mode, _, _, status = parts[:5]
            path = ""
            if idx < len(tokens):
                path = tokens[idx].decode("utf-8", errors="replace")
                idx += 1
            if status.startswith(("R", "C")) and idx < len(tokens):
                path = tokens[idx].decode("utf-8", errors="replace")
                idx += 1
            if old_mode == "160000" or new_mode == "160000":
                raise UnsupportedChangeError(
                    f"Unsupported submodule/gitlink change at '{path}' for task '{task_id}'",
                    task_id=task_id,
                )
            if status.startswith("U"):
                raise UnsupportedChangeError(
                    f"Unmerged conflict at '{path}' for task '{task_id}'",
                    task_id=task_id,
                )
            if path and path.replace("\\", "/").split("/", 1)[0] not in _IGNORED_DIFF_PREFIXES:
                files.append(path)
        return files

    async def get_diff(
        self,
        task_id: str,
        base_ref: str | None = None,
        *,
        include_binary: bool = False,
    ) -> DiffResult:
        """Capture the git diff and modified files list for a task.

        Runs inside the task worktree. Uses `git add -N .` to ensure newly
        created untracked files are included in the diff. Compares against the
        original base commit the worktree was branched from, ensuring committed
        changes are preserved in the diff.

        Args:
            task_id: Unique task identifier.
            base_ref: Optional explicit base commit/ref to diff against. If omitted,
                uses the base commit the worktree was created with.
            include_binary: When True, also capture raw `--binary` patch bytes in
                `DiffResult.patch_bytes` for export, while keeping `DiffResult.diff`
                free of large encoded binary payloads.

        Returns:
            DiffResult containing prompt-safe diff text, optional raw patch bytes,
            and touched files.
        """
        self._validate_task_id(task_id)
        worktree_path = self.get_worktree_path(task_id)
        if not worktree_path.is_dir():
            raise WorktreeError(
                f"Cannot capture diff: worktree directory does not exist for task '{task_id}'",
                task_id=task_id,
            )

        target_base = self._resolve_base_ref(task_id, base_ref)

        # Check for unmerged index entries before git add -N can clear conflict stages
        await self._check_unmerged_entries(task_id, worktree_path)

        # Intent-to-add so git diff includes newly added files, excluding internal/dependency dirs
        await self._run_git(
            ["add", "-N", "--", ".", *_DIFF_EXCLUDES],
            cwd=worktree_path,
            check=True,
        )

        files_changed = await self._validate_diff_inventory(task_id, worktree_path, target_base)
        if not files_changed:
            return DiffResult(task_id=task_id, diff="", patch_bytes=b"", files_changed=[])

        # Capture prompt-safe text diff (omits encoded binary payloads)
        _, text_diff_bytes, _ = await self._run_git_bytes(
            [
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                target_base,
                "--",
                ".",
                *_DIFF_EXCLUDES,
            ],
            cwd=worktree_path,
        )

        patch_bytes = b""
        if include_binary:
            _, patch_bytes, _ = await self._run_git_bytes(
                [
                    "diff",
                    "--binary",
                    "--no-ext-diff",
                    "--no-textconv",
                    target_base,
                    "--",
                    ".",
                    *_DIFF_EXCLUDES,
                ],
                cwd=worktree_path,
            )

        if not (patch_bytes if include_binary else text_diff_bytes):
            raise UnsupportedChangeError(
                f"Changed files were detected without exportable patch content for task '{task_id}'",
                task_id=task_id,
            )

        return DiffResult(
            task_id=task_id,
            diff=text_diff_bytes.decode("utf-8", errors="replace"),
            patch_bytes=patch_bytes,
            files_changed=files_changed,
        )

    async def verify_patch(
        self,
        base_ref: str,
        patch_bytes: bytes,
        *,
        task_id: str = "",
    ) -> None:
        """Verify that raw patch bytes apply cleanly onto the pinned base commit."""
        if not patch_bytes:
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_index = Path(tmp_dir) / "verify.index"
            git_env = os.environ if self._git_env is None else self._git_env
            env = {**git_env, "GIT_INDEX_FILE": str(tmp_index)}
            await self._run_git_bytes(
                ["read-tree", base_ref],
                cwd=self.repo_path,
                env=env,
            )
            try:
                await self._run_git_bytes(
                    ["apply", "--check", "--cached", "--whitespace=nowarn"],
                    cwd=self.repo_path,
                    env=env,
                    input_bytes=patch_bytes,
                )
            except WorktreeError as exc:
                raise UnsupportedChangeError(
                    f"Exported patch cannot be replayed cleanly on base '{base_ref}': "
                    f"{exc.details or exc.message}",
                    task_id=task_id,
                    details=exc.details,
                ) from exc

    async def export_patch(
        self,
        task_id: str,
        output_path: Path,
        base_ref: str | None = None,
    ) -> DiffResult:
        """Capture, verify against base, and write a binary-safe patch file."""
        diff_result = await self.get_diff(task_id, base_ref=base_ref, include_binary=True)
        target_base = self._resolve_base_ref(task_id, base_ref)
        await self.verify_patch(target_base, diff_result.patch_bytes, task_id=task_id)
        await asyncio.to_thread(output_path.write_bytes, diff_result.patch_bytes)
        return diff_result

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
