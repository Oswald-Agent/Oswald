"""Capture a folder in a private Git baseline without touching its source files."""

import asyncio
import os
import shutil
import stat
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from oswald.core.vcs.exceptions import WorktreeError
from oswald.core.vcs.snapshot import (
    completion_paths,
    eligible_path,
    folder_ignore_patterns,
    relative_output,
)
from oswald.core.vcs.worktree import run_git


def private_git_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_ATTR_NOSYSTEM="1")
    return env


async def _init(repo: Path) -> None:
    await asyncio.to_thread(repo.mkdir, mode=0o700)
    await run_git(repo, ["init", "--quiet", "--template="], env=private_git_env())


async def _files(source: Path, output: Path, private_repo: Path) -> list[str]:
    excluded_output = relative_output(source, output)
    _, entries, _ = await run_git(
        source,
        [
            f"--git-dir={private_repo / '.git'}",
            f"--work-tree={source}",
            "ls-files",
            "--others",
            "--exclude-standard",
            *(f"--exclude={pattern}" for pattern in folder_ignore_patterns(excluded_output)),
            "-z",
        ],
        env=private_git_env(),
    )
    return await asyncio.to_thread(_regular_files, source, excluded_output, entries)


def _regular_files(source: Path, output: str, entries: str) -> list[str]:
    files = []
    for path in entries.split("\0"):
        if "\ufffd" in path or not eligible_path(path, output):
            continue
        try:
            if stat.S_ISREG((source / path).lstat().st_mode):
                files.append(path)
        except FileNotFoundError:
            continue
    return files


async def folder_paths(source: Path, output: Path) -> tuple[tuple[str, bool], ...]:
    with TemporaryDirectory(prefix="oswald-paths-") as directory:
        repo = Path(directory) / "git"
        await _init(repo)
        files = await _files(source, output, repo)
    return completion_paths(files, "")


def _open_source(source: Path, relative: Path, stack: ExitStack) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    directory = getattr(os, "O_DIRECTORY", None)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and directory is not None:
        directory_flags = os.O_RDONLY | os.O_NOFOLLOW | directory
        parent_fd = os.open(source, directory_flags)
        stack.callback(os.close, parent_fd)
        for part in relative.parts[:-1]:
            parent_fd = os.open(part, directory_flags, dir_fd=parent_fd)
            stack.callback(os.close, parent_fd)
        return os.open(relative.name, flags, dir_fd=parent_fd)

    path = source
    for part in relative.parts:
        path /= part
        if path.is_symlink() or path.is_junction():
            raise WorktreeError(f"Folder changed while capturing {relative}. Retry the task.")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise WorktreeError(f"Folder changed while capturing {relative}. Retry the task.")
    return os.open(path, flags | getattr(os, "O_BINARY", 0))


def _copy_files(source: Path, destination: Path, files: list[str], cancelled: Event) -> None:
    for filename in files:
        if cancelled.is_set():
            return
        target = destination / filename
        with ExitStack() as stack:
            fd = _open_source(source, Path(filename), stack)
            stack.callback(os.close, fd)
            mode = os.fstat(fd).st_mode
            if not stat.S_ISREG(mode):
                raise WorktreeError(f"Folder changed while capturing {filename}. Retry the task.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with os.fdopen(fd, "rb", closefd=False) as original, target.open("xb") as copy:
                shutil.copyfileobj(original, copy)
            if mode & stat.S_IXUSR:
                target.chmod(0o700)


async def create_folder_baseline(source: Path, output: Path, report: Path) -> tuple[Path, str]:
    if output == source:
        raise WorktreeError(
            "Choose an --output directory separate from the workspace folder itself."
        )
    with TemporaryDirectory(prefix=".baseline-", dir=report) as directory:
        scratch = Path(directory)
        repo, copy = scratch / "git", scratch / "files"
        await _init(repo)
        await asyncio.to_thread(copy.mkdir)
        files = await _files(source, output, repo)
        cancelled = Event()
        copying = asyncio.create_task(
            asyncio.to_thread(_copy_files, source, copy, files, cancelled)
        )
        try:
            await asyncio.shield(copying)
        except asyncio.CancelledError:
            cancelled.set()
            completion = asyncio.gather(copying, return_exceptions=True)
            while not completion.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(completion)
            raise
        env = private_git_env()
        work_tree = f"--work-tree={copy}"
        # A folder baseline records the current bytes, including existing line endings.
        info = repo / ".git" / "info"
        await asyncio.to_thread(info.mkdir, exist_ok=True)
        await asyncio.to_thread(
            (info / "attributes").write_text,
            "* -text -filter -ident !eol !working-tree-encoding\n",
            encoding="utf-8",
        )
        await run_git(repo, [work_tree, "add", "--all", "--force"], env=env)
        await run_git(
            repo,
            [
                work_tree,
                "-c",
                "user.name=Oswald",
                "-c",
                "user.email=oswald@localhost",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                "Workspace baseline",
            ],
            env=env,
        )
        _, revision, _ = await run_git(repo, ["rev-parse", "HEAD"], env=env)
        baseline = report / "baseline"
        repo.rename(baseline)
        return baseline, revision.strip()


def folder_baseline(report: Path) -> Path:
    baseline = report / "baseline"
    metadata = baseline / ".git"
    if baseline.is_symlink() or metadata.is_symlink() or not metadata.is_dir():
        raise WorktreeError(
            "The saved folder baseline is missing. Restore the run's baseline folder."
        )
    return baseline


async def verify_folder_baseline(report: Path, commit: str) -> None:
    baseline = folder_baseline(report)
    code, revision, _ = await run_git(
        baseline,
        ["rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}"],
        check=False,
        env=private_git_env(),
    )
    if code or revision.strip() != commit:
        raise WorktreeError("The saved folder baseline does not match. Restore it before resuming.")
