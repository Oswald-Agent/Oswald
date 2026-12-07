"""Discover a workspace and list the paths available for completion."""

import asyncio
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from oswald.core.vcs.exceptions import WorktreeError
from oswald.core.vcs.worktree import run_git

_EXCLUDED = frozenset(
    {
        ".git",
        ".oswald",
        ".venv",
        "venv",
        ".tox",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        "build",
        "dist",
        "target",
        ".next",
        "coverage",
        ".aws",
        ".ssh",
        ".gnupg",
        ".kube",
        ".docker",
        ".terraform",
        ".direnv",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "credentials",
        "secrets",
        "id_rsa",
        "id_ed25519",
    }
)


@dataclass(frozen=True, slots=True)
class Snapshot:
    root: Path
    commit: str | None
    reference: str


async def resolve_snapshot(repo: Path, reference: str | None = None) -> Snapshot:
    repo = await asyncio.to_thread(repo.resolve)
    if not await asyncio.to_thread(repo.is_dir):
        raise WorktreeError(f"Workspace folder is unavailable: {repo}")
    code, root, error = await run_git(
        repo, ["rev-parse", "--show-toplevel"], check=False, env={**os.environ, "LC_ALL": "C"}
    )
    if code:
        if error.startswith("fatal: not a git repository (or any parent") and not (
            await asyncio.to_thread(_has_git_metadata, repo)
        ):
            if reference is not None:
                raise WorktreeError(f"--base-ref {reference!r} requires a Git repository.")
            return Snapshot(repo, None, "Folder")
        raise WorktreeError(f"Cannot inspect Git workspace: {error.strip()}")
    path = Path(root.removesuffix("\n"))
    ref = reference if reference is not None else "HEAD"
    code, commit, error = await run_git(
        path, ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], check=False
    )
    if code:
        if reference is None and await _unborn_branch(path):
            return Snapshot(path, None, "Folder")
        raise WorktreeError(f"Cannot resolve Git base {ref!r} to a commit: {error.strip()}")
    sha = commit.strip()
    if ref == "HEAD":
        _, branch, _ = await run_git(
            path, ["symbolic-ref", "--quiet", "--short", "HEAD"], check=False
        )
        ref = branch.strip() or f"detached {sha[:12]}"
    return Snapshot(path, sha, ref)


def _has_git_metadata(repo: Path) -> bool:
    for parent in (repo, *repo.parents):
        marker = parent / ".git"
        if marker.is_symlink() or marker.is_file():
            return True
        if marker.is_dir() and (
            parent == repo
            or any((marker / name).exists() for name in ("HEAD", "config", "objects"))
        ):
            return True
    return False


async def _unborn_branch(path: Path) -> bool:
    code, branch, error = await run_git(path, ["symbolic-ref", "--quiet", "HEAD"], check=False)
    branch = branch.strip()
    if code or error or not branch.startswith("refs/heads/"):
        return False
    code, refs, error = await run_git(path, ["for-each-ref", "--format=%(refname)", branch])
    return not code and not refs and not error


async def snapshot_paths(snapshot: Snapshot, output: Path) -> tuple[tuple[str, bool], ...]:
    if snapshot.commit is None:
        raise ValueError("A committed Git snapshot is required.")
    _, entries, _ = await run_git(snapshot.root, ["ls-tree", "-r", "-z", snapshot.commit])
    files = (
        entry.partition("\t")[2]
        for entry in entries.split("\0")
        if entry.startswith(("100644 blob ", "100755 blob "))
    )
    return await asyncio.to_thread(completion_paths, files, relative_output(snapshot.root, output))


def relative_output(root: Path, output: Path) -> str:
    return output.relative_to(root).as_posix() if output.is_relative_to(root) else ""


def folder_ignore_patterns(output: str) -> list[str]:
    patterns = sorted(_EXCLUDED)
    if output and output != ".":
        literal = "".join(f"\\{char}" if char in "\\*?[" else char for char in output)
        patterns.append(f"/{literal}/")
    return patterns


def eligible_path(path: str, output: str) -> bool:
    if not path or "\\" in path or any(not char.isprintable() for char in path):
        return False
    if output and (path == output or path.startswith(output + "/")):
        return False
    return not any(
        not part
        or part in {".", ".."}
        or part.casefold() in _EXCLUDED
        or (part.casefold().startswith(".env") and part.casefold() != ".env.example")
        or part.casefold().startswith(("credentials.", "secrets.", ".secrets"))
        or part.casefold().endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
        for part in path.split("/")
    )


def completion_paths(files: Iterable[str], output: str) -> tuple[tuple[str, bool], ...]:
    paths: dict[str, bool] = {}
    for path in files:
        if not eligible_path(path, output):
            continue
        parts = path.split("/")
        paths[path] = False
        for index in range(1, len(parts)):
            paths["/".join(parts[:index])] = True
    return tuple(sorted(paths.items()))
