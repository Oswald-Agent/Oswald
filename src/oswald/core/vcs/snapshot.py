"""Read-only repository context from a committed tree."""

import asyncio
from dataclasses import dataclass
from pathlib import Path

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
    commit: str
    reference: str


async def resolve_snapshot(repo: Path, reference: str) -> Snapshot:
    _, root, _ = await run_git(repo, ["rev-parse", "--show-toplevel"])
    path = Path(root.removesuffix("\n"))
    _, commit, _ = await run_git(
        path, ["rev-parse", "--verify", "--end-of-options", f"{reference}^{{commit}}"]
    )
    sha = commit.strip()
    if reference == "HEAD":
        _, branch, _ = await run_git(
            path, ["symbolic-ref", "--quiet", "--short", "HEAD"], check=False
        )
        reference = branch.strip() or f"detached {sha[:12]}"
    return Snapshot(path, sha, reference)


async def snapshot_paths(snapshot: Snapshot, output: Path) -> tuple[tuple[str, bool], ...]:
    _, entries, _ = await run_git(snapshot.root, ["ls-tree", "-r", "-z", snapshot.commit])
    relative_output = (
        output.relative_to(snapshot.root).as_posix() if output.is_relative_to(snapshot.root) else ""
    )
    return await asyncio.to_thread(_paths, entries, relative_output)


def _paths(entries: str, output: str) -> tuple[tuple[str, bool], ...]:
    paths: dict[str, bool] = {}
    for entry in entries.split("\0"):
        metadata, _, path = entry.partition("\t")
        # Only regular blobs: submodules and symlinks are separate Git object modes.
        if not metadata.startswith(("100644 blob ", "100755 blob ")):
            continue
        if not path or "\\" in path or any(not char.isprintable() for char in path):
            continue
        if output and (path == output or path.startswith(output + "/")):
            continue
        parts = path.split("/")
        if any(
            not part
            or part in {".", ".."}
            or part.casefold() in _EXCLUDED
            or (part.casefold().startswith(".env") and part.casefold() != ".env.example")
            or part.casefold().startswith(("credentials.", "secrets.", ".secrets"))
            or part.casefold().endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
            for part in parts
        ):
            continue
        paths[path] = False
        for index in range(1, len(parts)):
            paths["/".join(parts[:index])] = True
    return tuple(sorted(paths.items()))
