"""Parse saved Git file sections and apply selected sections to a working tree."""

import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from oswald.core.vcs.exceptions import WorktreeError
from oswald.core.vcs.folder import private_git_env
from oswald.core.vcs.worktree import run_git

type ChangeKind = Literal[
    "Modified", "Added", "Deleted", "Renamed", "Copied", "Mode changed", "Replaced"
]

_SECTION = re.compile(rb"^diff --git ", re.MULTILINE)
_QUOTED = re.compile(rb'"(?:[^"\\]|\\.)*"')
_ESCAPE = re.compile(rb'\\([0-3][0-7]{2}|[abfnrtv"\\])')
_ESCAPES = dict(zip(b'abfnrtv"\\', b'\a\b\f\n\r\t\v"\\', strict=True))
_HUNK = re.compile(rb"@@ -[0-9]+(?:,([0-9]+))? \+[0-9]+(?:,([0-9]+))? @@(?: .*)?")
_NO_NEWLINE = b"\\ No newline at end of file"
_MODE = rb"(?:100644|100755|120000)"
_METADATA = re.compile(
    rb"(index|old mode|new mode|new file mode|deleted file mode|"
    rb"similarity index|dissimilarity index|rename from|rename to|copy from|copy to) (.+)"
)


class PatchError(ValueError):
    """A patch or its target requires user intervention."""


@dataclass(frozen=True, slots=True)
class FilePatch:
    source: str | None
    destination: str | None
    kind: ChangeKind
    data: bytes


def _path(token: bytes) -> bytes:
    if token.startswith(b'"'):
        if not _QUOTED.fullmatch(token):
            raise PatchError("Malformed Git-quoted path.")
        token = token[1:-1]
        if b"\\" in _ESCAPE.sub(b"", token):
            raise PatchError("Invalid escape in Git-quoted path.")
        token = _ESCAPE.sub(
            lambda match: (
                bytes([int(match[1], 8)]) if len(match[1]) == 3 else bytes([_ESCAPES[match[1][0]]])
            ),
            token,
        )
    return token


def _relative(path: bytes) -> str:
    name = os.fsdecode(path)
    if (
        "\0" in name
        or any(part.casefold() in {"", ".", "..", ".git"} for part in name.split("/"))
        or (os.name == "nt" and ("\\" in name or ":" in name))
    ):
        raise PatchError("Unsafe repository-relative path.")
    return name


def _header_matches(header: bytes, source: bytes, destination: bytes) -> bool:
    # Unquoted spaces are legal. The resolved left path gives the exact separator.
    left = b"a/" + source
    if header.startswith(b'"'):
        quoted = _QUOTED.match(header)
        if quoted is None or _path(quoted[0]) != left:
            return False
        end = quoted.end()
    else:
        if not header.startswith(left):
            return False
        end = len(left)
    return header[end : end + 1] == b" " and _path(header[end + 1 :]) == b"b/" + destination


def _same_path(header: bytes) -> bytes:
    if header.startswith(b'"'):
        quoted = _QUOTED.match(header)
        left = _path(quoted[0]) if quoted else b""
    else:
        # With identical paths, the delimiter is exactly halfway through.
        left = header[: len(header) // 2]
    if not left.startswith(b"a/"):
        raise PatchError("Expected standard Git a/ and b/ path prefixes.")
    return left[2:]


def _hunks(lines: list[bytes], start: int) -> None:
    cursor = start
    while cursor < len(lines):
        match = _HUNK.fullmatch(lines[cursor])
        if match is None:
            raise PatchError("Expected a unified diff hunk header.")
        old, new = (int(count or b"1") for count in match.groups())
        cursor += 1
        if not (old or new):
            raise PatchError("Empty unified diff hunk.")
        while cursor < len(lines) and (old or new):
            prefix = lines[cursor][:1]
            if prefix not in (b" ", b"+", b"-"):
                break
            old -= prefix != b"+"
            new -= prefix != b"-"
            cursor += 1
            if cursor < len(lines) and lines[cursor] == _NO_NEWLINE:
                cursor += 1
            if old < 0 or new < 0:
                break
        if old or new:
            raise PatchError("Unified diff hunk line counts do not match its header.")


def _file_patch(data: bytes) -> FilePatch:
    if not data.endswith(b"\n") or b"\0" in data:
        raise PatchError("Expected a newline-terminated Git text patch.")
    lines = data[:-1].split(b"\n")
    header = lines[0].removeprefix(b"diff --git ")
    metadata: dict[bytes, bytes] = {}
    cursor = 1
    while cursor < len(lines) and not lines[cursor].startswith(b"--- "):
        line = lines[cursor]
        if line.startswith((b"Binary files ", b"GIT binary patch")):
            raise PatchError("Binary changes are unsupported.")
        match = _METADATA.fullmatch(line)
        if match is None or match[1] in metadata:
            raise PatchError("Unrecognized or repeated Git file header.")
        key, value = match.groups()
        if key.endswith(b"mode") and not re.fullmatch(_MODE, value):
            raise PatchError("Unsupported file mode. Submodule changes cannot be reviewed.")
        if key == b"index" and not re.fullmatch(
            rb"[0-9a-f]+\.\.[0-9a-f]+(?: " + _MODE + rb")?", value
        ):
            raise PatchError("Malformed Git index header or unsupported file mode.")
        if key.endswith(b"similarity index") and not re.fullmatch(rb"(?:100|[0-9]{1,2})%", value):
            raise PatchError("Malformed Git similarity index.")
        metadata[key] = value
        cursor += 1

    kinds: list[ChangeKind] = []
    if b"new file mode" in metadata:
        kinds.append("Added")
    if b"deleted file mode" in metadata:
        kinds.append("Deleted")
    two_path_kinds: tuple[tuple[bytes, ChangeKind], ...] = (
        (b"rename", "Renamed"),
        (b"copy", "Copied"),
    )
    for prefix, two_path_kind in two_path_kinds:
        if any(key.startswith(prefix) for key in metadata):
            if prefix + b" from" not in metadata or prefix + b" to" not in metadata:
                raise PatchError("Incomplete rename or copy headers.")
            kinds.append(two_path_kind)
    if (
        len(kinds) > 1
        or (b"old mode" in metadata) != (b"new mode" in metadata)
        or (b"old mode" in metadata and kinds and kinds[0] in {"Added", "Deleted"})
    ):
        raise PatchError("Conflicting or incomplete Git change headers.")
    mode_changed = b"old mode" in metadata
    kind: ChangeKind = kinds[0] if kinds else "Mode changed" if mode_changed else "Modified"
    if kind in {"Renamed", "Copied"}:
        prefix = b"rename" if kind == "Renamed" else b"copy"
        source = _path(metadata[prefix + b" from"])
        destination = _path(metadata[prefix + b" to"])
        if source == destination:
            raise PatchError("A rename or copy requires two different paths.")
    else:
        source = destination = _same_path(header)

    if metadata.get(b"old mode") == metadata.get(b"new mode") and mode_changed:
        raise PatchError("The old and new file modes are identical.")
    if not _header_matches(header, source, destination):
        raise PatchError("Git file paths disagree or use unsupported path prefixes.")
    if cursor < len(lines):
        expected_old = b"/dev/null" if kind == "Added" else b"a/" + source
        expected_new = b"/dev/null" if kind == "Deleted" else b"b/" + destination
        if (
            cursor + 2 >= len(lines)
            or not lines[cursor + 1].startswith(b"+++ ")
            or _path(lines[cursor][4:].removesuffix(b"\t")) != expected_old
            or _path(lines[cursor + 1][4:].removesuffix(b"\t")) != expected_new
        ):
            raise PatchError("Unified diff paths disagree or the file section has no hunks.")
        _hunks(lines, cursor + 2)
        if kind == "Mode changed":
            kind = "Modified"
    elif kind == "Modified":
        raise PatchError("Git file section has no changes.")
    return FilePatch(
        None if kind == "Added" else _relative(source),
        None if kind == "Deleted" else _relative(destination),
        kind,
        data,
    )


def parse_patch(data: bytes) -> tuple[FilePatch, ...]:
    if not data:
        return ()
    offsets = [match.start() for match in _SECTION.finditer(data)]
    if not offsets or offsets[0] != 0:
        raise PatchError("Expected a Git unified diff beginning with 'diff --git'.")
    files: list[FilePatch] = []
    for number, (start, end) in enumerate(
        zip(offsets, [*offsets[1:], len(data)], strict=True), start=1
    ):
        try:
            file = _file_patch(data[start:end])
        except ValueError as exc:
            raise PatchError(f"File section {number}: {exc}") from exc
        # Git emits a delete followed by an add when a path changes file type.
        if (
            files
            and files[-1].kind == "Deleted"
            and file.kind == "Added"
            and files[-1].source == file.destination
        ):
            previous = files.pop()
            file = FilePatch(
                previous.source, file.destination, "Replaced", previous.data + file.data
            )
        files.append(file)
    return tuple(files)


def _git_environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


async def validate_patch(root: Path, files: tuple[FilePatch, ...], data: bytes) -> None:
    """Check that Git recognizes exactly the sections and paths shown in review."""
    # Use the filesystem root. Running from a repository subdirectory can skip sections.
    try:
        _, summary, _ = await run_git(
            Path(root.anchor),
            ["apply", "--numstat", "-z", "--", "-"],
            input_bytes=data,
            env=_git_environment(),
        )
    except WorktreeError as exc:
        raise PatchError("Git could not read final.patch. " + (exc.details or str(exc))) from exc
    expected = []
    for file in files:
        path = os.fsencode(file.destination or file.source or "").decode(errors="replace")
        expected.extend([path] * (2 if file.kind == "Replaced" else 1))
    entries = summary.removesuffix("\0").split("\0")
    if [entry.split("\t", 2)[-1] for entry in entries] != expected:
        raise PatchError("Git interpreted the patch paths differently. Inspect final.patch.")


def select_patch(
    files: tuple[FilePatch, ...],
    decisions: tuple[bool, ...],
    *,
    protected: str | None,
    ignore_case: bool,
) -> bytes:
    if len(files) != len(decisions):
        raise PatchError("Decide every file before completing review.")

    def path_key(path: str) -> str:
        return path.casefold() if ignore_case else path

    # Check both ends of renames/copies and file/directory transitions across sections,
    # including rejected sections. Independent sections can be selected in any combination.
    owners: dict[str, set[int]] = {}
    for index, file in enumerate(files):
        for path in (file.source, file.destination):
            if path is not None:
                owners.setdefault(path_key(path), set()).add(index)
    protected_key = path_key(protected) if protected is not None else None

    ancestor_owners: dict[str, set[int]] = {}
    for path, indexes in owners.items():
        parent = path.rpartition("/")[0]
        while parent:
            ancestor_owners.setdefault(parent, set()).update(indexes)
            parent = parent.rpartition("/")[0]

    for path, indexes in owners.items():
        accepted = {index for index in indexes if decisions[index]}
        if not accepted:
            continue
        if protected_key is not None and (
            path == protected_key
            or path.startswith(protected_key + "/")
            or protected_key.startswith(path + "/")
        ):
            raise PatchError("The selected changes overlap the saved run artifacts.")
        parent = path.rpartition("/")[0]
        while parent and parent not in owners:
            parent = parent.rpartition("/")[0]
        related = indexes | ancestor_owners.get(path, set()) | owners.get(parent, set())
        if len(related) > 1:
            raise PatchError(
                f"File sections overlap at {path!r} and cannot be applied independently."
            )

    return b"".join(file.data for file, accepted in zip(files, decisions, strict=True) if accepted)


async def apply_selected(
    repository: Path,
    base_commit: str,
    files: tuple[FilePatch, ...],
    decisions: tuple[bool, ...],
    *,
    protected: str | None,
    baseline: Path | None = None,
) -> None:
    # Git environment overrides can redirect a command to a different repository or index.
    env = _git_environment() if baseline is None else private_git_env()
    git_args = (
        [] if baseline is None else [f"--git-dir={baseline / '.git'}", f"--work-tree={repository}"]
    )
    try:
        if (await asyncio.to_thread(repository.resolve, strict=True)) != repository:
            raise PatchError("The saved repository path has moved or become a symbolic link.")
        _, root, _ = await run_git(repository, [*git_args, "rev-parse", "--show-toplevel"], env=env)
        if Path(root.removesuffix("\n")) != repository:
            raise PatchError("The saved path is no longer the Git working-tree root.")
        _, object_type, _ = await run_git(
            repository, [*git_args, "cat-file", "-t", base_commit], env=env
        )
        if object_type.strip() != "commit":
            raise PatchError("The saved base commit is unavailable in the target repository.")
        code, ignore_case, _ = await run_git(
            repository,
            [*git_args, "config", "--type=bool", "--get", "core.ignoreCase"],
            env=env,
            check=False,
        )
        if code not in {0, 1}:
            raise PatchError("Cannot read core.ignoreCase from the target Git configuration.")
    except (OSError, WorktreeError) as exc:
        raise PatchError(
            f"Cannot verify the original Git repository at {repository}. Restore it and retry."
        ) from exc

    selected = await asyncio.to_thread(
        select_patch,
        files,
        decisions,
        protected=protected,
        ignore_case=os.name == "nt" or ignore_case.strip() == "true",
    )
    args = [*git_args, "-c", "apply.ignoreWhitespace=no", "apply", "--whitespace=nowarn"]
    try:
        await run_git(repository, [*args, "--check", "--", "-"], input_bytes=selected, env=env)
    except WorktreeError as exc:
        raise PatchError(
            "Git preflight failed. Review the conflicting files and retry.\n"
            + (exc.details or str(exc))
        ) from exc

    try:
        await run_git(
            repository, [*args, "--", "-"], input_bytes=selected, env=env, timeout_seconds=None
        )
    except WorktreeError as exc:
        raise PatchError(
            "Git could not finish applying the patch. Inspect the working tree before retrying.\n"
            + (exc.details or str(exc))
        ) from exc
