"""Surgical file edit tool for Coder agent with strict whitelist, test-path, and protected-path guards."""

import fnmatch
import json
import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from oswald.core.tools.coder.read import (
    normalize_workspace_rel_path,
    validate_workspace_path,
)
from oswald.core.tools.test_paths import is_test_related_path

is_test_path = is_test_related_path

PROTECTED_PATTERNS = [
    "pyproject.toml",
    "requirements*.txt",
    "package.json",
    "*.lock",
    "uv.lock",
    "package-lock.json",
    "poetry.lock",
    "Dockerfile*",
    ".github/*",
    ".github/**/*",
    ".env*",
    ".gitignore",
]


@dataclass(frozen=True)
class EditResult:
    """Result of an edit_file execution."""

    success: bool
    file_path: str
    message: str
    is_protected: bool = False
    is_new_file: bool = False
    is_deleted: bool = False


def is_protected_path(rel_path: str) -> bool:
    """Return True if path matches any sensitive dependency, lockfile, or CI configuration."""
    clean_path = rel_path.strip().replace("\\", "/")
    while clean_path.startswith("./"):
        clean_path = clean_path.removeprefix("./")
    p = Path(clean_path)
    parts_folded = [part.casefold() for part in p.parts]

    if ".github" in parts_folded or any(part.startswith(".env") for part in parts_folded):
        return True

    clean_folded = clean_path.casefold()
    filename_folded = p.name.casefold()
    for pattern in PROTECTED_PATTERNS:
        pattern_folded = pattern.casefold()
        if fnmatch.fnmatchcase(clean_folded, pattern_folded) or fnmatch.fnmatchcase(
            filename_folded, pattern_folded
        ):
            return True
    return False


def _runner_settings(name: str, content: str) -> dict[str, Any]:
    if name == "pyproject.toml":
        tools = tomllib.loads(content).get("tool", {})
        return {key: tools[key] for key in ("pytest", "tox", "coverage", "nox") if key in tools}
    manifest = json.loads(content or "{}")
    scripts = manifest.get("scripts", {})
    return {
        **{
            key: manifest[key]
            for key in ("jest", "vitest", "mocha", "ava", "nyc")
            if key in manifest
        },
        "scripts": {
            key: value
            for key, value in scripts.items()
            if key in {"test", "pretest", "posttest"} or key.startswith("test:")
        },
    }


def _runner_settings_changed(name: str, before: str, after: str) -> bool:
    if name not in {"pyproject.toml", "package.json"} or before == after:
        return False
    try:
        return _runner_settings(name, before) != _runner_settings(name, after)
    except (ValueError, AttributeError, TypeError):
        return True


def edit_file(
    workspace_root: Path,
    file_path: str,
    old_str: str = "",
    new_str: str = "",
    target_files_whitelist: list[str] | None = None,
    *,
    delete: bool = False,
    test_roots: Collection[str] = (),
    runner_manifest_paths: Collection[str] = (),
) -> EditResult:
    """Surgically modify, create, or delete a file inside the task worktree.

    Guards enforced:
        1. Whitelist guard: file_path must be in target_files_whitelist.
        2. Test guard: Coder agent is strictly forbidden from editing tests (D1).
        3. Protected paths guard: Manifests/lockfiles/CI require explicit whitelist inclusion.
        4. Symlink/Traversal guard: Target and parents must remain within workspace.
    """
    try:
        clean_path = normalize_workspace_rel_path(workspace_root, file_path)
    except (PermissionError, ValueError) as exc:
        return EditResult(
            success=False,
            file_path=file_path,
            message=f"SecurityError: {exc}",
        )

    clean_whitelist = [
        normalize_workspace_rel_path(workspace_root, f)
        for f in (target_files_whitelist if target_files_whitelist is not None else [])
    ]

    # Guard 1: Whitelist check
    if clean_path not in clean_whitelist:
        return EditResult(
            success=False,
            file_path=clean_path,
            message=(
                f"PermissionDenied: File '{clean_path}' is not in authorized target_files whitelist: "
                f"{clean_whitelist}. Coder cannot touch files outside the planned scope."
            ),
        )

    # Guard 2: Test path check
    if is_test_path(clean_path, test_roots):
        return EditResult(
            success=False,
            file_path=clean_path,
            message=(
                f"PermissionDenied: Coder agent is forbidden from creating or modifying test files ('{clean_path}'). "
                f"Only the Tester agent authors and edits tests."
            ),
        )

    # Guard 3: Protected path check
    is_protected = is_protected_path(clean_path)

    # Guard 4: Workspace path containment & symlink check
    try:
        target = validate_workspace_path(workspace_root, clean_path)
    except (PermissionError, OSError) as exc:
        return EditResult(
            success=False,
            file_path=clean_path,
            message=f"SecurityError: {exc}",
        )

    # Guard 5: Reject any .git metadata path even if whitelisted
    if any(
        part.casefold() == ".git" for part in PurePosixPath(clean_path.replace("\\", "/")).parts
    ):
        return EditResult(
            success=False,
            file_path=clean_path,
            message=f"SecurityError: Access to '.git' metadata is forbidden ('{clean_path}').",
        )

    def runner_change_denied(before: str, after: str) -> bool:
        return clean_path not in runner_manifest_paths and _runner_settings_changed(
            target.name.casefold(), before, after
        )

    runner_denial = EditResult(
        False,
        clean_path,
        f"PermissionDenied: Runner settings in '{clean_path}' require plan approval.",
    )

    # Explicit file deletion
    if delete:
        if not target.exists():
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"Error: File '{clean_path}' does not exist to be deleted.",
                is_protected=is_protected,
            )
        if not target.is_file():
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"Error: '{clean_path}' is not a file to be deleted.",
                is_protected=is_protected,
            )
        try:
            if target.name.casefold() in {
                "pyproject.toml",
                "package.json",
            } and runner_change_denied(target.read_text(encoding="utf-8"), ""):
                return runner_denial
            target.unlink()
        except OSError as exc:
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"FileSystemError deleting file '{clean_path}': {exc}",
                is_protected=is_protected,
            )
        return EditResult(
            success=True,
            file_path=clean_path,
            message=f"Successfully deleted file '{clean_path}'",
            is_protected=is_protected,
            is_deleted=True,
        )

    # Surgical replacement or creation
    if new_str.lstrip().startswith("[Historical "):
        return EditResult(
            success=False,
            file_path=clean_path,
            message=(
                "Error: new_str contains a compacted history placeholder ('[Historical ...]'). "
                "Read the actual file with read_file_range and provide real code."
            ),
        )

    if old_str == "":
        # File creation mode
        if target.exists():
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"Error: File '{clean_path}' already exists. Specify old_str to replace existing content.",
            )
        if runner_change_denied("", new_str):
            return runner_denial
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_str, encoding="utf-8")
        except OSError as exc:
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"FileSystemError creating file '{clean_path}': {exc}",
            )
        return EditResult(
            success=True,
            file_path=clean_path,
            message=f"Successfully created file '{clean_path}'",
            is_protected=is_protected,
            is_new_file=True,
        )

    # Edit existing file mode
    if not target.is_file():
        return EditResult(
            success=False,
            file_path=clean_path,
            message=f"Error: File '{clean_path}' does not exist to be edited.",
        )

    try:
        content = target.read_bytes().decode("utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return EditResult(
            success=False,
            file_path=clean_path,
            message=f"Error reading file '{clean_path}': {exc}",
        )

    # Direct match check
    if old_str in content:
        matches = content.count(old_str)
        if matches != 1:
            return EditResult(
                success=False,
                file_path=clean_path,
                message=(
                    f"Error: old_str matches {matches} occurrences in '{clean_path}'. "
                    f"Please include more surrounding context lines in old_str to ensure a unique match."
                ),
            )
        if "\r\n" in content and "\r\n" not in new_str:
            target_new = new_str.replace("\n", "\r\n")
        elif "\r\n" not in content and "\r\n" in new_str:
            target_new = new_str.replace("\r\n", "\n")
        else:
            target_new = new_str
        updated_content = content.replace(old_str, target_new, 1)
    else:
        # Cross-platform newline normalization fallback (handles CRLF vs LF differences)
        norm_content = content.replace("\r\n", "\n")
        norm_old = old_str.replace("\r\n", "\n")
        norm_new = new_str.replace("\r\n", "\n")
        matches = norm_content.count(norm_old)
        if matches == 0:
            return EditResult(
                success=False,
                file_path=clean_path,
                message=f"Error: old_str was not found in '{clean_path}'. Verify indentation and surrounding lines.",
            )
        if matches > 1:
            return EditResult(
                success=False,
                file_path=clean_path,
                message=(
                    f"Error: old_str matches {matches} occurrences in '{clean_path}'. "
                    f"Please include more surrounding context lines in old_str to ensure a unique match."
                ),
            )
        updated_norm = norm_content.replace(norm_old, norm_new, 1)
        # Restore CRLF if file originally used CRLF line endings
        updated_content = updated_norm.replace("\n", "\r\n") if "\r\n" in content else updated_norm

    if runner_change_denied(content, updated_content):
        return runner_denial
    try:
        target.write_bytes(updated_content.encode("utf-8"))
    except OSError as exc:
        return EditResult(
            success=False,
            file_path=clean_path,
            message=f"FileSystemError writing to '{clean_path}': {exc}",
        )

    return EditResult(
        success=True,
        file_path=clean_path,
        message=f"Successfully updated '{clean_path}'",
        is_protected=is_protected,
        is_new_file=False,
    )


def delete_file(
    workspace_root: Path,
    file_path: str,
    target_files_whitelist: list[str],
) -> EditResult:
    """Explicitly delete a file inside the task worktree within the target files whitelist."""
    return edit_file(
        workspace_root=workspace_root,
        file_path=file_path,
        old_str="",
        new_str="",
        target_files_whitelist=target_files_whitelist,
        delete=True,
    )
