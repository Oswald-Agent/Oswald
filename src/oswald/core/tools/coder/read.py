"""Host-side read tools for Coder agent with path traversal and symlink guards."""

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.types import ToolDefinition

MAX_TOOL_OUTPUT_BYTES = 8192

SHARED_READ_TOOL_DEFINITIONS: list[ToolDefinition] = [
    ToolDefinition(
        name="read_file_range",
        description="Read lines from a workspace file (1-indexed). Useful for inspecting code slices.",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the file in workspace",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Starting line number (1-indexed, inclusive)",
                    "minimum": 1,
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "Ending line number (1-indexed, inclusive). Omit to read to end of file (subject to output budget).",
                    "minimum": 1,
                },
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="search_code",
        description="Search for a literal string or regex pattern across workspace files.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "String or regex pattern to search for",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Optional glob pattern to filter files (e.g. '*.py', '*.ts')",
                },
                "is_regex": {
                    "type": "boolean",
                    "description": "Whether query is a regular expression",
                    "default": False,
                },
                "directory": {
                    "type": "string",
                    "description": "Optional relative directory path to restrict search scope (defaults to workspace root '.')",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="get_file_summary",
        description="Get a structural summary (classes, functions, signatures, or leading lines) of a workspace file without reading its full contents.",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the file in workspace",
                },
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="list_files",
        description="List files inside a workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative directory path (defaults to root '.')",
                    "default": ".",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Whether to search recursively into subdirectories",
                    "default": True,
                },
            },
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="read_symbol",
        description="Look up function, class, or method signature and definition across the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "symbol_name": {
                    "type": "string",
                    "description": "Name of the symbol (function, method, class) to look up",
                },
            },
            "required": ["symbol_name"],
            "additionalProperties": False,
        },
    ),
]


def parse_strict_bool(value: Any, *, field_name: str = "flag", default: bool = False) -> bool:
    """Parse a boolean strictly without Python's truthiness pitfall (bool('false') == True)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"Invalid boolean for '{field_name}': expected bool, got {value!r}")


def truncate_output(text: str, max_bytes: int = MAX_TOOL_OUTPUT_BYTES) -> str:
    """Truncate tool output if it exceeds maximum byte budget."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return f"{truncated}\n\n[... Output truncated: exceeded {max_bytes} bytes ceiling ...]"


def normalize_workspace_rel_path(workspace_root: Path, path_str: str) -> str:
    """Normalize a path to be strictly relative to workspace_root.

    Handles absolute paths inside the workspace, leading slashes, and ./ prefixes.
    Raises PermissionError on traversal outside workspace.
    """
    clean = path_str.strip()
    if "\0" in clean:
        raise PermissionError("Invalid path: embedded null byte")
    if not clean:
        return ""
    ws = workspace_root.resolve()
    p = Path(clean)
    if p.is_absolute():
        try:
            if p.resolve().is_relative_to(ws):
                return p.resolve().relative_to(ws).as_posix()
        except (ValueError, RuntimeError):
            pass

        if clean == "/workspace" or clean.startswith("/workspace/"):
            cand = clean.removeprefix("/workspace").lstrip("/")
            return cand

        # Known system root directories on host Linux/Unix systems
        system_roots = {
            "etc",
            "var",
            "usr",
            "home",
            "root",
            "tmp",
            "opt",
            "bin",
            "sbin",
            "lib",
            "dev",
            "proc",
            "sys",
            "private",
        }
        if p.exists() or (len(p.parts) > 1 and p.parts[1] in system_roots):
            raise PermissionError(
                f"Path traversal detected: '{path_str}' resolves outside workspace"
            )

        rel_cand = clean.lstrip("/")
        resolved = (ws / rel_cand).resolve()
        if not resolved.is_relative_to(ws):
            raise PermissionError(
                f"Path traversal detected: '{path_str}' resolves outside workspace"
            )
        return rel_cand

    while clean.startswith("./") or clean.startswith("/"):
        if clean.startswith("./"):
            clean = clean.removeprefix("./")
        if clean.startswith("/"):
            clean = clean.removeprefix("/")
    return clean


def validate_workspace_path(workspace_root: Path, rel_path: str) -> Path:
    """Ensure path resolves strictly within the workspace worktree and rejects symlinks."""
    clean_rel = normalize_workspace_rel_path(workspace_root, rel_path)
    if not clean_rel:
        raise FileNotFoundError("Empty file path provided")
    ws = workspace_root.resolve()
    target = (ws / clean_rel).resolve()

    if not target.is_relative_to(ws):
        raise PermissionError(f"Path traversal detected: '{rel_path}' resolves outside workspace")

    # Check that no existing path component in workspace is a symlink pointing outside
    current = ws
    for part in Path(clean_rel).parts:
        current = current / part
        if current.is_symlink():
            resolved_link = current.resolve()
            if not resolved_link.is_relative_to(ws):
                raise PermissionError(
                    f"Symlink traversal detected: '{current}' points outside workspace to '{resolved_link}'"
                )

    return target


def read_file_range(
    workspace_root: Path,
    file_path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """Read a specific slice of lines from a workspace file (1-indexed, inclusive)."""
    try:
        target = validate_workspace_path(workspace_root, file_path)
    except FileNotFoundError:
        return f"Error: File '{file_path}' does not exist"

    if not target.is_file():
        return f"Error: File '{file_path}' does not exist"

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: File '{file_path}' is not valid UTF-8 text"
    except OSError as exc:
        return f"Error reading file '{file_path}': {exc}"

    lines = content.splitlines()
    total_lines = len(lines)
    if start_line < 1:
        start_line = 1
    if end_line is not None and start_line > end_line:
        return f"Error: start_line ({start_line}) cannot be greater than end_line ({end_line})"
    if end_line is None or end_line > total_lines:
        end_line = total_lines

    if start_line > total_lines:
        return f"Error: start_line {start_line} exceeds file length ({total_lines} lines)"

    selected = lines[start_line - 1 : end_line]
    numbered_lines = [f"{start_line + i:4d} | {line}" for i, line in enumerate(selected)]
    output = "\n".join(numbered_lines)
    return truncate_output(output)


def list_files(
    workspace_root: Path,
    directory: str = ".",
    recursive: bool = True,
    max_files: int = 200,
) -> str:
    """List relative file paths inside a workspace directory, filtering exclusions."""
    recursive_flag = parse_strict_bool(recursive, field_name="recursive", default=True)
    excluded_dirs = {
        ".git",
        ".oswald",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        "build",
        "dist",
    }
    dir_arg = directory.strip() if isinstance(directory, str) else "."
    if dir_arg in {"", "/"}:
        dir_arg = "."

    # Exclude .git (e.g. worktree .git files) and other internal dirs before path validation
    raw_parts = Path(dir_arg.replace("\\", "/").lstrip("/")).parts
    if ".git" in raw_parts:
        return "No files found."

    try:
        target_dir = validate_workspace_path(workspace_root, dir_arg)
    except FileNotFoundError:
        return f"Error: Directory '{directory}' does not exist"
    if not target_dir.is_dir():
        return f"Error: Directory '{directory}' does not exist"

    matched: list[str] = []

    ws = workspace_root.resolve()
    if recursive_flag:
        for root, dirs, files in os.walk(target_dir):
            dirs[:] = [d for d in dirs if d not in excluded_dirs]
            for file in files:
                if file in excluded_dirs:
                    continue
                full = Path(root) / file
                rel = full.relative_to(ws).as_posix()
                matched.append(rel)
                if len(matched) >= max_files:
                    break
            if len(matched) >= max_files:
                break
    else:
        for entry in target_dir.iterdir():
            if entry.name in excluded_dirs:
                continue
            if entry.is_file():
                matched.append(entry.relative_to(ws).as_posix())
            if len(matched) >= max_files:
                break

    if not matched:
        return "No files found."

    output = "\n".join(sorted(matched))
    return truncate_output(output)


def search_code(
    workspace_root: Path,
    query: str,
    file_pattern: str | None = None,
    is_regex: bool = False,
    max_matches: int = 50,
    directory: str | None = None,
) -> str:
    """Search code across workspace files with regex or literal matching."""
    is_regex = parse_strict_bool(is_regex, field_name="is_regex", default=False)
    if not query or not query.strip():
        return "Error: Search query cannot be empty"

    ws = workspace_root.resolve()
    search_root = ws
    if directory is not None:
        dir_arg = directory.strip()
        if dir_arg and dir_arg not in {".", "/"}:
            raw_parts = Path(dir_arg.replace("\\", "/").lstrip("/")).parts
            if ".git" in raw_parts:
                return f"No matches found for '{query}'."
            try:
                target_dir = validate_workspace_path(workspace_root, dir_arg)
            except FileNotFoundError:
                return f"Error: Directory '{directory}' does not exist"
            if not target_dir.is_dir():
                return f"Error: Directory '{directory}' does not exist"
            search_root = target_dir

    excluded_dirs = {
        ".git",
        ".oswald",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        "build",
        "dist",
    }

    if is_regex:
        try:
            pattern = re.compile(query)
        except re.error as exc:
            return f"Error: Invalid regex '{query}': {exc}"
    else:
        pattern = None

    matches: list[str] = []
    for root, dirs, files in os.walk(search_root):
        dirs[:] = [d for d in dirs if d not in excluded_dirs]
        for file in files:
            if file in excluded_dirs:
                continue
            if file_pattern and not fnmatch.fnmatch(file, file_pattern):
                continue
            full_path = Path(root) / file
            rel_path = full_path.relative_to(ws).as_posix()

            try:
                content = full_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            for idx, line in enumerate(content.splitlines(), start=1):
                is_hit = pattern.search(line) if pattern else (query in line)
                if is_hit:
                    matches.append(f"{rel_path}:{idx}: {line.strip()}")
                    if len(matches) >= max_matches:
                        break
            if len(matches) >= max_matches:
                break
        if len(matches) >= max_matches:
            break

    if not matches:
        return f"No matches found for '{query}'."

    output = "\n".join(matches)
    return truncate_output(output)


def read_symbol(
    workspace_root: Path,
    symbol_name: str,
    indexer: CodeIndexer | None = None,
) -> str:
    """Find and retrieve symbol definition or signature across workspace."""
    if indexer is not None:
        symbols = indexer.find_symbol(symbol_name)
        if symbols:
            entries: list[str] = []
            for s in symbols:
                entries.append(
                    f"Symbol: {s.name} ({s.kind})\nFile: {s.file_path}:{s.start_line}-{s.end_line}\nSignature: {s.signature or 'N/A'}\nDoc: {s.docstring_first_line or 'None'}"
                )
            return truncate_output("\n\n".join(entries))

    # Fallback to search_code if no indexer provided
    return search_code(workspace_root, f"def {symbol_name}", is_regex=False)


def get_file_summary(
    workspace_root: Path,
    file_path: str,
    indexer: CodeIndexer | None = None,
) -> str:
    """Retrieve indexed symbol summary or skeleton for a file."""
    if indexer is not None:
        skeleton = indexer.get_skeleton([file_path])
        if skeleton.strip():
            return truncate_output(skeleton)

    # Fallback to reading first 50 lines
    return read_file_range(workspace_root, file_path, start_line=1, end_line=50)
