"""Coder agent tools package.

All tools granted exclusively to the Coder agent (AGT5).
"""

from oswald.core.llm.types import ToolDefinition
from oswald.core.tools.coder.checks import (
    ALLOWLISTED_COMMANDS,
    StaticCheckResult,
    run_static_check,
)
from oswald.core.tools.coder.edit import (
    EditResult,
    delete_file,
    edit_file,
    is_protected_path,
    is_test_path,
)
from oswald.core.tools.coder.imports import check_declared_imports, get_declared_packages
from oswald.core.tools.coder.read import (
    SHARED_READ_TOOL_DEFINITIONS,
    get_file_summary,
    list_files,
    parse_strict_bool,
    read_file_range,
    read_symbol,
    search_code,
    validate_workspace_path,
)

CODER_TOOL_DEFINITIONS: list[ToolDefinition] = [
    *SHARED_READ_TOOL_DEFINITIONS,
    ToolDefinition(
        name="edit_file",
        description=(
            "Modify an existing file by replacing old_str with new_str, or create a new file if old_str is empty. "
            "Must be within authorized target_files. Cannot edit test files or sensitive manifests without authorization."
        ),
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path of file to edit or create",
                },
                "old_str": {
                    "type": "string",
                    "description": "Exact text chunk to be replaced. Pass empty string to create a new file.",
                    "default": "",
                },
                "new_str": {
                    "type": "string",
                    "description": "Replacement text content.",
                    "default": "",
                },
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="delete_file",
        description=(
            "Delete an existing file from the workspace. "
            "Must be within authorized target_files. Cannot delete test files or sensitive manifests without authorization."
        ),
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path of file to delete",
                },
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="run_static_check",
        description=(
            "Run an allowlisted static quality check inside the sandbox. "
            "Allowed check_name options: 'ruff_check', 'ruff_format', 'mypy', 'syntax_check'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "check_name": {
                    "type": "string",
                    "enum": ["ruff_check", "ruff_format", "mypy", "syntax_check"],
                    "description": "Name of the static check to execute",
                },
            },
            "required": ["check_name"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="check_declared_imports",
        description="Verify that imports in changed files are declared in dependencies. Read-only.",
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ),
]

__all__ = [
    "ALLOWLISTED_COMMANDS",
    "CODER_TOOL_DEFINITIONS",
    "SHARED_READ_TOOL_DEFINITIONS",
    "EditResult",
    "StaticCheckResult",
    "check_declared_imports",
    "delete_file",
    "edit_file",
    "get_declared_packages",
    "get_file_summary",
    "is_protected_path",
    "is_test_path",
    "list_files",
    "parse_strict_bool",
    "read_file_range",
    "read_symbol",
    "run_static_check",
    "search_code",
    "validate_workspace_path",
]
