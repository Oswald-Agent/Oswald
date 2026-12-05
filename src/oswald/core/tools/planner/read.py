"""Read-only inspection tools exclusively granted to the Planner agent."""

from __future__ import annotations

from pathlib import Path

from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.types import ToolDefinition
from oswald.core.tools.coder.read import (
    SHARED_READ_TOOL_DEFINITIONS,
)
from oswald.core.tools.coder.read import (
    get_file_summary as _get_file_summary,
)
from oswald.core.tools.coder.read import (
    list_files as _list_files,
)
from oswald.core.tools.coder.read import (
    read_file_range as _read_file_range,
)
from oswald.core.tools.coder.read import (
    read_symbol as _read_symbol,
)
from oswald.core.tools.coder.read import (
    search_code as _search_code,
)
from oswald.core.tools.packages import (
    LIST_INSTALLED_PACKAGES_TOOL_DEFINITION,
)
from oswald.core.tools.packages import (
    list_installed_packages as list_installed_packages,
)

PLANNER_TOOL_DEFINITIONS: list[ToolDefinition] = [
    *SHARED_READ_TOOL_DEFINITIONS,
    LIST_INSTALLED_PACKAGES_TOOL_DEFINITION,
]


def read_file_range(
    workspace_root: Path,
    file_path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """Read line slice from workspace file (strictly read-only)."""
    return _read_file_range(
        workspace_root=workspace_root,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
    )


def search_code(
    workspace_root: Path,
    query: str,
    file_pattern: str | None = None,
    is_regex: bool = False,
    directory: str | None = None,
) -> str:
    """Search code across workspace (strictly read-only)."""
    return _search_code(
        workspace_root=workspace_root,
        query=query,
        file_pattern=file_pattern,
        is_regex=is_regex,
        directory=directory,
    )


def list_files(
    workspace_root: Path,
    directory: str = ".",
    recursive: bool = True,
) -> str:
    """List directory contents in workspace (strictly read-only)."""
    return _list_files(
        workspace_root=workspace_root,
        directory=directory,
        recursive=recursive,
    )


def read_symbol(
    workspace_root: Path,
    symbol_name: str,
    indexer: CodeIndexer | None = None,
) -> str:
    """Read symbol definition from workspace or code indexer (strictly read-only)."""
    return _read_symbol(
        workspace_root=workspace_root,
        symbol_name=symbol_name,
        indexer=indexer,
    )


def get_file_summary(
    workspace_root: Path,
    file_path: str,
    indexer: CodeIndexer | None = None,
) -> str:
    """Retrieve indexed symbol summary or skeleton for a file (strictly read-only)."""
    return _get_file_summary(
        workspace_root=workspace_root,
        file_path=file_path,
        indexer=indexer,
    )
