"""Shared read-only tool dispatch and concurrent batch execution for agents."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.types import ToolCall
from oswald.core.tools.coder.read import (
    get_file_summary,
    list_files,
    read_file_range,
    read_symbol,
    search_code,
)

SHARED_READ_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file_range",
        "search_code",
        "list_files",
        "read_symbol",
        "get_file_summary",
    }
)


_ALLOWED_SHARED_READ_ARGS: dict[str, frozenset[str]] = {
    "read_file_range": frozenset({"file_path", "start_line", "end_line"}),
    "search_code": frozenset({"query", "file_pattern", "is_regex", "directory"}),
    "list_files": frozenset({"directory", "recursive"}),
    "read_symbol": frozenset({"symbol_name"}),
    "get_file_summary": frozenset({"file_path"}),
}


def _parse_required_str(args: Mapping[str, Any], field: str, tool_name: str) -> str:
    if field not in args or args[field] is None:
        raise ValueError(f"Missing required argument '{field}' for '{tool_name}'")
    val = args[field]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(
            f"Invalid argument '{field}' for '{tool_name}': expected non-empty string, got {val!r}"
        )
    return val


def _parse_optional_str(
    args: Mapping[str, Any],
    field: str,
    tool_name: str,
) -> str | None:
    if field not in args or args[field] is None:
        return None
    val = args[field]
    if not isinstance(val, str):
        raise ValueError(
            f"Invalid argument '{field}' for '{tool_name}': expected string, got {val!r}"
        )
    return val


def _parse_strict_bool_arg(
    args: Mapping[str, Any],
    field: str,
    tool_name: str,
    *,
    default: bool,
) -> bool:
    if field not in args or args[field] is None:
        return default
    val = args[field]
    if not isinstance(val, bool):
        raise ValueError(
            f"Invalid argument '{field}' for '{tool_name}': expected boolean, got {val!r}"
        )
    return val


def _parse_positive_int_arg(
    args: Mapping[str, Any],
    field: str,
    tool_name: str,
) -> int | None:
    if field not in args or args[field] is None:
        return None
    val = args[field]
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(
            f"Invalid argument '{field}' for '{tool_name}': expected integer >= 1, got {val!r}"
        )
    return val


def execute_shared_read_tool(
    workspace_root: Path,
    call: ToolCall,
    indexer: CodeIndexer | None = None,
) -> tuple[str, bool]:
    """Execute one of the shared read-only workspace tools synchronously."""
    name = call.name
    if name not in SHARED_READ_TOOL_NAMES:
        return f"Error: Unknown read-only tool '{name}'", False

    args = call.arguments
    if not isinstance(args, Mapping):
        return (
            f"Error: Invalid arguments for '{name}': expected object, got {type(args).__name__}",
            False,
        )

    unexpected = sorted(set(args.keys()) - _ALLOWED_SHARED_READ_ARGS[name])
    if unexpected:
        return (
            f"Error: Unexpected argument(s) for '{name}': {', '.join(unexpected)}",
            False,
        )

    try:
        if name == "read_file_range":
            file_path = _parse_required_str(args, "file_path", name)
            start_val = _parse_positive_int_arg(args, "start_line", name)
            start = 1 if start_val is None else start_val
            end = _parse_positive_int_arg(args, "end_line", name)
            if end is not None and start > end:
                return (
                    f"Error: start_line ({start}) cannot be greater than end_line ({end})",
                    False,
                )
            out = read_file_range(workspace_root, file_path, start, end)
            return out, not out.startswith("Error:")

        if name == "search_code":
            query = _parse_required_str(args, "query", name)
            file_pat = _parse_optional_str(args, "file_pattern", name)
            is_re = _parse_strict_bool_arg(args, "is_regex", name, default=False)
            directory = _parse_optional_str(args, "directory", name)
            out = search_code(
                workspace_root,
                query,
                file_pat,
                is_re,
                directory=directory,
            )
            return out, not out.startswith("Error:")

        if name == "list_files":
            directory_val = _parse_optional_str(args, "directory", name)
            directory = "." if directory_val is None else directory_val
            recursive = _parse_strict_bool_arg(args, "recursive", name, default=True)
            out = list_files(workspace_root, directory, recursive)
            return out, not out.startswith("Error:")

        if name == "read_symbol":
            symbol = _parse_required_str(args, "symbol_name", name)
            out = read_symbol(workspace_root, symbol, indexer)
            return out, not out.startswith("Error:")

        if name == "get_file_summary":
            file_path = _parse_required_str(args, "file_path", name)
            out = get_file_summary(workspace_root, file_path, indexer)
            return out, not out.startswith("Error:")
    except Exception as exc:
        return f"Error: {exc}", False

    return f"Error: Unknown read-only tool '{name}'", False


async def run_tool_calls_with_read_concurrency[T](
    tool_calls: Sequence[ToolCall],
    *,
    read_only_names: frozenset[str],
    run_one: Callable[[ToolCall], Awaitable[T]],
) -> list[T]:
    """Execute consecutive read-only tool calls concurrently via asyncio.gather.

    Non-read-only calls run sequentially in order so side-effect ordering is preserved.
    """
    results: list[T] = []
    idx = 0
    total = len(tool_calls)
    while idx < total:
        if tool_calls[idx].name in read_only_names:
            batch: list[ToolCall] = []
            while idx < total and tool_calls[idx].name in read_only_names:
                batch.append(tool_calls[idx])
                idx += 1
            if len(batch) == 1:
                results.append(await run_one(batch[0]))
            else:
                batch_results = await asyncio.gather(*(run_one(tc) for tc in batch))
                results.extend(batch_results)
        else:
            results.append(await run_one(tool_calls[idx]))
            idx += 1
    return results
