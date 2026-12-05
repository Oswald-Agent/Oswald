"""Shared read-only tool dispatch and concurrent batch execution for agents."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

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


def execute_shared_read_tool(
    workspace_root: Path,
    call: ToolCall,
    indexer: CodeIndexer | None = None,
) -> tuple[str, bool]:
    """Execute one of the shared read-only workspace tools synchronously."""
    name = call.name
    args = call.arguments

    if name == "read_file_range":
        file_path = str(args.get("file_path") or "")
        start = int(args.get("start_line") or 1)
        end_val = args.get("end_line")
        end = int(end_val) if end_val is not None else None
        out = read_file_range(workspace_root, file_path, start, end)
        return out, not out.startswith("Error:")

    if name == "search_code":
        query = str(args.get("query") or "")
        file_pat = args.get("file_pattern")
        is_re = bool(args.get("is_regex", False))
        directory = args.get("directory")
        out = search_code(
            workspace_root,
            query,
            str(file_pat) if file_pat is not None else None,
            is_re,
            directory=str(directory) if directory is not None else None,
        )
        return out, not out.startswith("Error:")

    if name == "list_files":
        directory = str(args.get("directory") or ".")
        recursive = bool(args.get("recursive", True))
        out = list_files(workspace_root, directory, recursive)
        return out, not out.startswith("Error:")

    if name == "read_symbol":
        symbol = str(args.get("symbol_name") or "")
        out = read_symbol(workspace_root, symbol, indexer)
        return out, not out.startswith("Error:")

    if name == "get_file_summary":
        file_path = str(args.get("file_path") or "")
        out = get_file_summary(workspace_root, file_path, indexer)
        return out, not out.startswith("Error:")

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
