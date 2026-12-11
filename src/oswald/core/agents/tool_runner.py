"""Shared read-only tool dispatch and concurrent batch execution for agents."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.types import ToolCall
from oswald.core.tools.coder.read import (
    SHARED_READ_TOOL_DEFINITIONS,
    get_file_summary,
    list_files,
    read_file_range,
    read_symbol,
    search_code,
)

_SHARED_READ_SCHEMAS = {tool.name: tool.parameters for tool in SHARED_READ_TOOL_DEFINITIONS}
SHARED_READ_TOOL_NAMES: frozenset[str] = frozenset(_SHARED_READ_SCHEMAS)
_ARGUMENT_TYPES = {"string": str, "integer": int, "boolean": bool}


def _shared_read_argument_error(call: ToolCall) -> str | None:
    schema = _SHARED_READ_SCHEMAS[call.name]
    args = call.arguments
    for key in schema.get("required", ()):
        if key not in args:
            return f"missing required argument '{key}'"

    properties = schema["properties"]
    for key, value in args.items():
        if key not in properties:
            return f"unexpected argument '{key}'"
        property_schema = properties[key]
        kind = property_schema["type"]
        if type(value) is not _ARGUMENT_TYPES[kind]:
            return f"'{key}' must be a JSON {kind}"
        minimum = property_schema.get("minimum")
        if minimum is not None and value < minimum:
            return f"'{key}' must be at least {minimum}"

    if call.name == "read_file_range":
        end = args.get("end_line")
        if end is not None and args.get("start_line", 1) > end:
            return "'start_line' cannot be greater than 'end_line'"
    return None


def execute_shared_read_tool(
    workspace_root: Path,
    call: ToolCall,
    indexer: CodeIndexer | None = None,
) -> tuple[str, bool]:
    """Execute one of the shared read-only workspace tools synchronously."""
    name = call.name
    if name not in SHARED_READ_TOOL_NAMES:
        return f"Error: Unknown read-only tool '{name}'", False

    error = _shared_read_argument_error(call)
    if error is not None:
        return f"Error: Invalid arguments for '{name}': {error}", False

    args = call.arguments
    try:
        match name:
            case "read_file_range":
                out = read_file_range(
                    workspace_root,
                    args["file_path"],
                    args.get("start_line", 1),
                    args.get("end_line"),
                )
            case "search_code":
                out = search_code(
                    workspace_root,
                    args["query"],
                    args.get("file_pattern"),
                    args.get("is_regex", False),
                    directory=args.get("directory"),
                )
            case "list_files":
                out = list_files(
                    workspace_root, args.get("directory", "."), args.get("recursive", True)
                )
            case "read_symbol":
                out = read_symbol(workspace_root, args["symbol_name"], indexer)
            case "get_file_summary":
                out = get_file_summary(workspace_root, args["file_path"], indexer)
            case _:
                return f"Error: Unknown read-only tool '{name}'", False
    except Exception as exc:
        return f"Error: '{name}' failed: {exc}", False

    return out, not out.startswith(("Error:", "Error reading file '"))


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
