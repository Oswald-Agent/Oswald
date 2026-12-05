"""Batching helper to run contiguous read-only tool calls concurrently while preserving order."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence

from oswald.core.llm.types import ToolCall

READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file_range",
        "search_code",
        "list_files",
        "read_symbol",
        "get_file_summary",
        "list_installed_packages",
    }
)


def is_read_only_tool(tool_call: ToolCall) -> bool:
    """Return True if a tool call is side-effect-free and safe to run concurrently."""
    return tool_call.name in READ_ONLY_TOOL_NAMES


async def execute_tool_calls_batched[T](
    tool_calls: Sequence[ToolCall],
    executor: Callable[[ToolCall], Awaitable[T]],
    *,
    is_parallel_safe: Callable[[ToolCall], bool] = is_read_only_tool,
    max_concurrency: int | None = None,
) -> list[T]:
    """Execute tool calls in order, running contiguous parallel-safe runs concurrently.

    Mutating or stateful tool calls act as barriers and execute sequentially so that
    read-after-write and write-after-read ordering is strictly preserved.
    """
    if not tool_calls:
        return []

    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None

    async def _run_one(tc: ToolCall) -> T:
        if semaphore is None:
            return await executor(tc)
        async with semaphore:
            return await executor(tc)

    results: list[T] = []
    idx = 0
    total = len(tool_calls)
    while idx < total:
        if is_parallel_safe(tool_calls[idx]):
            end = idx + 1
            while end < total and is_parallel_safe(tool_calls[end]):
                end += 1
            if end - idx == 1:
                results.append(await _run_one(tool_calls[idx]))
            else:
                batch = await asyncio.gather(*(_run_one(tc) for tc in tool_calls[idx:end]))
                results.extend(batch)
            idx = end
        else:
            results.append(await _run_one(tool_calls[idx]))
            idx += 1

    return results
