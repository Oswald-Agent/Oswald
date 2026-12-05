"""Unit tests for concurrent read-only tool call batching."""

from __future__ import annotations

import asyncio

from oswald.core.agents.tool_batching import execute_tool_calls_batched, is_read_only_tool
from oswald.core.llm.types import ToolCall


def test_is_read_only_tool_classification() -> None:
    assert is_read_only_tool(ToolCall(id="1", name="read_file_range", arguments={}))
    assert is_read_only_tool(ToolCall(id="2", name="search_code", arguments={}))
    assert is_read_only_tool(ToolCall(id="3", name="list_files", arguments={}))
    assert is_read_only_tool(ToolCall(id="4", name="read_symbol", arguments={}))
    assert not is_read_only_tool(ToolCall(id="5", name="edit_file", arguments={}))
    assert not is_read_only_tool(ToolCall(id="6", name="run_static_check", arguments={}))


async def test_contiguous_readonly_calls_run_concurrently_and_preserve_order() -> None:
    active = 0
    max_active = 0

    async def executor(tc: ToolCall) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        # First call sleeps longer than second to verify result ordering
        await asyncio.sleep(0.05 if tc.id == "1" else 0.01)
        active -= 1
        return f"out-{tc.id}"

    calls = [
        ToolCall(id="1", name="read_file_range", arguments={"file_path": "a.py"}),
        ToolCall(id="2", name="search_code", arguments={"query": "foo"}),
        ToolCall(id="3", name="list_files", arguments={}),
    ]
    results = await execute_tool_calls_batched(calls, executor)
    assert max_active == 3
    assert results == ["out-1", "out-2", "out-3"]


async def test_mutating_tool_acts_as_ordering_barrier() -> None:
    timeline: list[str] = []

    async def executor(tc: ToolCall) -> str:
        timeline.append(f"start:{tc.id}")
        await asyncio.sleep(0.01)
        timeline.append(f"end:{tc.id}")
        return tc.id

    calls = [
        ToolCall(id="r1", name="read_file_range", arguments={}),
        ToolCall(id="r2", name="search_code", arguments={}),
        ToolCall(id="w1", name="edit_file", arguments={}),
        ToolCall(id="r3", name="read_file_range", arguments={}),
    ]
    results = await execute_tool_calls_batched(calls, executor)
    assert results == ["r1", "r2", "w1", "r3"]

    # Both r1 and r2 must finish before w1 starts; w1 must finish before r3 starts
    w1_start = timeline.index("start:w1")
    w1_end = timeline.index("end:w1")
    assert timeline.index("end:r1") < w1_start
    assert timeline.index("end:r2") < w1_start
    assert w1_end < timeline.index("start:r3")
