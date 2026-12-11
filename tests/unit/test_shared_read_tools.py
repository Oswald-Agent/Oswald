"""Regression tests for shared agent read arguments and batching."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from oswald.core.agents.tool_batching import execute_tool_calls_batched
from oswald.core.agents.tool_runner import (
    SHARED_READ_TOOL_NAMES,
    execute_shared_read_tool,
    run_tool_calls_with_read_concurrency,
)
from oswald.core.llm.types import ToolCall


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("list_files", {"recursive": "false"}, "JSON boolean"),
        ("list_files", {"recursive": None}, "JSON boolean"),
        ("search_code", {"query": "text", "is_regex": "false"}, "JSON boolean"),
        ("search_code", {"query": "text", "is_regex": 0}, "JSON boolean"),
        ("search_code", {"query": "text", "file_pattern": None}, "JSON string"),
        ("read_file_range", {"file_path": "a.py", "start_line": 0}, "at least 1"),
        ("read_file_range", {"file_path": "a.py", "start_line": 2, "end_line": 1}, "greater than"),
        ("read_file_range", {"file_path": "a.py", "end_line": True}, "JSON integer"),
        ("read_file_range", {"file_path": "a.py", "end_line": None}, "JSON integer"),
        ("get_file_summary", {"file_path": 123}, "JSON string"),
        ("read_symbol", {}, "missing required argument"),
        ("list_files", {"unknown": True}, "unexpected argument"),
    ],
)
def test_shared_read_rejects_invalid_arguments(
    tmp_path: Path, name: str, arguments: dict[str, Any], message: str
) -> None:
    output, success = execute_shared_read_tool(
        tmp_path, ToolCall(id="invalid", name=name, arguments=arguments)
    )
    assert not success
    assert output.startswith(f"Error: Invalid arguments for '{name}'")
    assert message in output


@pytest.mark.parametrize("batcher", ["planner-and-coder", "tester-and-reviewer"])
async def test_shared_read_batch_keeps_false_flags_and_preserves_result_order(
    tmp_path: Path, batcher: str
) -> None:
    (tmp_path / "first.txt").write_text("a.b\naxb\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "second.txt").write_text("extra", encoding="utf-8")

    async def run_one(call: ToolCall) -> tuple[str, bool]:
        return await asyncio.to_thread(execute_shared_read_tool, tmp_path, call)

    calls = [
        ToolCall(id="list", name="list_files", arguments={"recursive": False}),
        ToolCall(
            id="invalid",
            name="read_file_range",
            arguments={"file_path": "first.txt", "start_line": "invalid"},
        ),
        ToolCall(id="search", name="search_code", arguments={"query": "a.b", "is_regex": False}),
    ]
    if batcher == "planner-and-coder":
        results = await execute_tool_calls_batched(calls, run_one)
    else:
        results = await run_tool_calls_with_read_concurrency(
            calls, read_only_names=SHARED_READ_TOOL_NAMES, run_one=run_one
        )

    assert [success for _, success in results] == [True, False, True]
    assert "first.txt" in results[0][0] and "second.txt" not in results[0][0]
    assert "'start_line' must be a JSON integer" in results[1][0]
    assert "a.b" in results[2][0] and "axb" not in results[2][0]
