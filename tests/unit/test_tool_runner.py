"""Unit tests for shared read tool argument validation and cross-role batch handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from oswald.core.agents.coder import CoderAgent, CoderInput
from oswald.core.agents.planner import PlannerAgent, PlannerInput
from oswald.core.agents.reviewer import ReviewerAgent, ReviewerInput
from oswald.core.agents.tester import TesterAgent, TesterInput
from oswald.core.agents.tool_runner import execute_shared_read_tool
from oswald.core.artifacts.models import (
    CodeChanges,
    PlanSpec,
    TaskItem,
    TestResults,
)
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMResponse, Role, StopReason, ToolCall
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig
from oswald.core.vcs.workspace import FakeWorkspaceDiff


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "top.py").write_text("expr = 'a+b'\nline2 = 2\n", encoding="utf-8")
    sub = ws / "nested"
    sub.mkdir()
    (sub / "inner.py").write_text("def inner_fn():\n    return 1\n", encoding="utf-8")
    return ws


def test_list_files_false_boolean_remains_non_recursive(workspace: Path) -> None:
    out, ok = execute_shared_read_tool(
        workspace,
        ToolCall(id="1", name="list_files", arguments={"directory": ".", "recursive": False}),
    )
    assert ok is True
    assert "top.py" in out
    assert "nested/inner.py" not in out


def test_search_code_false_boolean_stays_literal(workspace: Path) -> None:
    # Regex 'a+b' would match 'ab' if is_regex were coerced to True, but literal 'a+b' matches top.py only.
    (workspace / "regex_only.py").write_text("val = 'ab'\n", encoding="utf-8")
    out, ok = execute_shared_read_tool(
        workspace,
        ToolCall(id="1", name="search_code", arguments={"query": "a+b", "is_regex": False}),
    )
    assert ok is True
    assert "top.py:1:" in out
    assert "regex_only.py" not in out


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_fragment"),
    [
        ("list_files", {"recursive": "false"}, "expected boolean"),
        ("list_files", {"recursive": 1}, "expected boolean"),
        ("list_files", {"directory": 123}, "expected string"),
        ("search_code", {"query": "a+b", "is_regex": "false"}, "expected boolean"),
        ("search_code", {"query": "a+b", "is_regex": 0}, "expected boolean"),
        ("search_code", {"query": ""}, "expected non-empty string"),
        ("search_code", {"query": 123}, "expected non-empty string"),
        ("search_code", {"query": "a", "file_pattern": 42}, "expected string"),
        ("search_code", {"query": "a", "directory": True}, "expected string"),
        ("read_file_range", {"file_path": "top.py", "start_line": 0}, "expected integer >= 1"),
        ("read_file_range", {"file_path": "top.py", "start_line": -2}, "expected integer >= 1"),
        ("read_file_range", {"file_path": "top.py", "start_line": "1"}, "expected integer >= 1"),
        ("read_file_range", {"file_path": "top.py", "start_line": True}, "expected integer >= 1"),
        ("read_file_range", {"file_path": "top.py", "end_line": 0}, "expected integer >= 1"),
        ("read_file_range", {"file_path": "top.py", "end_line": "2"}, "expected integer >= 1"),
        (
            "read_file_range",
            {"file_path": "top.py", "start_line": 3, "end_line": 1},
            "start_line (3) cannot be greater than end_line (1)",
        ),
        ("read_file_range", {}, "Missing required argument 'file_path'"),
        ("get_file_summary", {"file_path": ""}, "expected non-empty string"),
        ("read_symbol", {"symbol_name": ""}, "expected non-empty string"),
        ("list_files", {"unexpected": True}, "Unexpected argument(s)"),
    ],
)
def test_execute_shared_read_tool_rejects_malformed_arguments(
    workspace: Path,
    tool_name: str,
    arguments: dict[str, Any],
    expected_fragment: str,
) -> None:
    out, ok = execute_shared_read_tool(
        workspace,
        ToolCall(id="bad", name=tool_name, arguments=arguments),
    )
    assert ok is False
    assert out.startswith("Error:")
    assert expected_fragment in out


def test_execute_shared_read_tool_catches_path_traversal(workspace: Path) -> None:
    out, ok = execute_shared_read_tool(
        workspace,
        ToolCall(id="trav", name="read_file_range", arguments={"file_path": "../outside.txt"}),
    )
    assert ok is False
    assert out.startswith("Error:")
    assert "outside workspace" in out


def _batch_calls() -> list[ToolCall]:
    return [
        ToolCall(
            id="c1",
            name="read_file_range",
            arguments={"file_path": "top.py", "start_line": 1, "end_line": 1},
        ),
        ToolCall(id="c2", name="list_files", arguments={"directory": ".", "recursive": "false"}),
        ToolCall(id="c3", name="search_code", arguments={"query": "a+b", "is_regex": False}),
        ToolCall(
            id="c4", name="read_file_range", arguments={"file_path": "top.py", "start_line": 0}
        ),
        ToolCall(id="c5", name="list_files", arguments={"directory": ".", "recursive": False}),
    ]


def _extract_tool_outputs(llm: FakeLLMClient) -> list[tuple[str, str]]:
    """Return (tool_call_id, content) for the second request's tool messages."""
    tool_msgs = [m for m in llm.requests[1].messages if m.role == Role.TOOL]
    return [(m.tool_call_id or "", m.content) for m in tool_msgs]


async def test_all_roles_return_identical_batch_results_and_errors(workspace: Path) -> None:
    spec = PlanSpec(
        task_id="t1",
        summary="Inspect",
        target_files=["top.py"],
        tasks=[TaskItem(step=1, description="Inspect", target_file="top.py", action="modify")],
        acceptance_criteria=["Done"],
        content="# Plan",
    )
    changes = CodeChanges(
        task_id="t1",
        status="COMPLETED",
        summary="Done",
        modified_files=["top.py"],
        diff="--- a/top.py\n+++ b/top.py",
        content="# Changes",
    )
    test_results = TestResults(
        task_id="t1",
        passed=True,
        tests_run=1,
        test_files=["tests/test_top.py"],
        output="1 passed",
        content="# Tests",
    )

    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="t1", workspace_path=workspace))
    await sandbox.start()

    # 1. Planner
    planner_llm = FakeLLMClient()
    planner_llm.enqueue(
        LLMResponse(content="", stop_reason=StopReason.TOOL_USE, tool_calls=_batch_calls())
    )
    planner_llm.enqueue_text(
        json.dumps(
            {
                "summary": "Inspect",
                "target_files": ["top.py"],
                "tasks": [
                    {
                        "step": 1,
                        "description": "Inspect",
                        "target_file": "top.py",
                        "action": "modify",
                    }
                ],
                "acceptance_criteria": ["Done"],
                "has_open_questions": False,
                "open_questions": [],
                "dependencies": [],
                "content": "# Plan",
            }
        )
    )
    await PlannerAgent(planner_llm, workspace, model="fake/planner").run(
        PlannerInput(task_id="t1", prompt="Inspect")
    )

    # 2. Coder
    coder_llm = FakeLLMClient()
    coder_llm.enqueue(
        LLMResponse(content="", stop_reason=StopReason.TOOL_USE, tool_calls=_batch_calls())
    )
    coder_llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "summary": "Done",
                "deviations": [],
                "known_limitations": [],
                "test_attention": [],
                "dependency_changes": [],
                "content": "# Changes",
            }
        )
    )
    await CoderAgent(
        coder_llm,
        sandbox,
        FakeWorkspaceDiff(diff="--- a/top.py\n+++ b/top.py", changed_files=["top.py"]),
        workspace,
        model="fake/coder",
    ).run(CoderInput(task_id="t1", spec=spec))

    # 3. Tester
    tester_llm = FakeLLMClient()
    tester_llm.enqueue(
        LLMResponse(content="", stop_reason=StopReason.TOOL_USE, tool_calls=_batch_calls())
    )
    tester_llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "passed": True,
                "tests_run": 1,
                "tests_failed": 0,
                "summary": "Passed",
                "content": "# Tests",
            }
        )
    )
    await TesterAgent(tester_llm, sandbox, workspace, model="fake/tester").run(
        TesterInput(task_id="t1", spec=spec, changes=changes)
    )

    # 4. Reviewer
    reviewer_llm = FakeLLMClient()
    reviewer_llm.enqueue(
        LLMResponse(content="", stop_reason=StopReason.TOOL_USE, tool_calls=_batch_calls())
    )
    reviewer_llm.enqueue_text(
        json.dumps(
            {
                "verdict": "APPROVED",
                "summary": "Looks good",
                "blocking_issues": [],
                "content": "# Review",
            }
        )
    )
    await ReviewerAgent(reviewer_llm, model="fake/reviewer", workspace_root=workspace).run(
        ReviewerInput(task_id="t1", spec=spec, changes=changes, test_results=test_results)
    )

    planner_out = _extract_tool_outputs(planner_llm)
    coder_out = _extract_tool_outputs(coder_llm)
    tester_out = _extract_tool_outputs(tester_llm)
    reviewer_out = _extract_tool_outputs(reviewer_llm)

    assert planner_out == coder_out == tester_out == reviewer_out
    assert [cid for cid, _ in planner_out] == ["c1", "c2", "c3", "c4", "c5"]

    by_id = dict(planner_out)
    assert "1 | expr = 'a+b'" in by_id["c1"]
    assert by_id["c2"].startswith("Error: Invalid argument 'recursive'")
    assert "top.py:1: expr = 'a+b'" in by_id["c3"]
    assert by_id["c4"].startswith("Error: Invalid argument 'start_line'")
    assert by_id["c5"] == "top.py"
