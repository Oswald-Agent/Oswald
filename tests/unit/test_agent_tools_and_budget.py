"""Unit tests for new agent tools, concurrent read execution, Reviewer tools, and BudgetGuard."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from oswald.cli.__main__ import run as cli_run
from oswald.core.agents.budget import BudgetedLLMClient, TokenBudgetGuard
from oswald.core.agents.coder import BudgetExceededError, CoderAgent, CoderInput
from oswald.core.agents.planner import PlannerAgent, PlannerInput
from oswald.core.agents.reviewer import ReviewerAgent, ReviewerInput
from oswald.core.agents.telemetry import agent_scope
from oswald.core.agents.tester import TesterAgent, TesterInput
from oswald.core.agents.tool_runner import run_tool_calls_with_read_concurrency
from oswald.core.artifacts.models import (
    CodeChanges,
    PlanSpec,
    TaskItem,
    TestResults,
)
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import (
    LLMRequest,
    LLMResponse,
    Message,
    Role,
    StopReason,
    TokenUsage,
    ToolCall,
)
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import ExecResult, SandboxConfig
from oswald.core.tools.coder import CODER_TOOL_DEFINITIONS, SHARED_READ_TOOL_DEFINITIONS
from oswald.core.tools.coder.read import search_code
from oswald.core.tools.packages import list_installed_packages
from oswald.core.tools.planner import PLANNER_TOOL_DEFINITIONS
from oswald.core.tools.tester import TESTER_TOOL_DEFINITIONS, run_http_probe
from oswald.core.vcs.workspace import FakeWorkspaceDiff


def test_tool_definitions_expose_expected_schemas() -> None:
    shared_names = {t.name for t in SHARED_READ_TOOL_DEFINITIONS}
    assert "get_file_summary" in shared_names
    search_schema = next(t for t in SHARED_READ_TOOL_DEFINITIONS if t.name == "search_code")
    assert "directory" in search_schema.parameters["properties"]

    coder_names = {t.name for t in CODER_TOOL_DEFINITIONS}
    assert "delete_file" in coder_names
    edit_schema = next(t for t in CODER_TOOL_DEFINITIONS if t.name == "edit_file")
    assert "delete" not in edit_schema.parameters["properties"]

    planner_names = {t.name for t in PLANNER_TOOL_DEFINITIONS}
    assert {"get_file_summary", "list_installed_packages"} <= planner_names

    tester_names = {t.name for t in TESTER_TOOL_DEFINITIONS}
    assert {"get_file_summary", "list_installed_packages", "run_http_probe"} <= tester_names


def test_search_code_directory_scope(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "src" / "a.py").write_text("needle = 1\n", encoding="utf-8")
    (tmp_path / "other" / "b.py").write_text("needle = 2\n", encoding="utf-8")

    scoped = search_code(tmp_path, "needle", directory="src")
    assert "src/a.py:1: needle = 1" in scoped
    assert "other/b.py" not in scoped

    missing = search_code(tmp_path, "needle", directory="nonexistent")
    assert missing.startswith("Error: Directory 'nonexistent' does not exist")


async def test_concurrent_read_only_batching() -> None:
    calls = [
        ToolCall(id="1", name="read_file_range", arguments={}),
        ToolCall(id="2", name="search_code", arguments={}),
        ToolCall(id="3", name="edit_file", arguments={}),
        ToolCall(id="4", name="list_files", arguments={}),
        ToolCall(id="5", name="get_file_summary", arguments={}),
    ]
    events: list[str] = []

    async def run_one(tc: ToolCall) -> str:
        events.append(f"start:{tc.id}")
        await asyncio.sleep(0.05)
        events.append(f"end:{tc.id}")
        return tc.id

    t0 = time.monotonic()
    results = await run_tool_calls_with_read_concurrency(
        calls,
        read_only_names=frozenset(
            {"read_file_range", "search_code", "list_files", "get_file_summary"}
        ),
        run_one=run_one,
    )
    elapsed = time.monotonic() - t0
    assert results == ["1", "2", "3", "4", "5"]
    # Batch (1,2) + sequential (3) + batch (4,5) = ~0.15s instead of 5 * 0.05s = 0.25s
    assert elapsed < 0.23
    assert events.index("start:2") < events.index("end:1")
    assert events.index("end:2") < events.index("start:3")
    assert events.index("end:3") < events.index("start:4")
    assert events.index("start:5") < events.index("end:4")


async def test_planner_coder_tester_concurrent_multi_tool_turns(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    # Planner multi-tool turn including get_file_summary and search_code(directory=...)
    planner_llm = FakeLLMClient()
    planner_llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="p1", name="get_file_summary", arguments={"file_path": "a.py"}),
                ToolCall(
                    id="p2",
                    name="search_code",
                    arguments={"query": "beta", "directory": "."},
                ),
            ],
        )
    )
    planner_llm.enqueue_text(
        json.dumps(
            {
                "summary": "Done",
                "target_files": ["a.py"],
                "tasks": [{"step": 1, "description": "Update a", "target_file": "a.py", "action": "modify"}],
                "acceptance_criteria": ["alpha works"],
                "has_open_questions": False,
                "open_questions": [],
                "dependencies": [],
                "content": "# Plan\nUpdate a.py",
            }
        )
    )
    planner = PlannerAgent(planner_llm, tmp_path, model="fake/planner")
    spec = await planner.run(
        PlannerInput(task_id="t1", prompt="Update")
    )
    assert spec.target_files == ["a.py"]

    # Coder multi-tool turn including get_file_summary
    coder_llm = FakeLLMClient()
    coder_llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="c1", name="get_file_summary", arguments={"file_path": "a.py"}),
                ToolCall(id="c2", name="read_file_range", arguments={"file_path": "b.py"}),
            ],
        )
    )
    coder_llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "summary": "Checked files",
                "deviations": [],
                "known_limitations": [],
                "test_attention": [],
                "dependency_changes": [],
                "content": "# Changes\nChecked",
            }
        )
    )
    class PassingSandbox(FakeSandboxRuntime):
        async def exec_command(
            self,
            cmd: list[str],
            timeout_seconds: float = 120.0,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            return ExecResult(
                exit_code=0,
                stdout="1 passed in 0.01s",
                stderr="",
                duration_seconds=0.01,
            )

    sandbox = PassingSandbox(SandboxConfig(task_id="t1", workspace_path=tmp_path))
    await sandbox.start()
    coder = CoderAgent(
        coder_llm,
        sandbox,
        FakeWorkspaceDiff(diff="--- a/a.py\n+++ b/a.py", changed_files=["a.py"]),
        tmp_path,
        model="fake/coder",
    )
    changes = await coder.run(CoderInput(task_id="t1", spec=spec))
    assert changes.status == "COMPLETED"

    # Tester multi-tool turn including get_file_summary, followed by run_test_command
    tester_llm = FakeLLMClient()
    tester_llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="t1", name="get_file_summary", arguments={"file_path": "a.py"}),
                ToolCall(id="t2", name="list_files", arguments={"directory": "."}),
            ],
        )
    )
    tester_llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="t3", name="run_test_command", arguments={"command": ["pytest"]}),
            ],
        )
    )
    tester_llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "passed": True,
                "tests_run": 1,
                "tests_failed": 0,
                "summary": "Passed",
                "content": "# Tests\nPassed",
            }
        )
    )
    tester = TesterAgent(tester_llm, sandbox, tmp_path, model="fake/tester")
    results = await tester.run(TesterInput(task_id="t1", spec=spec, changes=changes))
    assert results.passed is True


async def test_reviewer_agent_uses_read_only_tools_and_blocks_mutations(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    spec = PlanSpec(
        task_id="task-r1",
        summary="Greet",
        target_files=["app.py"],
        tasks=[TaskItem(step=1, description="Add greet", target_file="app.py", action="modify")],
        acceptance_criteria=["greet returns hi"],
        content="# Plan",
    )
    changes = CodeChanges(
        task_id="task-r1",
        status="COMPLETED",
        summary="Added greet",
        modified_files=["app.py"],
        diff="--- a/app.py\n+++ b/app.py",
        content="# Changes",
    )
    results = TestResults(
        task_id="task-r1",
        passed=True,
        exit_code=0,
        tests_run=1,
        tests_failed=0,
        content="# Tests",
    )

    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="r1", name="get_file_summary", arguments={"file_path": "app.py"}),
                ToolCall(id="r2", name="edit_file", arguments={"file_path": "app.py"}),
            ],
        )
    )
    llm.enqueue_text(
        json.dumps(
            {
                "verdict": "APPROVED",
                "summary": "Verified app.py",
                "blocking_issues": [],
                "content": "# Review\nLooks good.",
            }
        )
    )

    reviewer = ReviewerAgent(llm, model="fake/reviewer", workspace_root=tmp_path)
    verdict = await reviewer.run(
        ReviewerInput(task_id="task-r1", spec=spec, changes=changes, test_results=results)
    )
    assert verdict.verdict == "APPROVED"
    # Verify tools were passed to the LLM and tool results were sent back
    assert llm.requests[0].tools == SHARED_READ_TOOL_DEFINITIONS
    tool_msgs = [m for m in llm.requests[1].messages if m.role.value == "tool"]
    assert len(tool_msgs) == 2
    assert "def greet" in tool_msgs[0].content
    assert "not allowed for ReviewerAgent" in tool_msgs[1].content


async def test_list_installed_packages_sandbox_and_local(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["fastapi>=0.115.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text('{"dependencies": {"express": "^4.18.0"}}', encoding="utf-8")

    # Local (Planner) mode without .venv/node_modules
    local_raw = await list_installed_packages(tmp_path, sandbox=None)
    local_data = json.loads(local_raw)
    assert "fastapi" in local_data["declared"]
    assert local_data["python"]["available"] is False
    assert local_data["node"]["available"] is False

    # Sandbox (Tester) mode
    class PackageSandbox(FakeSandboxRuntime):
        async def exec_command(
            self,
            cmd: list[str],
            timeout_seconds: float = 120.0,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            if "pip" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout=json.dumps([{"name": "fastapi", "version": "0.115.0"}]),
                    stderr="",
                    duration_seconds=0.1,
                )
            if "npm" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout=json.dumps({"dependencies": {"express": {"version": "4.18.2"}}}),
                    stderr="",
                    duration_seconds=0.1,
                )
            return ExecResult(exit_code=1, stdout="", stderr="unknown", duration_seconds=0.0)

    sb = PackageSandbox(SandboxConfig(task_id="pkg", workspace_path=tmp_path))
    sb_raw = await list_installed_packages(tmp_path, sandbox=sb)
    sb_data = json.loads(sb_raw)
    assert sb_data["python"]["available"] is True
    assert sb_data["python"]["packages"] == [{"name": "fastapi", "version": "0.115.0"}]
    assert sb_data["node"]["available"] is True
    assert sb_data["node"]["packages"] == [{"name": "express", "version": "4.18.2"}]


async def test_run_http_probe_validation_and_execution(tmp_path: Path) -> None:
    class ProbeSandbox(FakeSandboxRuntime):
        def __init__(self, config: SandboxConfig) -> None:
            super().__init__(config)
            self.last_cmd: list[str] = []

        async def exec_command(
            self,
            cmd: list[str],
            timeout_seconds: float = 120.0,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            self.last_cmd = cmd
            return ExecResult(
                exit_code=0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "status_code": 200,
                        "response_body": '{"status":"ok"}',
                        "error": "",
                        "server_stdout": "",
                        "server_stderr": "",
                    }
                ),
                stderr="",
                duration_seconds=0.2,
            )

    sb = ProbeSandbox(SandboxConfig(task_id="probe", workspace_path=tmp_path))
    bad = await run_http_probe(sb, ["sh", "-c", "python -m http.server"], 8000)
    assert bad.ok is False and "PermissionDenied" in bad.output

    bad_port = await run_http_probe(sb, ["python3", "-m", "http.server"], 99999)
    assert bad_port.ok is False and "Invalid port" in bad_port.output

    ok = await run_http_probe(sb, ["uvicorn", "app:app", "--port", "8000"], 8000, path="/health")
    assert ok.ok is True
    assert ok.status_code == 200
    assert "Status: 200" in ok.output
    assert '{"status":"ok"}' in ok.output
    assert sb.last_cmd[:2] == ["python3", "-c"]


async def test_token_budget_guard_and_budgeted_client() -> None:
    guard = TokenBudgetGuard(max_tokens=100, max_llm_calls=3)
    inner = FakeLLMClient()
    inner.enqueue(
        LLMResponse(
            content="ok",
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        )
    )
    inner.enqueue(
        LLMResponse(
            content="ok2",
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
        )
    )
    client = BudgetedLLMClient(inner, guard)

    async with agent_scope("coder", "task-budget", 1):
        guard.check("task-budget")
        await client.complete(LLMRequest(model="m", messages=[Message(role=Role.USER, content="hi")]))
        assert guard.get_usage("task-budget").total_tokens == 60
        guard.check("task-budget")
        await client.complete(LLMRequest(model="m", messages=[Message(role=Role.USER, content="hi")]))
        assert guard.get_usage("task-budget").total_tokens == 110
        with pytest.raises(BudgetExceededError, match="token budget"):
            guard.check("task-budget")


async def test_cli_wires_budget_guard_tuned_max_turns_and_reviewer_workspace(
    tmp_path: Path,
) -> None:
    import argparse

    args = argparse.Namespace(
        repo=str(tmp_path),
        output=str(tmp_path / "reports"),
        plan=None,
        planner=None,
        image="python:3.12-slim",
        stage_timeout=60,
        request="Test",
        base_ref="HEAD",
    )
    with patch("oswald.cli.__main__.Orchestrator") as pipeline:
        pipeline.return_value.run = AsyncMock(
            return_value=AsyncMock(
                status="SUCCEEDED",
                model_dump_json=lambda indent=2: '{"status":"SUCCEEDED"}',
            )
        )
        await cli_run(args)

    factory = pipeline.call_args.args[3]
    runtime = FakeSandboxRuntime(SandboxConfig(task_id="cli", workspace_path=tmp_path))
    agents: Any = factory(tmp_path, runtime, FakeWorkspaceDiff())

    assert isinstance(agents.coder.budget_guard, TokenBudgetGuard)
    assert agents.coder.budget_guard is agents.tester.budget_guard
    assert agents.coder.budget_guard is agents.reviewer.budget_guard
    assert agents.coder.budget_guard is agents.planner.agent.budget_guard
    assert agents.coder.max_turns == 25
    assert agents.tester.max_turns == 35
    assert agents.planner.agent.max_turns == 15
    assert agents.reviewer.max_turns == 10
    assert agents.reviewer.workspace_root == tmp_path
