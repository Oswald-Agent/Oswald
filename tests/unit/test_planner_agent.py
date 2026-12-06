"""Unit tests for PlannerAgent execution loop, PlanSpec generation, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oswald.core.agents.coder import InMemoryEventSink
from oswald.core.agents.planner import PlannerAgent, PlannerInput
from oswald.core.artifacts.models import PlanSpec
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import (
    LLMResponse,
    StopReason,
    TokenUsage,
    ToolCall,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "main.py").write_text("def run():\n    pass\n", encoding="utf-8")
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    return ws


@pytest.mark.asyncio
async def test_planner_agent_happy_path(workspace: Path) -> None:
    """Planner receives task, executes read-only tool, and returns valid PlanSpec."""
    fake_plan = {
        "summary": "Add greet function to main.py",
        "target_files": ["main.py"],
        "tasks": [
            {
                "step": 1,
                "description": "Implement greet function",
                "target_file": "main.py",
                "action": "modify",
                "details": "Add greet(name: str) -> str",
            }
        ],
        "acceptance_criteria": ["greet('world') returns 'Hello world'"],
        "has_open_questions": False,
        "open_questions": [],
        "content": "# Specification for Greet Function\n\nImplement greet function in main.py.",
    }

    llm = FakeLLMClient()
    # Turn 1: Model asks to list files in workspace
    llm.enqueue(
        LLMResponse(
            content="Let me check files first.",
            tool_calls=[ToolCall(id="call_1", name="list_files", arguments={"directory": "."})],
            stop_reason=StopReason.TOOL_USE,
            usage=TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        )
    )
    # Turn 2: Model returns valid PlanSpec JSON block
    llm.enqueue(
        LLMResponse(
            content=f"```json\n{json.dumps(fake_plan, indent=2)}\n```",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=80, completion_tokens=80, total_tokens=160),
        )
    )

    sink = InMemoryEventSink()
    agent = PlannerAgent(llm=llm, workspace_root=workspace, event_sink=sink)

    inp = PlannerInput(task_id="task-001", prompt="Add a greeting function")
    spec = await agent.run(inp)

    assert isinstance(spec, PlanSpec)
    assert spec.task_id == "task-001"
    assert spec.summary == "Add greet function to main.py"
    assert spec.target_files == ["main.py"]
    assert len(spec.tasks) == 1
    assert spec.tasks[0].target_file == "main.py"
    assert spec.tasks[0].action == "modify"
    assert spec.has_open_questions is False
    assert spec.open_questions == []
    assert "Specification for Greet Function" in spec.content

    # Verify event telemetry
    event_types = [e.event_type for e in sink.events]
    assert "planner.started" in event_types
    assert "planner.tool_call" in event_types
    assert "planner.completed" in event_types


@pytest.mark.asyncio
async def test_planner_agent_requests_clarification(workspace: Path) -> None:
    """Planner detects ambiguous request and produces PlanSpec with has_open_questions=True."""
    clarification_plan = {
        "summary": "Implement payment gateway adapter (pending provider choice)",
        "target_files": ["src/payments.py"],
        "tasks": [],
        "acceptance_criteria": [],
        "has_open_questions": True,
        "open_questions": [
            "Which payment provider should be supported: Stripe, PayPal, or Square?",
            "What webhook secret management strategy should be used?",
        ],
        "content": "# Specification (Draft)\nRequires choice of payment provider.",
    }

    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content=f"```json\n{json.dumps(clarification_plan)}\n```",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=50, completion_tokens=40, total_tokens=90),
        )
    )

    sink = InMemoryEventSink()
    agent = PlannerAgent(llm=llm, workspace_root=workspace, event_sink=sink)

    inp = PlannerInput(task_id="task-002", prompt="Add payment gateway")
    spec = await agent.run(inp)

    assert spec.has_open_questions is True
    assert len(spec.open_questions) == 2
    assert "Stripe, PayPal, or Square" in spec.open_questions[0]


@pytest.mark.asyncio
async def test_planner_agent_recovers_from_invalid_json(workspace: Path) -> None:
    """Planner retries when receiving non-JSON output and recovers on second turn."""
    valid_plan = {
        "summary": "Fix bug in calculation",
        "target_files": ["calc.py"],
        "tasks": [
            {
                "step": 1,
                "description": "Fix zero division",
                "target_file": "calc.py",
                "action": "modify",
            }
        ],
        "acceptance_criteria": ["Division by zero raises ZeroDivisionError"],
        "has_open_questions": False,
        "open_questions": [],
        "content": "# Fix spec\nHandle division by zero cleanly.",
    }

    llm = FakeLLMClient()
    # Turn 1: Invalid text without JSON
    llm.enqueue(
        LLMResponse(
            content="I think we should fix calc.py by modifying lines 10-15.",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        )
    )
    # Turn 2: Recovered with valid JSON after prompt retry
    llm.enqueue(
        LLMResponse(
            content=f"```json\n{json.dumps(valid_plan)}\n```",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=80, completion_tokens=60, total_tokens=140),
        )
    )

    agent = PlannerAgent(llm=llm, workspace_root=workspace, max_schema_retries=2)

    spec = await agent.run(PlannerInput(task_id="task-003", prompt="Fix division bug"))
    assert spec.summary == "Fix bug in calculation"
    assert spec.target_files == ["calc.py"]
    assert spec.tasks[0].step == 1


@pytest.mark.asyncio
async def test_planner_agent_fallback_on_unrecoverable_response(workspace: Path) -> None:
    """Planner emits fallback PlanSpec with has_open_questions=True if model repeatedly fails JSON."""
    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content="I cannot provide JSON.",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
        )
    )
    llm.enqueue(
        LLMResponse(
            content="Still cannot provide JSON.",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
        )
    )

    agent = PlannerAgent(llm=llm, workspace_root=workspace, max_schema_retries=1)

    spec = await agent.run(PlannerInput(task_id="task-004", prompt="Unclear task"))
    assert spec.has_open_questions is True
    assert len(spec.open_questions) > 0
    assert "task-004" in spec.content


@pytest.mark.asyncio
@pytest.mark.parametrize("max_turns", [1, 15])
async def test_planner_reserves_final_turn_for_empty_workspace_plan(
    tmp_path: Path, max_turns: int
) -> None:
    """Repeated inspection must leave a tool-free request to produce the plan."""
    (tmp_path / ".git").write_text("gitdir: /source/.git/worktrees/task\n", encoding="utf-8")
    llm = FakeLLMClient()
    for turn in range(1, max_turns):
        llm.enqueue(
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"call-{turn}", name="list_files", arguments={"directory": "."})
                ],
                stop_reason=StopReason.TOOL_USE,
            )
        )
    llm.enqueue_text(
        json.dumps(
            {
                "summary": "Create a ToDo app",
                "target_files": ["index.html"],
                "tasks": [
                    {
                        "step": 1,
                        "description": "Create the interactive app",
                        "target_file": "index.html",
                        "action": "create",
                    }
                ],
                "acceptance_criteria": ["Users can add and complete tasks"],
                "has_open_questions": False,
                "open_questions": [],
                "content": "# ToDo app\nCreate a browser application in the empty repository.",
            }
        )
    )

    spec = await PlannerAgent(llm=llm, workspace_root=tmp_path, max_turns=max_turns).run(
        PlannerInput(task_id="empty-worktree", prompt="Create a ToDo app")
    )

    assert not spec.has_open_questions
    assert spec.tasks[0].action == "create"
    assert llm.call_count == max_turns
    assert llm.requests[-1].tools == []
    assert "No tools are available" in llm.requests[-1].messages[-1].content
    assert "All tool paths are relative" in llm.requests[0].messages[1].content
    tool_results = [m for m in llm.requests[-1].messages if m.role == "tool"]
    assert len(tool_results) == max_turns - 1
    assert all(
        m.content == "No files found." or m.content.startswith("[Historical list_files output")
        for m in tool_results
    )
    if max_turns > 1:
        assert tool_results[-1].content == "No files found."


@pytest.mark.asyncio
async def test_planner_reports_turn_exhaustion_when_provider_ignores_finalization(
    workspace: Path,
) -> None:
    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            tool_calls=[
                ToolCall(id="unexpected-tool", name="list_files", arguments={"directory": "."})
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    sink = InMemoryEventSink()
    spec = await PlannerAgent(llm=llm, workspace_root=workspace, max_turns=1, event_sink=sink).run(
        PlannerInput(task_id="turn-limit", prompt="Create a ToDo app")
    )

    assert spec.has_open_questions
    assert "turn limit" in spec.open_questions[0]
    assert llm.call_count == 1
    assert not any(e.event_type == "planner.tool_call" for e in sink.events)


@pytest.mark.asyncio
async def test_planner_parses_dependencies_from_draft(workspace: Path) -> None:
    """PlannerAgent._build_planspec extracts valid DependencySpec entries from draft."""
    fake_plan = {
        "summary": "Build Flask API",
        "target_files": ["app.py"],
        "tasks": [
            {
                "step": 1,
                "description": "Create Flask app",
                "target_file": "app.py",
                "action": "create",
            }
        ],
        "dependencies": [
            {"ecosystem": "Python", "package": "flask", "version": "3.0.0"},
            {"ecosystem": "node", "package": "vitest", "version": ""},
            {"ecosystem": "", "package": "ignored"},
            "invalid-entry",
        ],
        "acceptance_criteria": ["GET / returns 200"],
        "has_open_questions": False,
        "open_questions": [],
        "content": "# Flask API",
    }

    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content=f"```json\n{json.dumps(fake_plan)}\n```",
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
        )
    )
    agent = PlannerAgent(llm=llm, workspace_root=workspace)
    spec = await agent.run(PlannerInput(task_id="task-deps", prompt="Build Flask API"))

    assert len(spec.dependencies) == 2
    assert spec.dependencies[0].ecosystem == "python"
    assert spec.dependencies[0].package == "flask"
    assert spec.dependencies[0].version == "3.0.0"
    assert spec.dependencies[1].ecosystem == "node"
    assert spec.dependencies[1].package == "vitest"
    assert spec.dependencies[1].version is None


@pytest.mark.asyncio
async def test_planner_adapter_populates_skeleton_and_empty_state(tmp_path: Path) -> None:
    """PlannerAdapter pre-populates skeleton for populated and empty workspaces."""
    from oswald.core.orchestrator.pipeline import PlannerInput as OrchestratorPlannerInput
    from oswald.core.orchestrator.planner import PlannerAdapter

    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    (empty_ws / ".git").mkdir()

    llm_empty = FakeLLMClient()
    llm_empty.enqueue(
        LLMResponse(
            content=json.dumps(
                {
                    "summary": "Init app",
                    "target_files": ["main.py"],
                    "tasks": [],
                    "acceptance_criteria": [],
                    "has_open_questions": False,
                    "open_questions": [],
                    "content": "# Init",
                }
            ),
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
        )
    )
    adapter_empty = PlannerAdapter(PlannerAgent(llm=llm_empty, workspace_root=empty_ws))
    await adapter_empty.run(
        OrchestratorPlannerInput(
            task_id="t-empty",
            request="Build app",
            workspace_root=empty_ws,
            base_commit="abc123",
        )
    )
    assert "Workspace is empty (0 files)." in llm_empty.requests[0].messages[1].content

    pop_ws = tmp_path / "pop_ws"
    pop_ws.mkdir()
    (pop_ws / "hello.py").write_text(
        "def greet(name: str) -> str:\n    return name\n", encoding="utf-8"
    )

    llm_pop = FakeLLMClient()
    llm_pop.enqueue(
        LLMResponse(
            content=json.dumps(
                {
                    "summary": "Update greet",
                    "target_files": ["hello.py"],
                    "tasks": [],
                    "acceptance_criteria": [],
                    "has_open_questions": False,
                    "open_questions": [],
                    "content": "# Update",
                }
            ),
            tool_calls=[],
            stop_reason=StopReason.END_TURN,
        )
    )
    adapter_pop = PlannerAdapter(PlannerAgent(llm=llm_pop, workspace_root=pop_ws))
    await adapter_pop.run(
        OrchestratorPlannerInput(
            task_id="t-pop",
            request="Update greet",
            workspace_root=pop_ws,
            base_commit="abc123",
        )
    )
    user_msg = llm_pop.requests[0].messages[1].content
    assert "hello.py" in user_msg
    assert "def greet" in user_msg


def _make_agent(workspace: Path) -> PlannerAgent:
    return PlannerAgent(llm=FakeLLMClient(), workspace_root=workspace)


def test_build_planspec_check_only_step_grants_no_editable_target(workspace: Path) -> None:
    """A check-only step adds no editable target (issue #99)."""
    agent = _make_agent(workspace)
    draft = {
        "summary": "Fix bug and check tests",
        "target_files": ["calc.py"],
        "tasks": [
            {
                "step": 1,
                "description": "Fix zero division",
                "target_file": "calc.py",
                "action": "modify",
            },
            {
                "step": 2,
                "description": "Discover existing tests",
                "target_file": None,
                "action": "run_tests",
            },
        ],
        "content": "# Fix\nAlso discover the existing tests.",
    }

    spec = agent._build_planspec("task-check", draft)

    assert [t.step for t in spec.tasks] == [1]
    assert spec.target_files == ["calc.py"]
    assert "None" not in spec.target_files


def test_build_planspec_null_target_with_edit_action_raises(workspace: Path) -> None:
    """A declared edit with a JSON null target is a validation error, not a "None" file."""
    agent = _make_agent(workspace)
    draft = {
        "summary": "Fix bug",
        "target_files": [],
        "tasks": [
            {
                "step": 1,
                "description": "Fix zero division",
                "target_file": None,
                "action": "modify",
            },
        ],
        "content": "# Fix",
    }

    with pytest.raises(ValueError, match="without a valid target_file"):
        agent._build_planspec("task-null", draft)


def test_build_planspec_stringified_none_target_raises(workspace: Path) -> None:
    """A target literally named None is rejected instead of entering the whitelist."""
    agent = _make_agent(workspace)
    draft = {
        "summary": "Fix bug",
        "target_files": [],
        "tasks": [
            {
                "step": 1,
                "description": "Fix zero division",
                "target_file": "None",
                "action": "modify",
            },
        ],
        "content": "# Fix",
    }

    with pytest.raises(ValueError, match="without a valid target_file"):
        agent._build_planspec("task-none-literal", draft)


def test_build_planspec_unknown_action_with_target_raises(workspace: Path) -> None:
    """A task naming a file with an unknown action cannot widen the allowlist."""
    agent = _make_agent(workspace)
    draft = {
        "summary": "Fix bug",
        "target_files": [],
        "tasks": [
            {"step": 1, "description": "Run the suite", "target_file": "tests/", "action": "run"},
        ],
        "content": "# Fix",
    }

    with pytest.raises(ValueError, match="unknown action"):
        agent._build_planspec("task-unknown-action", draft)


def test_build_planspec_keeps_valid_edit_actions_with_intended_scope(workspace: Path) -> None:
    """Valid create, modify, and delete tasks still reach Coder with their targets."""
    agent = _make_agent(workspace)
    draft = {
        "summary": "Refactor calc",
        "target_files": ["calc.py"],
        "tasks": [
            {
                "step": 1,
                "description": "Create helper",
                "target_file": "helpers.py",
                "action": "create",
            },
            {"step": 2, "description": "Modify calc", "target_file": "calc.py", "action": "MODIFY"},
            {
                "step": 3,
                "description": "Delete legacy",
                "target_file": "legacy.py",
                "action": "delete",
            },
        ],
        "content": "# Refactor",
    }

    spec = agent._build_planspec("task-valid", draft)

    assert [t.action for t in spec.tasks] == ["create", "modify", "delete"]
    assert spec.target_files == ["calc.py", "helpers.py", "legacy.py"]
    assert spec.tasks[0].target_file == "helpers.py"
