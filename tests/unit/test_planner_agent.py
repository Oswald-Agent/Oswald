"""Unit tests for PlannerAgent execution loop, PlanSpec generation, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oswald.core.agents.coder import CoderAgent, CoderInput, InMemoryEventSink
from oswald.core.agents.planner import PlannerAgent, PlannerInput
from oswald.core.artifacts.models import PlanSpec
from oswald.core.codeindex.indexer import CodeIndexer, compute_sha256
from oswald.core.codeindex.storage import SQLiteSymbolIndex
from oswald.core.codeindex.types import FileRecord, Symbol, SymbolKind
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import (
    LLMResponse,
    StopReason,
    TokenUsage,
    ToolCall,
)
from oswald.core.sandbox import SandboxConfig
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.tools.coder.read import MAX_TOOL_OUTPUT_BYTES
from oswald.core.vcs.workspace import FakeWorkspaceDiff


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
async def test_planner_keeps_check_only_steps_out_of_edit_scope(workspace: Path) -> None:
    llm = FakeLLMClient()
    llm.enqueue_text(
        json.dumps(
            {
                "summary": "Discover the existing tests",
                "content": "# Test discovery",
                "tasks": [{"action": "check", "description": "Discover tests"}],
            }
        )
    )
    spec = await PlannerAgent(llm=llm, workspace_root=workspace).run(
        PlannerInput(task_id="test-discovery", prompt="Discover tests")
    )

    assert not spec.has_open_questions
    assert spec.target_files == []
    assert len(spec.tasks) == 1
    assert spec.tasks[0].action == "check"
    assert spec.tasks[0].target_file is None


@pytest.mark.asyncio
async def test_planner_passes_declared_edits_to_coder(workspace: Path) -> None:
    edits = {"create": "new.py", "modify": "main.py", "delete": "old.py"}
    llm = FakeLLMClient()
    llm.enqueue_text(
        json.dumps(
            {
                "summary": "Update the application",
                "content": "# Update",
                "target_files": ["main.py"],
                "tasks": [
                    {"action": "check", "target_file": None, "description": "Discover tests"},
                    *({"action": action, "target_file": path} for action, path in edits.items()),
                ],
            }
        )
    )
    spec = await PlannerAgent(llm=llm, workspace_root=workspace).run(
        PlannerInput(task_id="update-app", prompt="Update the application")
    )

    assert not spec.has_open_questions
    assert spec.target_files == ["main.py", "new.py", "old.py"]
    coder = CoderAgent(
        llm=llm,
        sandbox=FakeSandboxRuntime(SandboxConfig(task_id=spec.task_id, workspace_path=workspace)),
        workspace_diff=FakeWorkspaceDiff(),
        workspace_root=workspace,
    )
    prompt = coder._build_initial_messages(CoderInput(task_id=spec.task_id, spec=spec))[1].content
    assert (
        f"## Authorized Target Files (Strict Whitelist)\n{json.dumps(spec.target_files, indent=2)}"
        in prompt
    )
    assert "[CHECK] Discover tests" in prompt
    for action, path in edits.items():
        assert f"[{action.upper()}] `{path}`" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"tasks": [{"action": "modify", "target_file": None}]},
        {"tasks": [{"action": "rename", "target_file": "main.py"}]},
        {"tasks": [{"target_file": "main.py"}]},
        {"tasks": [{"action": "check", "target_file": "tests/test_main.py"}]},
        {"tasks": [{"action": "create", "target_file": " "}]},
        {"tasks": [{"action": "delete", "target_file": "../main.py"}]},
        {"target_files": [None]},
        {"target_files": "main.py"},
    ],
)
async def test_planner_invalid_file_scope_requires_clarification(
    workspace: Path, invalid_fields: dict[str, object]
) -> None:
    llm = FakeLLMClient()
    llm.enqueue_text(json.dumps({"summary": "Update", "content": "# Update", **invalid_fields}))
    spec = await PlannerAgent(llm=llm, workspace_root=workspace, max_turns=1).run(
        PlannerInput(task_id="invalid-scope", prompt="Update the application")
    )

    assert spec.has_open_questions
    assert spec.target_files == []
    assert spec.tasks == []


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


@pytest.mark.parametrize(
    ("file_count", "symbols_per_file", "truncated"),
    [(1, 2, False), (1, 300, True), (25, 12, True)],
    ids=["small", "one-oversized-file", "many-files"],
)
async def test_planner_adapter_bounds_initial_outline_and_keeps_symbol_reads(
    tmp_path: Path, file_count: int, symbols_per_file: int, truncated: bool
) -> None:
    from oswald.core.orchestrator.pipeline import PlannerInput as OrchestratorPlannerInput
    from oswald.core.orchestrator.planner import PlannerAdapter

    store = SQLiteSymbolIndex(tmp_path / "index.db")
    indexer = CodeIndexer(tmp_path, store=store)
    for file_number in range(file_count):
        names = [f"indexed_{number:03d}" for number in range(symbols_per_file)]
        if file_number == file_count - 1:
            names.append("tail_definition")

        file_path = f"module_{file_number:02d}.py"
        source = "".join(f"def {name}():\n    return 'still accessible'\n\n" for name in names)
        (tmp_path / file_path).write_text(source, encoding="utf-8")
        store.index_file(
            FileRecord(path=file_path, content_hash=compute_sha256(source), last_indexed_at=""),
            [
                Symbol(
                    name=name,
                    qualified_name=name,
                    kind=SymbolKind.FUNCTION,
                    signature=f"def {name}()",
                    docstring_first_line="Résumé de la fonction.",
                    start_line=3 * position + 1,
                    end_line=3 * position + 2,
                    file_path=file_path,
                )
                for position, name in enumerate(names)
            ],
        )

    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="read", name="read_symbol", arguments={"symbol_name": "tail_definition"}
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue_text(json.dumps({"summary": "Inspect an indexed function", "content": "Read it."}))
    adapter = PlannerAdapter(PlannerAgent(llm=llm, workspace_root=tmp_path, indexer=indexer))
    await adapter.run(
        OrchestratorPlannerInput(
            task_id="t-outline-budget",
            request="Inspect an indexed function",
            workspace_root=tmp_path,
            base_commit="abc123",
        )
    )

    first_prompt = llm.requests[0].messages[1].content
    outline = first_prompt.split("## Workspace Skeleton\n```\n", 1)[1].split("\n```", 1)[0]
    assert len(outline.encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES
    assert "def indexed_000" in outline
    assert ("remaining outline omitted" in outline) == truncated
    if truncated:
        assert "def tail_definition" not in outline
    else:
        assert outline == indexer.get_skeleton()
    assert any(
        message.tool_call_id == "read" and "Signature: def tail_definition()" in message.content
        for message in llm.requests[1].messages
    )
