"""Unit tests for conversation history compaction and lean markdown context digests."""

from pathlib import Path

from oswald.core.agents.coder import CoderAgent, CoderInput
from oswald.core.agents.compaction import compact_tool_history
from oswald.core.agents.tester import TesterAgent, TesterInput
from oswald.core.artifacts.models import CodeChanges, PlanSpec, TaskItem
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import Message, Role, ToolCall
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig
from oswald.core.vcs.workspace import FakeWorkspaceDiff


def test_compact_tool_history_tombstones_older_than_three_turns() -> None:
    """Verify file-read tool outputs older than 3 turns are replaced with 1-line tombstones."""
    messages = [
        Message(role=Role.USER, content="Initial instruction"),
        Message(
            role=Role.TOOL, content="Line 1\nLine 2\nLine 3\nLine 4\n", tool_call_id="call-turn-1"
        ),
        Message(role=Role.TOOL, content="Turn 2 content\nline b", tool_call_id="call-turn-2"),
        Message(role=Role.TOOL, content="Turn 3 content\nline c", tool_call_id="call-turn-3"),
        Message(role=Role.TOOL, content="Turn 4 edit done", tool_call_id="call-turn-4-edit"),
    ]
    tool_call_turns = {
        "call-turn-1": (1, "read_file_range", "src/module.py"),
        "call-turn-2": (2, "search_code", "some_func"),
        "call-turn-3": (3, "list_files", "src"),
        "call-turn-4-edit": (1, "edit_file", "src/module.py"),
    }

    # At turn 3: turn 1 is 2 turns old (3 - 1 = 2 < 3) -> not tombstoned yet
    compacted_turn3 = compact_tool_history(messages, tool_call_turns, current_turn=3)
    assert "Line 1" in compacted_turn3[1].content
    assert "Historical" not in compacted_turn3[1].content

    # At turn 4: turn 1 is 3 turns old (4 - 1 = 3 >= 3) -> tombstoned!
    compacted_turn4 = compact_tool_history(messages, tool_call_turns, current_turn=4)
    tombstoned_msg = compacted_turn4[1]
    assert (
        "[Historical read_file_range output for 'src/module.py' (4 lines) tombstoned to conserve context]"
        in tombstoned_msg.content
    )
    assert "Line 1" not in tombstoned_msg.content

    # Turn 2 is 2 turns old (4 - 2 = 2 < 3) -> retained
    assert "Turn 2 content" in compacted_turn4[2].content

    # Turn 3 is 1 turn old (4 - 3 = 1 < 3) -> retained
    assert "Turn 3 content" in compacted_turn4[3].content

    # Non-file-read tool (edit_file) from turn 1 -> NEVER tombstoned
    assert compacted_turn4[4].content == "Turn 4 edit done"

    # At turn 5: turn 2 is now 3 turns old (5 - 2 = 3 >= 3) -> tombstoned!
    compacted_turn5 = compact_tool_history(compacted_turn4, tool_call_turns, current_turn=5)
    assert "[Historical search_code output for 'some_func'" in compacted_turn5[2].content
    assert "Turn 2 content" not in compacted_turn5[2].content


def test_compaction_multi_turn_reading_and_rereading_cycles() -> None:
    """Verify compaction across 15+ turns with multiple cycles of reading and re-reading the same path."""
    messages: list[Message] = [Message(role=Role.USER, content="Start")]
    tool_turns: dict[str, tuple[int, str, str]] = {}

    for turn in range(1, 17):
        messages = compact_tool_history(messages, tool_turns, current_turn=turn)
        if turn == 1:
            call_id = f"c-{turn}"
            messages.append(
                Message(role=Role.TOOL, content="initial app code\nline2", tool_call_id=call_id)
            )
            tool_turns[call_id] = (turn, "read_file_range", "app.py")
        elif turn == 3:
            call_id = f"c-{turn}"
            messages.append(
                Message(role=Role.TOOL, content="second app read\nline2", tool_call_id=call_id)
            )
            tool_turns[call_id] = (turn, "read_file_range", "app.py")
        elif turn == 10:
            call_id = f"c-{turn}"
            messages.append(
                Message(role=Role.TOOL, content="tenth turn read\nline2", tool_call_id=call_id)
            )
            tool_turns[call_id] = (turn, "read_file_range", "app.py")
        elif turn == 16:
            call_id = f"c-{turn}"
            messages.append(
                Message(role=Role.TOOL, content="fresh turn 16 read", tool_call_id=call_id)
            )
            tool_turns[call_id] = (turn, "read_file_range", "app.py")

    t1_msg = next(m for m in messages if m.tool_call_id == "c-1")
    assert "[Historical read_file_range output for 'app.py'" in t1_msg.content

    t3_msg = next(m for m in messages if m.tool_call_id == "c-3")
    assert "[Historical read_file_range output for 'app.py'" in t3_msg.content

    t10_msg = next(m for m in messages if m.tool_call_id == "c-10")
    assert "[Historical read_file_range output for 'app.py'" in t10_msg.content

    t16_msg = next(m for m in messages if m.tool_call_id == "c-16")
    assert t16_msg.content == "fresh turn 16 read"
    assert "Historical" not in t16_msg.content


def test_coder_initial_messages_passes_lean_digest(tmp_path: Path) -> None:
    """Verify CoderAgent omits redundant full specification markdown when tasks are present."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")

    spec = PlanSpec(
        task_id="t-digest",
        summary="Update app module",
        target_files=["app.py"],
        tasks=[
            TaskItem(
                step=1,
                description="Modify app.py",
                target_file="app.py",
                action="modify",
            )
        ],
        acceptance_criteria=["Criterion 1: x is 2"],
        content="# Full Specification\nThis is a long redundant markdown specification document.",
    )

    agent = CoderAgent(
        llm=FakeLLMClient(),
        sandbox=FakeSandboxRuntime(SandboxConfig(task_id="t-digest", workspace_path=workspace)),
        workspace_diff=FakeWorkspaceDiff(),
        workspace_root=workspace,
    )

    messages = agent._build_initial_messages(CoderInput(task_id="t-digest", spec=spec))
    user_prompt = messages[1].content

    # Structured digest elements must be present
    assert "## Summary\nUpdate app module" in user_prompt
    assert "1. [MODIFY] `app.py`: Modify app.py" in user_prompt
    assert "- Criterion 1: x is 2" in user_prompt

    # Redundant full spec dump must be excluded to conserve tokens
    assert "## Full Specification (spec.md)" not in user_prompt
    assert "This is a long redundant markdown specification document." not in user_prompt


def test_tester_initial_messages_passes_lean_digest(tmp_path: Path) -> None:
    """Verify TesterAgent omits redundant full specification markdown when criteria are present."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    spec = PlanSpec(
        task_id="t-digest-tester",
        summary="Verification of app",
        target_files=["app.py"],
        acceptance_criteria=["Criterion A: test passes"],
        content="# Full Spec\nRedundant spec markdown text.",
    )
    changes = CodeChanges(
        task_id="t-digest-tester",
        summary="Changed app.py",
        content="Subjective commentary",
        modified_files=["app.py"],
        diff="--- a/app.py\n+++ b/app.py\n",
        test_attention=["Check behavior"],
    )

    agent = TesterAgent(
        llm=FakeLLMClient(),
        sandbox=FakeSandboxRuntime(
            SandboxConfig(task_id="t-digest-tester", workspace_path=workspace)
        ),
        workspace_root=workspace,
    )

    messages = agent._build_initial_messages(
        TesterInput(task_id="t-digest-tester", spec=spec, changes=changes)
    )
    user_prompt = messages[1].content

    # Structured digest elements must be present
    assert "## Specification Summary\nVerification of app" in user_prompt
    assert "## Acceptance Criteria\n- Criterion A: test passes" in user_prompt

    # Redundant full spec markdown dump must be excluded
    assert "## Specification Content (spec.md)" not in user_prompt
    assert "Redundant spec markdown text." not in user_prompt


def test_compact_command_outputs_preserves_exit_code_and_head_tail() -> None:
    """Verify run_test_command and run_diagnostic_command outputs compact with exit code + head/tail."""
    test_lines = ["Exit 1 (1.25s)", "collected 12 items", "running suite..."]
    test_lines.extend(f"noise line {i}" for i in range(1, 26))
    test_lines.extend(
        ["FAILED tests/test_app.py::test_calc - AssertionError", "1 failed, 11 passed"]
    )
    test_output = "\n".join(test_lines)

    diag_lines = ["Exit 0", "python 3.12.15", "env ok"]
    diag_lines.extend(f"pkg==1.0.{i}" for i in range(1, 20))
    diag_lines.append("done")
    diag_output = "\n".join(diag_lines)

    messages = [
        Message(role=Role.USER, content="Run tests"),
        Message(role=Role.TOOL, content=test_output, tool_call_id="call-test-1"),
        Message(role=Role.TOOL, content=diag_output, tool_call_id="call-diag-2"),
    ]
    tool_call_turns = {
        "call-test-1": (1, "run_test_command", ""),
        "call-diag-2": (2, "run_diagnostic_command", ""),
    }

    # Turn 3: neither is >= 3 turns old
    turn3 = compact_tool_history(messages, tool_call_turns, current_turn=3)
    assert turn3[1].content == test_output
    assert turn3[2].content == diag_output

    # Turn 4: call-test-1 (turn 1) is compacted; call-diag-2 (turn 2) is retained
    turn4 = compact_tool_history(turn3, tool_call_turns, current_turn=4)
    compacted_test = turn4[1].content
    assert compacted_test.startswith(
        "[Historical run_test_command output (exit 1, 30 lines) compacted]"
    )
    assert "Exit 1 (1.25s)" in compacted_test
    assert "... (17 lines omitted) ..." in compacted_test
    assert "FAILED tests/test_app.py::test_calc - AssertionError" in compacted_test
    assert "noise line 10" not in compacted_test
    assert turn4[2].content == diag_output

    # Turn 5: call-diag-2 is compacted; call-test-1 remains idempotent
    turn5 = compact_tool_history(turn4, tool_call_turns, current_turn=5)
    assert turn5[1].content == compacted_test
    compacted_diag = turn5[2].content
    assert compacted_diag.startswith(
        "[Historical run_diagnostic_command output (exit 0, 23 lines) compacted]"
    )
    assert "python 3.12.15" in compacted_diag
    assert "done" in compacted_diag
    assert "pkg==1.0.10" not in compacted_diag


def test_compact_static_check_and_declared_imports_and_long_single_line() -> None:
    """Verify run_static_check, check_declared_imports, and single-line blobs are compacted."""
    static_lines = ["Check: ruff_check | Passed: False (exit 1)", "src/a.py:1:1 F401 unused"]
    static_lines.extend(f"src/a.py:{i}:1 E501 line too long" for i in range(2, 25))
    static_lines.append("Found 24 errors.")
    static_output = "\n".join(static_lines)

    imports_output = "All imports verified against declared packages."
    huge_single_line = "Exit 2\n" + ("X" * 500)

    messages = [
        Message(role=Role.TOOL, content=static_output, tool_call_id="call-static"),
        Message(role=Role.TOOL, content=imports_output, tool_call_id="call-imports"),
        Message(role=Role.TOOL, content=huge_single_line, tool_call_id="call-blob"),
    ]
    tool_call_turns = {
        "call-static": (1, "run_static_check", ""),
        "call-imports": (1, "check_declared_imports", ""),
        "call-blob": (1, "run_diagnostic_command", ""),
    }

    compacted = compact_tool_history(messages, tool_call_turns, current_turn=4)
    assert compacted[0].content.startswith(
        "[Historical run_static_check output (exit 1, 26 lines) compacted]"
    )
    assert "Found 24 errors." in compacted[0].content
    assert "E501" in compacted[0].content
    assert compacted[1].content.startswith(
        "[Historical check_declared_imports output (1 lines) compacted]"
    )
    assert imports_output in compacted[1].content
    assert "... [truncated]" in compacted[2].content
    assert len(compacted[2].content) < len(huge_single_line)


def test_compact_assistant_write_tool_calls_new_str_payloads() -> None:
    """Verify large new_str payloads in edit_file/write_test_file assistant tool_calls are compacted."""
    large_code = "\n".join(f"def fn_{i}(): return {i}" for i in range(20))
    large_test = "\n".join(f"def test_{i}(): assert {i} == {i}" for i in range(15))
    small_edit = "x = 2"

    messages = [
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[
                ToolCall(
                    id="tc-edit-large",
                    name="edit_file",
                    arguments={"file_path": "src/app.py", "old_str": "", "new_str": large_code},
                ),
                ToolCall(
                    id="tc-edit-small",
                    name="edit_file",
                    arguments={
                        "file_path": "src/cfg.py",
                        "old_str": "x = 1",
                        "new_str": small_edit,
                    },
                ),
            ],
        ),
        Message(role=Role.TOOL, content="Edited src/app.py", tool_call_id="tc-edit-large"),
        Message(role=Role.TOOL, content="Edited src/cfg.py", tool_call_id="tc-edit-small"),
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[
                ToolCall(
                    id="tc-test-large",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_app.py",
                        "old_str": "",
                        "new_str": large_test,
                    },
                ),
            ],
        ),
        Message(role=Role.TOOL, content="Wrote tests/test_app.py", tool_call_id="tc-test-large"),
    ]
    tool_call_turns = {
        "tc-edit-large": (1, "edit_file", "src/app.py"),
        "tc-edit-small": (1, "edit_file", "src/cfg.py"),
        "tc-test-large": (2, "write_test_file", "tests/test_app.py"),
    }

    # Turn 4: turn 1 calls are >= 3 turns old; turn 2 call is still retained
    compacted_t4 = compact_tool_history(messages, tool_call_turns, current_turn=4)
    t4_edit_large = compacted_t4[0].tool_calls[0]
    t4_edit_small = compacted_t4[0].tool_calls[1]
    t4_test_large = compacted_t4[3].tool_calls[0]

    assert t4_edit_large.arguments["new_str"] == (
        f"[Historical edit_file new_str for 'src/app.py' (20 lines, {len(large_code)} chars) "
        "compacted to conserve context]"
    )
    assert t4_edit_large.arguments["file_path"] == "src/app.py"
    assert t4_edit_large.arguments["old_str"] == ""
    assert t4_edit_small.arguments["new_str"] == small_edit
    assert t4_test_large.arguments["new_str"] == large_test

    # Original messages must not be mutated
    assert messages[0].tool_calls[0].arguments["new_str"] == large_code

    # Turn 5: write_test_file is compacted, edit_file remains idempotent
    compacted_t5 = compact_tool_history(compacted_t4, tool_call_turns, current_turn=5)
    assert compacted_t5[0].tool_calls[0].arguments["new_str"] == t4_edit_large.arguments["new_str"]
    assert compacted_t5[3].tool_calls[0].arguments["new_str"] == (
        f"[Historical write_test_file new_str for 'tests/test_app.py' (15 lines, {len(large_test)} chars) "
        "compacted to conserve context]"
    )


def test_compact_tool_history_respects_context_window_budget() -> None:
    """When estimated tokens exceed context_window, compaction tightens retention and trims old turns."""
    big_output = "\n".join(f"line {i}: " + ("x" * 80) for i in range(60))
    messages = [
        Message(role=Role.SYSTEM, content="System instructions"),
        Message(role=Role.USER, content="Implement feature"),
        Message(
            role=Role.ASSISTANT,
            content="Reading file 1",
            tool_calls=[
                ToolCall(id="tc-1", name="read_file_range", arguments={"file_path": "a.py"})
            ],
        ),
        Message(role=Role.TOOL, content=big_output, tool_call_id="tc-1"),
        Message(
            role=Role.ASSISTANT,
            content="Reading file 2",
            tool_calls=[
                ToolCall(id="tc-2", name="read_file_range", arguments={"file_path": "b.py"})
            ],
        ),
        Message(role=Role.TOOL, content=big_output, tool_call_id="tc-2"),
        Message(role=Role.ASSISTANT, content="Done"),
    ]
    tool_call_turns = {
        "tc-1": (1, "read_file_range", "a.py"),
        "tc-2": (2, "read_file_range", "b.py"),
    }

    # With retention_turns=12 and no context_window, nothing is compacted at turn 3.
    unbounded = compact_tool_history(messages, tool_call_turns, current_turn=3, retention_turns=12)
    assert unbounded[3].content == big_output
    assert unbounded[5].content == big_output

    # With a tight context_window, retention tightens so historical tool outputs are tombstoned.
    bounded = compact_tool_history(
        messages, tool_call_turns, current_turn=3, retention_turns=12, context_window=400
    )
    assert bounded[0].role == Role.SYSTEM
    assert bounded[1].role == Role.USER
    assert bounded[-1].content == "Done"
    assert all(
        "[Historical read_file_range output" in m.content for m in bounded if m.role == Role.TOOL
    )


def test_compact_tool_history_reserves_tool_schemas_and_output_tokens() -> None:
    """Compaction accounts for tool schema tokens and max_output_tokens in its budget."""
    from oswald.core.llm.types import ToolDefinition

    tools = [
        ToolDefinition(
            name="run_test_command",
            description="Execute a test command inside the sandbox. " * 20,
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        )
    ]
    medium_output = "x" * 2_000  # ~500 tokens
    messages = [
        Message(role=Role.SYSTEM, content="System instructions"),
        Message(role=Role.USER, content="Run tests"),
        Message(
            role=Role.ASSISTANT,
            content="Running",
            tool_calls=[
                ToolCall(id="tc-1", name="read_file_range", arguments={"file_path": "a.py"})
            ],
        ),
        Message(role=Role.TOOL, content=medium_output, tool_call_id="tc-1"),
        Message(role=Role.ASSISTANT, content="Next"),
    ]
    tool_call_turns = {"tc-1": (1, "read_file_range", "a.py")}

    # Without tool/output reservation, 75% of 1000 = 750 > ~510 tokens, so nothing is compacted.
    without_reservation = compact_tool_history(
        messages,
        tool_call_turns,
        current_turn=2,
        retention_turns=12,
        context_window=1_000,
    )
    assert without_reservation[3].content == medium_output

    # With 300 output tokens + tool schema overhead reserved, budget drops below ~510 tokens.
    with_reservation = compact_tool_history(
        messages,
        tool_call_turns,
        current_turn=2,
        retention_turns=12,
        context_window=1_000,
        tools=tools,
        max_output_tokens=300,
    )
    assert "[Historical read_file_range output" in with_reservation[3].content
