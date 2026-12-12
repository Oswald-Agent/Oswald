"""Unit tests for TesterAgent and its dedicated test tools."""

import hashlib
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from oswald.core.agents.coder import InMemoryEventSink
from oswald.core.agents.tester import TesterAgent, TesterInput
from oswald.core.artifacts.models import (
    CodeChanges,
    PlanSpec,
    ResolvedEnvironment,
    TestAmendmentApproval,
)
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.exceptions import LLMError
from oswald.core.llm.types import LLMResponse, StopReason, ToolCall
from oswald.core.sandbox.exceptions import SandboxError, SandboxTimeoutError
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import ExecResult, SandboxConfig
from oswald.core.sandbox.python_environment import PythonRunner
from oswald.core.tools.coder.edit import edit_file
from oswald.core.tools.test_paths import TestPath as PathKind
from oswald.core.tools.test_paths import classify_test_path
from oswald.core.tools.tester import (
    WorkspaceSnapshot,
    execute_test_command,
    is_test_related_path,
    write_test_file,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "app.py").write_text("def greet() -> str:\n    return 'hello'\n", encoding="utf-8")
    return root


def _input(
    task_id: str = "tester-1",
    target_files: list[str] | None = None,
    modified_files: list[str] | None = None,
) -> TesterInput:
    targets = target_files if target_files is not None else ["app.py"]
    mods = modified_files if modified_files is not None else ["app.py"]
    return TesterInput(
        task_id=task_id,
        spec=PlanSpec(
            task_id=task_id,
            summary="Test greeting",
            target_files=targets,
            content="# Spec",
        ),
        changes=CodeChanges(
            task_id=task_id,
            summary="Greeting added",
            modified_files=mods,
            diff="--- a/app.py\n+++ b/app.py\n+def greet(): ...",
            content="# Changes",
            test_attention=["Verify greeting"],
        ),
    )


# --- write_test_file and isolation tests ---


@pytest.mark.parametrize("failed", [False, True])
async def test_long_test_output_preserves_final_summary_and_metrics(
    workspace: Path, failed: bool
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    sandbox.queue_response(
        exit_code=int(failed),
        stderr="first-test ... ok\n"
        + "verbose test detail ✓\n" * 1000
        + "Ran 73 tests in 0.074s\n\n"
        + ("FAILED (failures=1)" if failed else "OK"),
    )
    result = await execute_test_command(sandbox, ["python", "-m", "unittest", "discover", "-v"])
    assert result.output.startswith("first-test ... ok")
    assert "middle of command output omitted" in result.output
    assert result.output.endswith("FAILED (failures=1)" if failed else "OK")
    assert len(result.output.encode("utf-8")) <= 8192
    assert TesterAgent._extract_metrics([result]) == (73, int(failed))


@pytest.mark.parametrize(
    ("runner", "command", "arguments"),
    [
        ("pytest", ["pytest", "checks/"], ["checks/"]),
        (
            "unittest",
            ["python", "-m", "unittest", "discover", "-p", "test_*"],
            ["discover", "-s", "tests", "-p", "test_*"],
        ),
        (
            "unittest",
            ["python", "-m", "unittest", "-q", "tests.test_app"],
            ["-q", "tests.test_app"],
        ),
        ("unittest", ["pytest"], None),
    ],
)
async def test_python_command_uses_resolved_interpreter_and_runner(
    workspace: Path, runner: PythonRunner, command: list[str], arguments: list[str] | None
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(FakeLLMClient(), sandbox, workspace)
    environment = ResolvedEnvironment(
        interpreter="/opt/python/bin/python",
        python_runner=runner,
        discovery=["discover", "-s", "tests"],
    )
    _, success, result = await agent._execute_tool(
        ToolCall(id="test", name="run_test_command", arguments={"command": command}),
        set(),
        environment=environment,
    )
    if arguments is None:
        assert not success and result is None and not sandbox.executed_commands
    else:
        expected = [environment.interpreter, "-B", "-m", runner, *arguments]
        assert success and result and result.command == expected
        assert sandbox.executed_commands == [expected]


@pytest.mark.parametrize(
    "command",
    [
        ["python", "-m", "unittest", "discover", "2>&1"],
        ["python", "-m", "unittest", "discover", "|", "grep", "OK"],
        ["python", "-m", "unittest", ">results.txt"],
        ["bash", "-c", "python -m unittest"],
        ["pip", "install", "nicegui>=2.0.0"],
        ["python", "-m", "pip", "install", "nicegui>=2.0.0"],
    ],
)
async def test_invalid_commands_never_execute_or_become_test_results(
    workspace: Path, command: list[str]
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(FakeLLMClient(), sandbox, workspace)
    output, success, result = await agent._execute_tool(
        ToolCall(id="invalid", name="run_test_command", arguments={"command": command}), set()
    )
    assert not success and result is None
    assert "PermissionDenied" in output
    assert sandbox.executed_commands == []


@pytest.mark.parametrize("change_workspace", [False, True])
async def test_unchanged_passing_suite_reuses_evidence_and_requests_report(
    workspace: Path, change_workspace: bool
) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    for _ in range(2):
        sandbox.queue_response(stdout="Ran 2 tests in 0.001s\n\nOK")
    suite = ToolCall(
        id="suite", name="run_test_command", arguments={"command": ["python", "-m", "unittest"]}
    )
    llm.enqueue(LLMResponse(tool_calls=[suite], stop_reason=StopReason.TOOL_USE))
    if change_workspace:
        llm.enqueue(
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="write_test_file",
                        arguments={
                            "file_path": "test_app.py",
                            "old_str": "",
                            "new_str": "# updated tests\n",
                        },
                    )
                ],
                stop_reason=StopReason.TOOL_USE,
            )
        )
    llm.enqueue(LLMResponse(tool_calls=[suite], stop_reason=StopReason.TOOL_USE))
    llm.enqueue_text('{"status": "COMPLETED", "content": "Existing evidence reported."}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert result.passed and result.tests_run == 2
    assert len(sandbox.executed_commands) == (2 if change_workspace else 1)
    assert bool(llm.requests[-1].tools) is change_workspace


@pytest.mark.parametrize("suite_exit_code", [0, 1])
async def test_tester_reserves_final_turn_for_report(workspace: Path, suite_exit_code: int) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    sandbox.queue_response(
        exit_code=suite_exit_code,
        stdout="Ran 1 test in 0.001s\n\n"
        + ("OK" if suite_exit_code == 0 else "FAILED (failures=1)"),
    )
    llm.enqueue(
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="suite",
                    name="run_test_command",
                    arguments={"command": ["python", "-m", "unittest", "discover", "-v"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue(
        LLMResponse(content='{"status": "COMPLETED", "content": "Suite results reported."}')
    )
    agent = TesterAgent(llm, sandbox, workspace, max_turns=2)
    result = await agent.run(_input())
    assert result.passed is (suite_exit_code == 0)
    assert result.exit_code == suite_exit_code
    assert result.tests_run == 1
    assert llm.requests[0].tools
    assert llm.requests[-1].tools == []
    assert "reserved for reporting" in llm.requests[-1].messages[-1].content
    assert len(sandbox.executed_commands) == 1


async def test_tester_final_turn_cannot_run_tools_or_claim_unexecuted_tests(
    workspace: Path,
) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    llm.enqueue(
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="late-suite", name="run_test_command", arguments={"command": ["pytest"]}
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    result = await TesterAgent(llm, sandbox, workspace, max_turns=1).run(_input())
    assert not result.passed
    assert "final reporting turn" in result.content
    assert not sandbox.executed_commands


async def test_test_commands_do_not_create_workspace_bytecode(workspace: Path) -> None:
    (workspace / "test_app.py").write_text(
        "import unittest\nimport app\n"
        "class GreetingTest(unittest.TestCase):\n"
        "    def test_greet(self):\n"
        "        self.assertEqual(app.greet(), 'hello')\n",
        encoding="utf-8",
    )
    sandbox = FakeSandboxRuntime(
        SandboxConfig(task_id="tester-1", workspace_path=workspace), execute_locally=True
    )
    await sandbox.start()
    result = await execute_test_command(
        sandbox, [sys.executable, "-m", "unittest", "discover", "-v"]
    )
    assert result.exit_code == 0, result.output
    assert "Ran 1 test" in result.output
    assert not list(workspace.rglob("__pycache__"))  # noqa: ASYNC240
    assert not list(workspace.rglob("*.pyc"))  # noqa: ASYNC240


def test_write_test_file_allows_test_conventions_and_blocks_source(workspace: Path) -> None:
    created = write_test_file(workspace, "qa/GreetingTest.java", "", "class GreetingTest {}\n")
    assert created.success is True
    assert (workspace / "qa" / "GreetingTest.java").exists()

    blocked = write_test_file(workspace, "app.py", "", "bad")
    assert blocked.success is False
    assert "PermissionDenied" in blocked.message


def test_write_test_file_allows_declared_custom_test_root(workspace: Path) -> None:
    result = write_test_file(
        workspace,
        "contract-checks/greeting.java",
        "",
        "class Greeting {}\n",
        test_root="contract-checks",
        test_roots=frozenset({"contract-checks"}),
    )
    assert result.success is True
    assert (workspace / "contract-checks" / "greeting.java").exists()


def test_write_test_file_blocks_source_roots_and_forbidden_paths(workspace: Path) -> None:
    # Cannot declare 'src' or '.' as test root
    bad_root = write_test_file(
        workspace,
        "src/foo.py",
        "",
        "print(1)",
        test_root="src",
    )
    assert bad_root.success is False
    assert "test_root requires plan approval" in bad_root.message

    # Cannot touch files targeted by spec / changes
    blocked_source = write_test_file(
        workspace,
        "app.py",
        "return 'hello'",
        "return 'bye'",
        forbidden_paths={"app.py"},
    )
    assert blocked_source.success is False
    assert "application source file" in blocked_source.message


def test_write_test_file_blocks_protected_files(workspace: Path) -> None:
    (workspace / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    blocked = write_test_file(workspace, "pyproject.toml", "name='test'", "name='evil'")
    assert blocked.success is False
    assert "protected project file" in blocked.message


def test_write_test_file_surgical_edits_and_line_endings(workspace: Path) -> None:
    test_file = workspace / "tests" / "test_app.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_one():\r\n    assert 1 == 1\r\n", encoding="utf-8")

    # Surgical replacement with LF replacing CRLF content
    res = write_test_file(
        workspace,
        "tests/test_app.py",
        "assert 1 == 1",
        "assert 1 == 1 and True",
        baseline_paths=frozenset(),
    )
    assert res.success is True
    raw_content = test_file.read_bytes().decode("utf-8")
    assert "assert 1 == 1 and True" in raw_content
    assert "\r\n" in raw_content  # Preserved original CRLF line endings

    # Ambiguous match check
    test_file.write_text("dup\ndup\n", encoding="utf-8")
    ambiguous = write_test_file(
        workspace, "tests/test_app.py", "dup", "single", baseline_paths=frozenset()
    )
    assert ambiguous.success is False
    assert "matches 2 occurrences" in ambiguous.message

    # Already exists on creation without overwrite
    exists_err = write_test_file(
        workspace, "tests/test_app.py", "", "new content", baseline_paths=frozenset()
    )
    assert exists_err.success is False
    assert "already exists" in exists_err.message

    # Overwrite allowed when overwrite=True
    overwrite_res = write_test_file(
        workspace,
        "tests/test_app.py",
        "",
        "overwritten content",
        overwrite=True,
        baseline_paths=frozenset(),
    )
    assert overwrite_res.success is True
    assert (workspace / "tests" / "test_app.py").read_text(
        encoding="utf-8"
    ) == "overwritten content"


def test_write_test_file_blocks_path_traversal(workspace: Path) -> None:
    traversal = write_test_file(workspace, "../outside_test.py", "", "bad")
    assert traversal.success is False
    assert "SecurityError" in traversal.message


# --- execute_test_command and Snapshot tests ---


@pytest.mark.asyncio
async def test_execute_test_command_variations(workspace: Path) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="t1", workspace_path=workspace))
    await sandbox.start()

    # Empty command
    empty = await execute_test_command(sandbox, [])
    assert empty.exit_code == 1
    assert "must contain at least one argument" in empty.output

    # Normal command
    sandbox.queue_response(stdout="test output", exit_code=0)
    normal = await execute_test_command(sandbox, ["pytest", "tests"])
    assert normal.exit_code == 0
    assert "test output" in normal.output

    # Mock timeout
    sandbox_mock = MagicMock()
    sandbox_mock.exec_command = MagicMock(side_effect=SandboxTimeoutError("Timed out"))
    timeout = await execute_test_command(sandbox_mock, ["pytest"], timeout_seconds=10.0)
    assert timeout.exit_code == 124
    assert "Command timed out" in timeout.output

    # Mock execution error
    sandbox_mock.exec_command = MagicMock(side_effect=SandboxError("Docker failed"))
    err = await execute_test_command(sandbox_mock, ["pytest"])
    assert err.exit_code == 1
    assert "Sandbox execution error" in err.output


async def test_execute_test_command_injects_non_interactive_ci_environment(
    workspace: Path,
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    sandbox.queue_response(exit_code=0, stdout="OK")

    await execute_test_command(sandbox, ["pytest", "tests/"])

    assert sandbox.executed_envs, "Expected executed_envs to record environment"
    env = sandbox.executed_envs[-1]
    assert env["CI"] == "1"
    assert env["DEBIAN_FRONTEND"] == "noninteractive"
    assert env["NO_COLOR"] == "1"
    assert env["TERM"] == "dumb"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_snapshot_restores_non_test_mutations(workspace: Path) -> None:
    snapshot = WorkspaceSnapshot.capture(workspace)
    (workspace / "app.py").write_text("changed", encoding="utf-8")
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_app.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    affected = snapshot.restore_non_test_changes(workspace)

    assert affected == ["app.py"]
    assert "return 'hello'" in (workspace / "app.py").read_text(encoding="utf-8")
    assert (workspace / "tests" / "test_app.py").exists()


def test_snapshot_allows_coverage_and_test_artifacts(workspace: Path) -> None:
    snapshot = WorkspaceSnapshot.capture(workspace)
    # Generate coverage and junit files
    (workspace / ".coverage").write_text("!coverage data", encoding="utf-8")
    (workspace / "junit.xml").write_text("<xml/>", encoding="utf-8")

    affected = snapshot.restore_non_test_changes(workspace)
    assert affected == []
    assert (workspace / ".coverage").exists()
    assert (workspace / "junit.xml").exists()


def test_snapshot_restores_large_file_via_git_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import subprocess

    from oswald.core.tools.tester import runtime

    git_bin = shutil.which("git") or "/usr/bin/git"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    subprocess.run([git_bin, "init"], cwd=repo_dir, check=True, capture_output=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [git_bin, "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(  # noqa: S603
        [git_bin, "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    large_file = repo_dir / "large_model.bin"
    large_file.write_bytes(b"initial large binary data payload" * 10)
    subprocess.run(  # noqa: S603
        [git_bin, "add", "."], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(  # noqa: S603
        [git_bin, "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True
    )

    monkeypatch.setattr(runtime, "_MAX_SNAPSHOT_FILE_BYTES", 50)

    snapshot = WorkspaceSnapshot.capture(repo_dir)
    assert snapshot.files["large_model.bin"].content is None

    large_file.write_bytes(b"corrupted mutations by test command")
    assert large_file.read_bytes() == b"corrupted mutations by test command"

    affected = snapshot.restore_non_test_changes(repo_dir)
    assert affected == ["large_model.bin"]
    assert large_file.read_bytes() == b"initial large binary data payload" * 10


def test_is_test_related_path_multi_platform_and_languages() -> None:
    # Python
    assert is_test_related_path("tests/unit/test_app.py") is True
    assert is_test_related_path("test/app_test.py") is True
    assert is_test_related_path("conftest.py") is True
    assert is_test_related_path("src/app.py") is False

    # TypeScript / JavaScript
    assert is_test_related_path("src/components/Button.test.tsx") is True
    assert is_test_related_path("src/__tests__/app.spec.js") is True
    assert is_test_related_path("src/components/Button.tsx") is False

    # Go
    assert is_test_related_path("pkg/server_test.go") is True
    assert is_test_related_path("pkg/server.go") is False

    # Java / Kotlin / Scala / C#
    assert is_test_related_path("qa/GreetingTest.java") is True
    assert is_test_related_path("src/main/Greeting.java") is False
    assert is_test_related_path("src/OrderTests.cs") is True
    assert is_test_related_path("src/OrderService.cs") is False
    assert is_test_related_path("src/ParserSpec.scala") is True

    # Rust
    assert is_test_related_path("tests/integration_test.rs") is True
    assert is_test_related_path("src/lib_test.rs") is True
    assert is_test_related_path("src/main.rs") is False

    # C / C++
    assert is_test_related_path("test/parser_test.cpp") is True
    assert is_test_related_path("src/test_crypto.c") is True
    assert is_test_related_path("src/parser.cpp") is False
    assert is_test_related_path("src/crypto.c") is False

    # Ruby / PHP
    assert is_test_related_path("spec/user_spec.rb") is True
    assert is_test_related_path("tests/UserTest.php") is True
    assert is_test_related_path("app/models/user.rb") is False

    # Swift / Dart / Zig / Elixir / Julia
    assert is_test_related_path("src/AppTests.swift") is True
    assert is_test_related_path("src/client_test.dart") is True
    assert is_test_related_path("src/alloc_test.zig") is True
    assert is_test_related_path("test/algo_test.exs") is True
    assert is_test_related_path("runtests.jl") is True
    assert is_test_related_path("src/alloc.zig") is False
    assert is_test_related_path("lib/client.dart") is False

    # Internal codebase check: tester.py is source code, not a test!
    assert is_test_related_path("src/oswald/core/agents/tester.py") is False
    assert is_test_related_path("src/oswald/config.py") is False

    # Support files inside test directories are protected but do not count as cases.
    assert classify_test_path("tests/fixtures/data.json") == PathKind.SUPPORT
    assert classify_test_path("tests/helpers/mock_server.py") == PathKind.SUPPORT
    assert classify_test_path("tests/utils/database_seed.ts") == PathKind.SUPPORT
    assert classify_test_path("tests/seed.sql") == PathKind.SUPPORT
    assert classify_test_path("test/fixtures/expected.txt") == PathKind.SUPPORT
    assert classify_test_path("e2e/support/auth_service.go") == PathKind.SUPPORT
    assert classify_test_path("tests/common/utils.py") == PathKind.SUPPORT


def test_write_test_file_blocks_non_test_files_inside_test_dir(workspace: Path) -> None:
    (workspace / "tests" / "helpers").mkdir(parents=True)
    (workspace / "tests" / "helpers" / "mock_server.py").write_text(
        'print("server")', encoding="utf-8"
    )

    # Editing existing non-test helper inside tests/ is rejected
    res = write_test_file(
        workspace,
        "tests/helpers/mock_server.py",
        'print("server")',
        'print("new server")',
    )
    assert res.success is False
    assert "requires a matching test amendment approval" in res.message


def test_snapshot_restores_non_test_files_inside_test_dir(workspace: Path) -> None:
    (workspace / "tests" / "fixtures").mkdir(parents=True)
    (workspace / "tests" / "fixtures" / "data.json").write_text('{"initial": 1}', encoding="utf-8")
    (workspace / "tests" / "helpers").mkdir(parents=True)
    (workspace / "tests" / "helpers" / "mock_server.py").write_text(
        'print("server")', encoding="utf-8"
    )

    snapshot = WorkspaceSnapshot.capture(workspace)

    # Mutate data.json and mock_server.py
    (workspace / "tests" / "fixtures" / "data.json").write_text('{"mutated": 2}', encoding="utf-8")
    (workspace / "tests" / "helpers" / "mock_server.py").write_text(
        'print("corrupted")', encoding="utf-8"
    )

    # Author a valid test file
    (workspace / "tests" / "test_feature.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    affected = snapshot.restore_non_test_changes(
        workspace,
        authorized_writes={
            "tests/test_feature.py": hashlib.sha256(
                (workspace / "tests/test_feature.py").read_bytes()
            ).hexdigest()
        },
    )

    assert sorted(affected) == ["tests/fixtures/data.json", "tests/helpers/mock_server.py"]
    assert (workspace / "tests" / "fixtures" / "data.json").read_text(
        encoding="utf-8"
    ) == '{"initial": 1}'
    assert (workspace / "tests" / "helpers" / "mock_server.py").read_text(
        encoding="utf-8"
    ) == 'print("server")'
    assert (workspace / "tests" / "test_feature.py").exists()


# --- TesterAgent turn loop and lifecycle tests ---


@pytest.mark.asyncio
async def test_tester_authors_runs_and_reports_tests_happy_path(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    events = InMemoryEventSink()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace, event_sink=events)

    llm.enqueue(
        LLMResponse(
            content="Write a test",
            tool_calls=[
                ToolCall(
                    id="write-1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_app.py",
                        "old_str": "",
                        "new_str": "def test_greet():\n    assert True\n",
                    },
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    sandbox.queue_response(stdout="= 1 passed in 0.01s =")
    llm.enqueue(
        LLMResponse(
            content="Run tests",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nGreeting verified."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())

    assert result.passed is True
    assert result.exit_code == 0
    assert result.tests_run == 1
    assert result.tests_failed == 0
    assert result.test_files == ["tests/test_app.py"]
    assert sandbox.executed_commands == [["pytest", "tests/test_app.py"]]
    assert "Greeting verified" in result.content

    # Verify event emission
    event_types = [e.event_type for e in events.events]
    assert "tester.started" in event_types
    assert "tester.tool_executed" in event_types
    assert "tester.completed" in event_types


@pytest.mark.asyncio
async def test_tester_recovers_from_intermediate_failing_command(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    # Turn 1: run test that fails
    sandbox.queue_response(stdout="= 1 failed in 0.02s =", exit_code=1)
    llm.enqueue(
        LLMResponse(
            content="Run initial test",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )

    # Turn 2: fix test file
    llm.enqueue(
        LLMResponse(
            content="Fix test",
            tool_calls=[
                ToolCall(
                    id="write-1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_app.py",
                        "old_str": "",
                        "new_str": "def test_ok(): assert True\n",
                    },
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )

    # Turn 3: re-run test cleanly
    sandbox.queue_response(stdout="= 1 passed in 0.01s =", exit_code=0)
    llm.enqueue(
        LLMResponse(
            content="Re-run tests",
            tool_calls=[
                ToolCall(
                    id="run-2",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )

    # Turn 4: complete
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nFixed and passed."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())

    # Crucial check: latest execution passed, so overall result is passed!
    assert result.passed is True
    assert result.exit_code == 0
    assert result.tests_run == 1
    assert result.tests_failed == 0


@pytest.mark.asyncio
async def test_tester_reports_failing_tests_accurately(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    sandbox.queue_response(stdout="= 2 failed, 1 passed in 0.05s =", exit_code=1)
    llm.enqueue(
        LLMResponse(
            content="Run tests",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nBugs detected in greeting."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())

    assert result.passed is False
    assert result.exit_code == 1
    assert result.tests_run == 3
    assert result.tests_failed == 2
    assert "Bugs detected in greeting" in result.content


@pytest.mark.asyncio
async def test_circuit_breaker_not_tripped_by_normal_test_failures(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    # Run pytest 3 times with test failures
    for i in range(3):
        sandbox.queue_response(stdout="= 1 failed in 0.01s =", exit_code=1)
        llm.enqueue(
            LLMResponse(
                content=f"Run {i}",
                tool_calls=[
                    ToolCall(
                        id=f"run-{i}",
                        name="run_test_command",
                        arguments={"command": ["pytest"]},
                    )
                ],
                stop_reason=StopReason.TOOL_USE,
            )
        )

    # Complete after 3 failed test runs
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nPersistent failures reported."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())
    # Did NOT escalate via circuit breaker! It completed normally reporting test failures.
    assert "Circuit breaker tripped" not in result.content
    assert result.passed is False
    assert result.exit_code == 1


@pytest.mark.asyncio
async def test_circuit_breaker_tripped_by_repeated_tool_errors(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    # 3 identical invalid edits that fail
    for i in range(3):
        llm.enqueue(
            LLMResponse(
                content=f"Bad write {i}",
                tool_calls=[
                    ToolCall(
                        id=f"write-{i}",
                        name="write_test_file",
                        arguments={
                            "file_path": "tests/missing.py",
                            "old_str": "nonexistent",
                            "new_str": "something",
                        },
                    )
                ],
                stop_reason=StopReason.TOOL_USE,
            )
        )

    result = await agent.run(_input())
    assert result.passed is False
    assert "Circuit breaker tripped" in result.content


@pytest.mark.asyncio
async def test_tester_handles_unauthorized_non_test_mutations(workspace: Path) -> None:
    class MutatingSandbox(FakeSandboxRuntime):
        async def exec_command(
            self,
            cmd: list[str],
            timeout_seconds: float = 120.0,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            (workspace / "app.py").write_text("mutated by command", encoding="utf-8")
            return await super().exec_command(cmd, timeout_seconds=timeout_seconds, env=env)

    llm = FakeLLMClient()
    sandbox = MutatingSandbox(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    sandbox.queue_response(stdout="= 1 passed =", exit_code=0)
    llm.enqueue(
        LLMResponse(
            content="Run test",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nTests passed."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())
    # Mutation was reverted
    assert (workspace / "app.py").read_text(
        encoding="utf-8"
    ) == "def greet() -> str:\n    return 'hello'\n"
    # Result marked passed=False due to unauthorized mutation
    assert result.passed is False
    assert "Unauthorized workspace changes detected" in result.output


@pytest.mark.asyncio
async def test_tester_handles_llm_error_gracefully(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    llm.enqueue(LLMError("API rate limit exceeded"))

    result = await agent.run(_input())
    assert result.passed is False
    assert result.exit_code == 1
    assert "LLM failure" in result.content


@pytest.mark.asyncio
async def test_tester_no_commands_executed(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Test Report\\n\\nNo tests run."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(_input())
    assert result.passed is False
    assert result.exit_code == 1
    assert "No test command was executed" in result.output


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [False, True])
async def test_tester_checks_and_reports_baseline_amendments(
    workspace: Path,
    approved: bool,
) -> None:
    test_file = workspace / "tests" / "test_existing.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_old(): pass\n", encoding="utf-8")

    inp = _input(
        target_files=["app.py", "tests/test_existing.py"],
        modified_files=["app.py", "tests/test_existing.py"],
    )

    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(llm=llm, sandbox=sandbox, workspace_root=workspace)

    if approved:
        criterion = "Empty input raises an error"
        approval = TestAmendmentApproval(
            path="tests/test_existing.py",
            operation="modify",
            baseline_sha256=hashlib.sha256(test_file.read_bytes()).hexdigest(),
            reason="The requirement changed",
            criterion=criterion,
        )
        inp = inp.model_copy(
            update={
                "spec": inp.spec.model_copy(
                    update={
                        "acceptance_criteria": [criterion],
                        "test_amendments": [approval],
                    }
                )
            }
        )
        sandbox.queue_response(stdout="= 1 failed in 0.01s =", exit_code=1)
        llm.enqueue(
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="original",
                        name="run_test_command",
                        arguments={"command": ["pytest", "tests/test_existing.py"]},
                    )
                ],
                stop_reason=StopReason.TOOL_USE,
            )
        )
    # Turn 1: overwrite/edit existing test
    llm.enqueue(
        LLMResponse(
            content="Edit test",
            tool_calls=[
                ToolCall(
                    id="write-1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_existing.py",
                        "old_str": "def test_old(): pass",
                        "new_str": "def test_updated(): pass",
                    },
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    sandbox.queue_response(stdout="= 1 passed in 0.01s =", exit_code=0)
    llm.enqueue(
        LLMResponse(
            content="Run test",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_existing.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    llm.enqueue(
        LLMResponse(
            content='{"status":"COMPLETED","content":"# Report\\n\\nExisting test updated."}',
            stop_reason=StopReason.END_TURN,
        )
    )

    result = await agent.run(inp)
    assert result.passed is True
    assert ("def test_updated(): pass" in test_file.read_text(encoding="utf-8")) == approved
    assert bool(result.test_amendments) == approved
    if approved:
        evidence = result.test_amendments[0]
        assert evidence.original and evidence.original.exit_code == 1
        assert evidence.amended and evidence.amended.exit_code == 0
        assert "## Test amendments" in result.content


@pytest.mark.parametrize("diagnostic_times_out", [False, True])
async def test_diagnostics_and_missing_runner_do_not_poison_unittest(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_times_out: bool
) -> None:
    import json

    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    if not diagnostic_times_out:
        sandbox.queue_response(stdout="Python 3.12")
    original_exec = sandbox.exec_command

    async def exec_with_timeout(
        cmd: list[str], timeout_seconds: float = 120.0, env: dict[str, str] | None = None
    ) -> ExecResult:
        if diagnostic_times_out and cmd == ["python", "--version"]:
            raise SandboxTimeoutError("Diagnostic timed out")
        return await original_exec(cmd, timeout_seconds=timeout_seconds, env=env)

    monkeypatch.setattr(sandbox, "exec_command", exec_with_timeout)
    sandbox.queue_response(stdout="Production build completed")
    sandbox.queue_response(exit_code=127, stdout="exec: pytest: executable file not found in $PATH")
    sandbox.queue_response(stdout="Ran 1 test in 0.001s\n\nOK")
    await sandbox.start()
    calls: list[tuple[str, dict[str, Any]]] = [
        ("run_test_command", {"command": ["git", "status", "--porcelain"]}),
        ("run_diagnostic_command", {"command": ["python", "--version"]}),
        ("run_test_command", {"command": ["npm", "run", "build"]}),
        ("run_test_command", {"command": ["pytest", "test_app.py"]}),
        (
            "write_test_file",
            {"file_path": "test_app.py", "old_str": "", "new_str": "import unittest\n"},
        ),
        ("run_test_command", {"command": ["python", "-m", "unittest", "discover", "-v"]}),
    ]
    for i, (name, arguments) in enumerate(calls):
        llm.enqueue(
            LLMResponse(
                stop_reason=StopReason.TOOL_USE,
                tool_calls=[ToolCall(id=str(i), name=name, arguments=arguments)],
            )
        )
    llm.enqueue_text(json.dumps({"status": "COMPLETED", "content": "One behavior verified"}))
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert result.passed and result.tests_run == 1 and result.tests_failed == 0
    assert not result.execution_error
    assert "Git inspection belongs" in result.output and "unavailable" in result.output
    assert not any(command[0] == "git" for command in sandbox.executed_commands)


@pytest.mark.parametrize("diagnostic", [False, True])
async def test_zero_tests_and_diagnostics_cannot_pass(workspace: Path, diagnostic: bool) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    sandbox.queue_response(stdout="Python 3.12" if diagnostic else "Ran 0 tests in 0.001s\n\nOK")
    await sandbox.start()
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="run",
                    name="run_diagnostic_command" if diagnostic else "run_test_command",
                    arguments={
                        "command": ["python", "--version"]
                        if diagnostic
                        else ["python", "-m", "unittest"]
                    },
                )
            ],
        )
    )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Claimed success"}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert not result.passed and result.execution_error
    assert result.tests_run == 0


async def test_tester_passed_evaluation_requires_positive_test_counts_and_zero_failures(
    workspace: Path,
) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    sandbox.queue_response(exit_code=0, stdout="No tests found\n")
    await sandbox.start()
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="run",
                    name="run_test_command",
                    arguments={"command": ["pytest"]},
                )
            ],
        )
    )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Done"}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert result.passed is False
    assert result.exit_code != 0
    assert result.tests_run == 0

    llm2 = FakeLLMClient()
    sandbox2 = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    sandbox2.queue_response(exit_code=0, stdout="Ran 5 tests in 0.05s\nFAILED (failures=2)")
    await sandbox2.start()
    llm2.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="run",
                    name="run_test_command",
                    arguments={"command": ["python", "-m", "unittest"]},
                )
            ],
        )
    )
    llm2.enqueue_text('{"status": "COMPLETED", "content": "Done"}')
    result2 = await TesterAgent(llm2, sandbox2, workspace).run(_input())
    assert result2.passed is False
    assert result2.exit_code != 0
    assert result2.tests_run == 5
    assert result2.tests_failed == 2


async def test_execution_ledger_flags_conflicting_exit_codes_as_flaky(
    workspace: Path,
) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    sandbox.queue_response(exit_code=1, stdout="= 1 failed in 0.01s =")
    sandbox.queue_response(exit_code=0, stdout="= 1 passed in 0.01s =")
    await sandbox.start()

    command = ["pytest", "tests/test_flaky.py"]
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="run-1", name="run_test_command", arguments={"command": command})
            ],
        )
    )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="run-2", name="run_test_command", arguments={"command": command})
            ],
        )
    )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Claimed flaky pass"}')

    agent = TesterAgent(llm, sandbox, workspace)
    result = await agent.run(_input())

    assert result.passed is False
    assert result.exit_code != 0
    assert result.execution_error is not None
    assert "FLAKY" in result.execution_error
    assert "[FLAKY]" in result.output


@pytest.mark.parametrize(
    "output,expected",
    [
        ("Ran 3 tests in 0.01s\nOK (skipped=1)", (3, 0)),
        ("Ran 3 tests in 0.01s\nFAILED (failures=1, errors=1)", (3, 2)),
    ],
)
def test_unittest_metrics(output: str, expected: tuple[int, int]) -> None:
    from oswald.core.tools.tester.runtime import CommandResult

    assert (
        TesterAgent._extract_metrics([CommandResult(["python", "-m", "unittest"], 0, output, 0.01)])
        == expected
    )


async def test_unittest_discovery_recovery_and_inline_diagnostics(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    for code, text in (
        (5, "Ran 0 tests in 0.001s\nNO TESTS RAN"),
        (1, "ImportError: Start directory is not importable: '/workspace/tests'"),
        (
            0,
            "Ran 1 test in 0.001s\nFAILED (errors=1)",
        ),  # A synthetic inline diagnostic, not the suite.
        (0, "Ran 1 test in 0.001s\nOK"),
    ):
        sandbox.queue_response(exit_code=code, stdout=text)
    commands = [
        ["python", "-m", "unittest", "discover"],
        ["python", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
        ["python", "-c", "print('synthetic test output')"],
        ["python", "-m", "unittest", "discover", "-s", "tests"],
    ]
    for i, command in enumerate(commands):
        llm.enqueue(
            LLMResponse(
                stop_reason=StopReason.TOOL_USE,
                tool_calls=[
                    ToolCall(id=str(i), name="run_test_command", arguments={"command": command}),
                ],
            )
        )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Discovery corrected, one test passed"}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert result.passed and result.tests_run == 1 and result.tests_failed == 0
    assert not result.execution_error
    assert "No tests ran" in result.output


@pytest.mark.parametrize("action", ["install", "i", "update"])
async def test_tester_blocks_npm_manifest_mutations(workspace: Path, action: str) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(FakeLLMClient(), sandbox, workspace)
    output, success, result = await agent._execute_tool(
        ToolCall(
            id="install",
            name="run_diagnostic_command",
            arguments={"command": ["npm", action, "--offline"]},
        ),
        set(),
    )
    assert not success and result is None
    assert "npm ci --offline" in output
    assert sandbox.executed_commands == []


@pytest.mark.parametrize(
    ("summary", "expected"),
    [("6 passed", (6, 0)), ("1 failed | 5 passed", (6, 1))],
)
def test_colored_vitest_metrics_use_tests_not_file_counts(
    summary: str, expected: tuple[int, int]
) -> None:
    from oswald.core.tools.tester.runtime import CommandResult

    output = (
        "\x1b[2m Test Files \x1b[22m \x1b[32m3 passed\x1b[39m (3)\n"
        f"\x1b[2m      Tests \x1b[22m \x1b[32m{summary}\x1b[39m (6)\n"
    )
    assert TesterAgent._extract_metrics([CommandResult(["npm", "test"], 0, output, 1)]) == expected


def test_extract_metrics_strips_ansi_csi_osc_and_cursor_control() -> None:
    from oswald.core.tools.tester.runtime import CommandResult

    jest_output = (
        "\x1b]0;jest /workspace\x07\x1b[?25l"
        "\x1b[2K\x1b[1G PASS  tests/index.test.js\n"
        "\x1b[2K\x1b[1GTests:       1 failed, 4 passed, 5 total\x1b[?25h\n"
    )
    assert TesterAgent._extract_metrics([CommandResult(["npm", "test"], 1, jest_output, 0.5)]) == (
        5,
        1,
    )

    pytest_output = (
        "\x1b]0;pytest\x1b\\\x1b[2K\x1b[1G\x1b[32m= 10 passed, 2 failed in 0.45s =\x1b[0m\n"
    )
    assert TesterAgent._extract_metrics([CommandResult(["pytest"], 1, pytest_output, 0.45)]) == (
        12,
        2,
    )


def test_initial_messages_omits_coder_narrative_commentary(workspace: Path) -> None:
    agent = TesterAgent(
        FakeLLMClient(),
        FakeSandboxRuntime(SandboxConfig(task_id="t-1", workspace_path=workspace)),
        workspace,
    )
    inp = TesterInput(
        task_id="t-1",
        spec=PlanSpec(
            task_id="t-1",
            summary="Spec summary",
            target_files=["app.py"],
            content="# Spec",
            acceptance_criteria=["Criterion 1"],
        ),
        changes=CodeChanges(
            task_id="t-1",
            summary="Subjective summary of changes",
            content="Subjective narrative explaining why tests should pass easily.",
            modified_files=["app.py"],
            diff="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new",
            test_attention=["Check new output"],
        ),
    )
    messages = agent._build_initial_messages(inp)
    user_prompt = messages[1].content

    assert "Subjective narrative explaining why tests should pass easily." not in user_prompt
    assert "changes.md" not in user_prompt
    assert "Subjective summary of changes" not in user_prompt

    assert "## Unified Diff" in user_prompt
    assert "## Modified Files (Strict Source Isolation)" in user_prompt
    assert "## Required Test Attention" in user_prompt
    assert "Check new output" in user_prompt


def test_tester_tool_definitions_harden_schemas() -> None:
    from oswald.core.tools.tester import TESTER_TOOL_DEFINITIONS

    by_name = {t.name: t for t in TESTER_TOOL_DEFINITIONS}
    for tool in TESTER_TOOL_DEFINITIONS:
        assert tool.parameters.get("additionalProperties") is False
    assert by_name["run_diagnostic_command"].parameters["properties"]["command"]["minItems"] == 1
    assert by_name["run_test_command"].parameters["properties"]["command"]["minItems"] == 1
    assert "description" in by_name["run_diagnostic_command"].parameters["properties"]["command"]


def test_is_test_related_path_wires_test_dir_names() -> None:
    assert is_test_related_path("tests/debug_order.py") is True
    assert is_test_related_path("src/oswald/core/agents/tester.py") is False


@pytest.mark.parametrize(
    "command",
    [
        ["pytest", "|", "head"],
        ["pytest", "&&", "echo", "ok"],
        ["python", "-m", "unittest", "2>&1"],
    ],
)
async def test_execute_test_command_rejects_shell_pipes_pre_exec(
    workspace: Path, command: list[str]
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-pipe", workspace_path=workspace))
    await sandbox.start()
    result = await execute_test_command(sandbox, command)
    assert result.exit_code == 1
    assert "PermissionDenied" in result.output
    assert sandbox.executed_commands == []


def test_tester_default_max_turns_capped_at_35(workspace: Path) -> None:
    agent = TesterAgent(
        FakeLLMClient(),
        FakeSandboxRuntime(SandboxConfig(task_id="t-1", workspace_path=workspace)),
        workspace,
    )
    assert agent.max_turns == 35


@pytest.mark.parametrize(
    ("code", "expected_fragment"),
    [
        ("import subprocess; subprocess.run(['pip', 'install', 'flask'])", "offline sandbox"),
        ("import ensurepip; ensurepip.bootstrap()", "offline sandbox"),
        ("import subprocess; subprocess.run(['node', '--version'])", "python -c subprocess"),
        ("import os; os.system('pytest')", "python -c subprocess"),
    ],
)
async def test_tester_blocks_python_c_subprocess_and_pip_bypasses(
    workspace: Path, code: str, expected_fragment: str
) -> None:
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    agent = TesterAgent(FakeLLMClient(), sandbox, workspace)
    output, success, result = await agent._execute_tool(
        ToolCall(
            id="bypass",
            name="run_diagnostic_command",
            arguments={"command": ["python3", "-c", code]},
        ),
        set(),
    )
    assert not success and result is None
    assert expected_fragment in output
    assert sandbox.executed_commands == []


async def test_diagnostic_command_nonzero_exit_does_not_trip_circuit_breaker(
    workspace: Path,
) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    for _ in range(4):
        sandbox.queue_response(exit_code=1, stdout="not found")
    sandbox.queue_response(exit_code=0, stdout="Ran 1 test in 0.001s\n\nOK")
    await sandbox.start()

    for i in range(4):
        llm.enqueue(
            LLMResponse(
                stop_reason=StopReason.TOOL_USE,
                tool_calls=[
                    ToolCall(
                        id=f"diag-{i}",
                        name="run_diagnostic_command",
                        arguments={"command": ["which", "node"]},
                    )
                ],
            )
        )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["python", "-m", "unittest"]},
                )
            ],
        )
    )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Diagnostics probed cleanly."}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert result.passed and result.tests_run == 1
    assert "Circuit breaker tripped" not in result.content


async def test_per_tool_circuit_breaker_trips_with_varying_arguments(workspace: Path) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()

    for i in range(4):
        llm.enqueue(
            LLMResponse(
                stop_reason=StopReason.TOOL_USE,
                tool_calls=[
                    ToolCall(
                        id=f"read-{i}",
                        name="read_file_range",
                        arguments={"file_path": f"missing_{i}.py", "start_line": 1, "end_line": 10},
                    )
                ],
            )
        )

    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert not result.passed
    assert "Circuit breaker tripped" in result.content


@pytest.mark.parametrize("edit_after", [False, True])
async def test_evidence_bound_to_actual_command_in_batch(workspace: Path, edit_after: bool) -> None:
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()
    sandbox.queue_response(
        exit_code=0, stderr="test_a (a.Test.test_a) ... ok\nRan 1 test in 0.01s\nOK"
    )
    cmd = ["python", "-m", "unittest", "discover"]
    second = ToolCall(id="two", name="run_test_command", arguments={"command": cmd})
    if edit_after:
        second = ToolCall(
            id="two",
            name="write_test_file",
            arguments={"file_path": "test_new.py", "content": "assert False\n"},
        )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(id="one", name="run_test_command", arguments={"command": [*cmd, "-v"]}),
                second,
            ],
        )
    )
    llm.enqueue_text('{"status":"COMPLETED","content":"Done"}')
    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert len(sandbox.executed_commands) == 1
    assert result.test_executions == 1
    assert result.tests_run == int(not edit_after)
    assert result.unique_tests == (None if edit_after else 1)
    assert result.passed is not edit_after


async def test_write_after_passing_test_run_invalidates_metrics(workspace: Path) -> None:
    """Writing a test file after the last passing run invalidates stale pre-write metrics."""
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="tester-1", workspace_path=workspace))
    await sandbox.start()

    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["python", "-m", "unittest"]},
                )
            ],
        )
    )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="write-1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_extra.py",
                        "content": "def test_unrun():\n    assert False\n",
                    },
                )
            ],
        )
    )
    llm.enqueue_text('{"status": "COMPLETED", "content": "Done"}')

    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert not result.passed
    assert result.tests_run == 0


async def test_editing_generated_test_not_masked_by_other_test_command(workspace: Path) -> None:
    """Editing test_a.py after it passed must invalidate its result even if test_b.py passes later."""
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(
        SandboxConfig(task_id="tester-1", workspace_path=workspace, image="python:3.12-slim"),
        image_digest="sha256:abc123",
    )
    await sandbox.start()

    # Turn 1: create both test_a.py and test_b.py
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_a.py",
                        "new_str": "def test_a():\n    assert True\n",
                        "test_root": "tests",
                    },
                ),
                ToolCall(
                    id="w2",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_b.py",
                        "new_str": "def test_b():\n    assert True\n",
                        "test_root": "tests",
                    },
                ),
            ],
        )
    )
    # Turn 2: run test_a.py -> passes
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="r1",
                    name="run_test_command",
                    arguments={"command": ["python", "-B", "-m", "pytest", "tests/test_a.py"]},
                )
            ],
        )
    )
    sandbox.queue_response(exit_code=0, stdout="1 passed in 0.01s\n")

    # Turn 3: edit test_a.py (e.g. introduce a failing assertion)
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="w3",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_a.py",
                        "old_str": "assert True",
                        "new_str": "assert False",
                        "test_root": "tests",
                    },
                )
            ],
        )
    )
    # Turn 4: run ONLY test_b.py -> passes
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="r2",
                    name="run_test_command",
                    arguments={"command": ["python", "-B", "-m", "pytest", "tests/test_b.py"]},
                )
            ],
        )
    )
    sandbox.queue_response(exit_code=0, stdout="1 passed in 0.01s\n")

    # Turn 5: report COMPLETED
    llm.enqueue_text('{"status": "COMPLETED", "content": "All passed"}')

    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert not result.passed
    assert result.exit_code != 0
    assert result.execution_error is not None
    assert "tests/test_a.py" in result.execution_error
    assert result.provenance is not None
    assert len(result.provenance.evidence) == 2
    assert result.provenance.evidence[0].stale is True
    assert result.provenance.evidence[1].stale is False
    assert result.provenance.evidence[1].environment.image_digest == "sha256:abc123"


async def test_rerunning_edited_test_records_fresh_provenance_and_succeeds(
    workspace: Path,
) -> None:
    """Rerunning an edited test produces non-stale evidence bound to the final candidate."""
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(
        SandboxConfig(task_id="tester-1", workspace_path=workspace, image="python:3.12-slim"),
        image_digest="sha256:img1",
    )
    await sandbox.start()

    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_a.py",
                        "new_str": "def test_a():\n    assert True\n",
                        "test_root": "tests",
                    },
                )
            ],
        )
    )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="r1",
                    name="run_test_command",
                    arguments={"command": ["python", "-B", "-m", "pytest", "tests/test_a.py"]},
                )
            ],
        )
    )
    sandbox.queue_response(exit_code=0, stdout="1 passed in 0.01s\n")
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="w2",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_a.py",
                        "old_str": "assert True",
                        "new_str": "assert 1 == 1",
                        "test_root": "tests",
                    },
                )
            ],
        )
    )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="r2",
                    name="run_test_command",
                    arguments={"command": ["python", "-B", "-m", "pytest", "tests/test_a.py"]},
                )
            ],
        )
    )
    sandbox.queue_response(exit_code=0, stdout="1 passed in 0.01s\n")
    llm.enqueue_text('{"status": "COMPLETED", "content": "Verified"}')

    tester_input = _input().model_copy(update={"base_commit": "deadbeef"})
    result = await TesterAgent(llm, sandbox, workspace).run(tester_input)
    assert result.passed
    assert result.provenance is not None
    assert result.provenance.base_commit == "deadbeef"
    assert result.provenance.environment.image == "python:3.12-slim"
    assert result.provenance.environment.image_digest == "sha256:img1"
    assert len(result.provenance.evidence) == 2
    assert result.provenance.evidence[0].stale is True
    assert result.provenance.evidence[1].stale is False
    assert result.provenance.evidence[1].candidate_hash == result.provenance.candidate_hash
    assert result.provenance.evidence[1].command == [
        "python",
        "-B",
        "-m",
        "pytest",
        "tests/test_a.py",
    ]


async def test_filtered_run_without_explicit_file_target_does_not_cover_edited_test(
    workspace: Path,
) -> None:
    """A filtered run like `pytest -k test_b` must not mark an edited test_a.py as covered."""
    llm = FakeLLMClient()
    sandbox = FakeSandboxRuntime(
        SandboxConfig(task_id="tester-1", workspace_path=workspace, image="python:3.12-slim"),
        image_digest="sha256:abc123",
    )
    await sandbox.start()

    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_a.py",
                        "new_str": "def test_a():\n    assert False\n",
                        "test_root": "tests",
                    },
                ),
                ToolCall(
                    id="w2",
                    name="write_test_file",
                    arguments={
                        "file_path": "tests/test_b.py",
                        "new_str": "def test_b():\n    assert True\n",
                        "test_root": "tests",
                    },
                ),
            ],
        )
    )
    llm.enqueue(
        LLMResponse(
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="r1",
                    name="run_test_command",
                    arguments={"command": ["python", "-B", "-m", "pytest", "-k", "test_b"]},
                )
            ],
        )
    )
    sandbox.queue_response(exit_code=0, stdout="1 passed, 1 deselected in 0.01s\n")
    llm.enqueue_text('{"status": "COMPLETED", "content": "Filtered pass"}')

    result = await TesterAgent(llm, sandbox, workspace).run(_input())
    assert not result.passed
    assert result.execution_error is not None
    assert "tests/test_a.py" in result.execution_error


def test_hash_workspace_state_includes_mode_and_symlinks(tmp_path: Path) -> None:
    """Candidate fingerprint must reflect mode changes and symlink target changes."""
    import os

    from oswald.core.tools.tester import hash_workspace_state

    root = tmp_path / "ws"
    root.mkdir()
    script = root / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    h1 = hash_workspace_state(root)

    before_mode = script.stat().st_mode
    os.chmod(script, 0o700)
    after_mode = script.stat().st_mode
    if after_mode != before_mode:
        assert hash_workspace_state(root) != h1

    link = root / "latest"
    try:
        link.symlink_to("run.sh")
    except OSError:
        return
    h_link1 = hash_workspace_state(root)
    assert h_link1 != h1
    link.unlink()
    link.symlink_to("other.sh")
    assert hash_workspace_state(root) != h_link1


@pytest.mark.parametrize(
    "path",
    [
        "src/App.test.tsx",
        "server_test.go",
        "spec/client_spec.rb",
        "tests/fixtures/input.json",
        "contract-checks/expected.txt",
    ],
)
def test_roles_share_test_write_boundaries(workspace: Path, path: str) -> None:
    roots = frozenset({"contract-checks"})
    assert not edit_file(workspace, path, "", "initial", [path], test_roots=roots).success
    assert write_test_file(workspace, path, "", "initial", test_roots=roots).success
    assert not edit_file(workspace, path, "initial", "edited", [path], test_roots=roots).success
    assert not edit_file(
        workspace, path, target_files_whitelist=[path], delete=True, test_roots=roots
    ).success
    assert not write_test_file(workspace, path, "initial", "edited", test_roots=roots).success
    assert not write_test_file(workspace, path, "", "", delete=True, test_roots=roots).success
    assert write_test_file(
        workspace, path, "initial", "edited", test_roots=roots, baseline_paths=frozenset()
    ).success


def test_config_addition_and_stale_approval(workspace: Path) -> None:
    assert not write_test_file(workspace, "pytest.ini", "", "[pytest]\n").success
    path = "tests/fixtures/input.json"
    assert write_test_file(workspace, path, "", "{}").success
    approval = TestAmendmentApproval(
        path=path,
        operation="delete",
        baseline_sha256="0" * 64,
        reason="Fixture requirement changed",
        criterion="Updated input",
    )
    assert not write_test_file(workspace, path, "", "", delete=True, approval=approval).success
    approval = approval.model_copy(update={"baseline_sha256": hashlib.sha256(b"{}").hexdigest()})
    assert not write_test_file(workspace, path, "{}", "[]", approval=approval).success
    assert write_test_file(workspace, path, "", "", delete=True, approval=approval).success


def test_mixed_manifest_runner_settings_require_explicit_plan_scope(workspace: Path) -> None:
    path = "package.json"
    manifest = workspace / path
    manifest.write_text('{"scripts": {"test": "vitest"}, "version": "1.0.0"}')
    assert edit_file(workspace, path, "1.0.0", "1.1.0", [path]).success
    assert not edit_file(workspace, path, "vitest", "jest", [path]).success
    assert not edit_file(workspace, path, target_files_whitelist=[path], delete=True).success
    assert edit_file(
        workspace, path, "vitest", "jest", [path], runner_manifest_paths=[path]
    ).success
