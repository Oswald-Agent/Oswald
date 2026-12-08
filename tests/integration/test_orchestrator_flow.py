"""Actual CLI, four real agents, Git, and Docker with scripted model replies.

Run pytest -m integration tests/integration/test_orchestrator_flow.py.
No API key, paid model request, or pytest image dependency is needed.
"""

# Fixture files and Git setup are tiny and local.
# ruff: noqa: ASYNC240, ASYNC221

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import structlog

from oswald.cli.__main__ import run
from oswald.core.artifacts.models import PlanSpec, TestResults
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMResponse, Role, StopReason, TokenUsage, ToolCall
from oswald.core.orchestrator import RunResult
from oswald.core.sandbox import DockerSandboxRuntime
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.services.interactive import (
    Answer,
    AttemptProgress,
    ExecutionError,
    LogEvent,
    Project,
)
from oswald.core.services.local import LocalExecution
from oswald.core.services.runtime import RuntimeOptions


def docker_ready() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        return (
            subprocess.run(  # noqa: S603
                [docker, "info"],
                capture_output=True,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def enqueue_tools(client: FakeLLMClient, *calls: ToolCall) -> None:
    client.enqueue(
        LLMResponse(
            tool_calls=list(calls),
            stop_reason=StopReason.TOOL_USE,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=5),
        )
    )


@pytest.mark.parametrize(
    ("docker", "interactive", "folder"),
    [
        (False, False, False),
        pytest.param(True, False, False, marks=pytest.mark.integration),
        (False, True, False),
        (False, False, True),
        (False, True, True),
    ],
    ids=[
        "cli-fake-runtime",
        "cli-docker",
        "interactive-clarification",
        "cli-folder",
        "interactive-folder",
    ],
)
@pytest.mark.parametrize("correction", [False, True], ids=["first-attempt", "correction"])
async def test_real_agents_complete_and_correct(
    tmp_path: Path,
    docker: bool,
    interactive: bool,
    folder: bool,
    correction: bool,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if docker and not docker_ready():
        pytest.skip("Docker daemon is unavailable")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def value():\n    return 1\n")
    (repo / ".gitignore").write_text("__pycache__/\n.oswald/\n")
    git = shutil.which("git") or "git"
    if not folder:
        for git_args in (
            ["init", "-b", "main"],
            ["add", "."],
            [
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "fixture",
            ],
        ):
            subprocess.run([git, *git_args], cwd=repo, capture_output=True, check=True)  # noqa: S603
        # Planner reads the committed file even when the checkout is dirty.
        (repo / "app.py").write_text("def value():\n    return 999\n")
    output = repo / "reports" if folder else tmp_path / "reports"
    if folder:
        (repo / ".gitignore").write_text("__pycache__/\n.oswald/\nignored.txt\n")
        (repo / ".gitattributes").write_text("example.txt text eol=lf\n")
        (repo / "example.txt").write_bytes(b"original\r\n")
        (repo / "ignored.txt").touch()
        (repo / ".env").touch()
        output.mkdir()
        (output / "old-report.txt").touch()
    store = FileSystemArtifactStore(output)
    runtimes: list[SandboxRuntime] = []

    def sandbox(config: SandboxConfig) -> SandboxRuntime:
        runtime = (
            DockerSandboxRuntime(config)
            if docker
            else FakeSandboxRuntime(config, execute_locally=True)
        )
        runtimes.append(runtime)
        return runtime

    llm = FakeLLMClient()
    monkeypatch.setenv("LLM_PROVIDER_KEY", "test-only")
    if not docker:
        monkeypatch.setattr("oswald.core.services.runtime.check_docker_available", lambda: None)
    for stage in ("planner", "coder", "tester", "reviewer"):
        monkeypatch.setenv(f"{stage.upper()}_MODEL", f"fake/{stage}")
    questions = ("How many attempts?", "What counts as failure?")
    if interactive:
        for pending in (questions, questions[1:]):
            llm.enqueue_text(
                json.dumps(
                    {
                        "summary": "Questions remain",
                        "has_open_questions": True,
                        "open_questions": pending,
                        "content": "Need input",
                    }
                )
            )
    enqueue_tools(
        llm,
        ToolCall(id="list", name="list_files", arguments={"directory": "."}),
        ToolCall(id="inspect", name="read_file_range", arguments={"file_path": "app.py"}),
    )
    llm.enqueue_text(
        json.dumps(
            {
                "summary": "Return 2",
                "target_files": ["app.py", "test_app.py"],
                "tasks": [
                    {
                        "step": 1,
                        "description": "Return 2",
                        "target_file": "app.py",
                        "action": "modify",
                    }
                ],
                "acceptance_criteria": ["value() returns 2"],
                "has_open_questions": False,
                "open_questions": [],
                "content": "Make value() return 2 and verify with unittest.",
            }
        )
    )
    edits = (
        (("return 1", "return 3"), ("return 3", "return 2"))
        if correction
        else (("return 1", "return 2"),)
    )
    for attempt, (old, new) in enumerate(edits, start=1):
        enqueue_tools(
            llm,
            ToolCall(
                id="edit",
                name="edit_file",
                arguments={
                    "file_path": "app.py",
                    "old_str": old,
                    "new_str": new,
                },
            ),
        )
        llm.enqueue_text(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "summary": "Implemented",
                    "content": "Implementation report",
                }
            )
        )
        if attempt == 1:
            enqueue_tools(
                llm,
                ToolCall(
                    id="git-diagnostic",
                    name="run_test_command",
                    arguments={"command": ["git", "status"]},
                ),
            )
            enqueue_tools(
                llm,
                ToolCall(
                    id="runtime",
                    name="run_diagnostic_command",
                    arguments={"command": ["python", "--version"]},
                ),
            )
            if docker:
                enqueue_tools(
                    llm,
                    ToolCall(
                        id="missing-runner",
                        name="run_test_command",
                        arguments={"command": ["pytest", "test_app.py"]},
                    ),
                )
            enqueue_tools(
                llm,
                ToolCall(
                    id="write-test",
                    name="write_test_file",
                    arguments={
                        "file_path": "test_app.py",
                        "old_str": "",
                        "new_str": (
                            "import unittest\nfrom app import value\n\nclass ValueTest(unittest.TestCase):\n"
                            "    def test_value(self):\n        self.assertEqual(value(), 2)\n"
                        ),
                    },
                ),
            )
        enqueue_tools(
            llm,
            ToolCall(
                id="test",
                name="run_test_command",
                arguments={
                    "command": ["python", "-B", "-m", "unittest", "discover", "-v"],
                },
            ),
        )
        llm.enqueue_text(json.dumps({"status": "COMPLETED", "content": "Test report"}))
        failed = correction and attempt == 1
        llm.enqueue_text(
            json.dumps(
                {
                    "verdict": "CHANGES_REQUESTED" if failed else "APPROVED",
                    "summary": "Review report",
                    "content": "Check value()",
                    "blocking_issues": ["value() must return 2"] if failed else [],
                }
            )
        )
    # Exercise the production CLI composition and Orchestrator; only model IO is scripted.
    args = argparse.Namespace(
        repo=str(repo),
        output=str(output),
        plan=None,
        planner=None,
        image="python:3.12-slim",
        stage_timeout=60,
        request="Return 2",
        base_ref=None if folder else "HEAD",
    )
    with (
        patch("oswald.core.llm.adapters.litellm_adapter.LiteLLMAdapter", return_value=llm),
        patch(
            "oswald.core.services.runtime.DockerSandboxRuntime",
            side_effect=sandbox,
        ),
    ):
        if interactive:
            previous_logging = structlog.get_config()
            events: list[Project | AttemptProgress | LogEvent] = []
            execution = LocalExecution(
                RuntimeOptions(repo, output, image="python:3.12-slim", network_disabled=False)
            )
            initial = await execution.submit("Return 2", events.append)
            assert initial.state == "Awaiting clarification" and initial.clarification
            assert initial.clarification.questions == questions
            run_id = initial.clarification.run_id
            report = RunResult.model_validate_json(Path(initial.report).read_text())
            assert report.status == "STOPPED"
            assert not runtimes and llm.call_count == 1
            assert not Path(report.workspace_root).exists()
            if folder:
                # Resume must restore the original baseline even from another folder.
                (repo / "app.py").write_text("def value():\n    return 999\n")
            # Select the saved repository and base even if defaults changed between invocations.
            different_repo = tmp_path / "different"
            different_repo.mkdir()
            subprocess.run([git, "init", str(different_repo)], capture_output=True, check=True)  # noqa: S603
            execution = LocalExecution(RuntimeOptions(different_repo, output, image="unused:new"))
            if folder:
                baseline = Path(initial.report).parent / "baseline"
                moved = baseline.with_name("backup")
                baseline.rename(moved)
                with pytest.raises(ExecutionError, match="saved folder baseline is missing"):
                    await execution.resume(run_id, events.append)
                assert (
                    await run(
                        argparse.Namespace(
                            **(vars(args) | {"request": "continue", "task_id": run_id})
                        )
                    )
                    == 1
                )
                assert (
                    "saved folder baseline is missing"
                    in json.loads(capsys.readouterr().out)["reason"]
                )
                moved.rename(baseline)
            reopened = await execution.resume(run_id, events.append)
            assert reopened.clarification == initial.clarification
            assert llm.call_count == 1
            partial = await execution.resume(
                run_id,
                events.append,
                answers=(Answer(questions[0], "One attempt"), Answer(questions[1], None)),
            )
            assert partial.clarification and partial.clarification.questions == questions[1:]
            assert llm.call_count == 2 and not runtimes
            assert {request.model for request in llm.requests} == {"fake/planner"}
            assert '"status": "unanswered"' in llm.requests[1].messages[1].content
            ready = await execution.resume(
                run_id,
                events.append,
                answers=(Answer(questions[1], "Wrong return value"),),
            )
            assert ready.state == "Awaiting plan approval" and ready.plan is not None
            assert not runtimes and llm.call_count == 4
            final = await execution.resume(
                run_id,
                events.append,
                approval_token=ready.plan.approval_token,
            )
            assert final.state == "Succeeded" and final.report == initial.report
            assert final.patch and runtimes[0].config.image == "python:3.12-slim"
            assert final.review is not None, final.review_error
            assert {file.destination for file in final.review.files} == {"app.py", "test_app.py"}
            assert not runtimes[0].config.network_disabled
            assert any(isinstance(e, AttemptProgress) and e.stage == "coder" for e in events)
            assert structlog.get_config() == previous_logging
            captured = capsys.readouterr()
            assert captured.out == captured.err == ""
            code, printed = 0, None
        else:
            assert await run(args) == 3
            preview = capsys.readouterr()
            pending = json.loads(preview.out)
            assert pending["input_required"] == "plan_approval"
            assert "PLANNER" in preview.err and not runtimes and llm.call_count == 2
            code = await run(
                argparse.Namespace(
                    **(
                        vars(args)
                        | {
                            "request": "continue",
                            "task_id": pending["task_id"],
                            "approve": pending["plan"]["approval_token"],
                        }
                    )
                )
            )
            captured = capsys.readouterr()
            printed = json.loads(captured.out)
            assert printed["status"] == "SUCCEEDED"
            assert "network_disabled" not in printed
            assert "CODER" in captured.err and "REVIEWER" in captured.err
            assert "tool_calls=" in captured.err and "tokens=" in captured.err
    entries = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert entries[-1]["event"] == "run.completed"
    assert entries[-1]["tests_run"] == 1 and entries[-1]["tests_failed"] == 0
    assert entries[-1]["verdict"] == "APPROVED"
    manifest = next(output.glob("*/run.json"))
    result = RunResult.model_validate_json(manifest.read_text())
    assert code == 0 and result.status == "SUCCEEDED", result.reason
    assert result.workspace_kind == ("folder" if folder else "git")
    assert result.repo_path == str(repo)
    assert result.attempts == len(edits)
    requests = llm.requests[2:] if interactive else llm.requests
    assert result.metrics.llm_calls == len(requests) - 2
    assert result.metrics.tool_calls == 5 + int(docker) + (2 if correction else 0)
    assert result.metrics.tokens_in is not None and result.metrics.tokens_in > 0
    assert result.metrics.tokens_out is not None and result.metrics.tokens_out > 0
    assert len(result.metrics.agents) == (7 if correction else 4)
    assert [a.agent for a in result.metrics.agents].count("setup") == 1
    assert result.environment and result.environment.python_runner == "unittest"
    if printed is not None:
        assert printed["metrics"] == result.metrics.model_dump()
    for key in ("tokens_in", "tokens_out", "tool_calls", "llm_calls"):
        assert entries[-1][key] == getattr(result.metrics, key)
    completed = [
        entry
        for entry in entries
        if entry["event"]
        in {
            "agent.completed",
            "agent.failed",
            "agent.stopped",
        }
    ]
    assert len(completed) == len(result.metrics.agents) + (3 if interactive else 1)
    assert [r.model for r in requests[:2]] == ["fake/planner", "fake/planner"]
    inspected = next(m.content for m in requests[1].messages if m.tool_call_id == "inspect")
    assert "return 1" in inspected and "999" not in inspected
    assert result.base_commit in requests[0].messages[1].content
    assert "Return 2" in requests[0].messages[1].content
    assert {r.model for r in requests} == {
        "fake/planner",
        "fake/coder",
        "fake/tester",
        "fake/reviewer",
    }
    assert {t.name for t in requests[0].tools} == {
        "read_file_range",
        "search_code",
        "list_files",
        "read_symbol",
        "get_file_summary",
        "list_installed_packages",
    }
    spec = await store.load_latest(result.task_id, "spec", PlanSpec)
    assert spec.task_id == result.task_id and spec.tasks[0].target_file == "app.py"
    coder_requests = [r for r in requests if r.model == "fake/coder"]
    assert "Tester authors and runs those" in coder_requests[0].messages[1].content
    authorized = (
        coder_requests[0]
        .messages[1]
        .content.split("## Authorized Target Files")[1]
        .split("## Planned Tasks")[0]
    )
    assert "test_app.py" not in authorized
    if correction:
        assert "Fix Loop Findings" in coder_requests[2].messages[1].content
    review_request = next(r for r in reversed(requests) if r.model == "fake/reviewer")
    assert "test_app.py" in json.loads(review_request.messages[1].content)["changes"]["diff"]
    assert any(m.role == Role.TOOL for m in requests[1].messages)
    tests = await store.load_latest(result.task_id, "test_results", TestResults)
    assert (
        tests.passed
        and tests.tests_run == 1
        and "test_value" in tests.output
        and "OK" in tests.output
    )
    final_patch = Path(result.patch_path).read_text()
    assert "+    return 2" in final_patch and "test_app.py" in final_patch
    assert not Path(result.workspace_root).exists()
    assert runtimes[0].config.workspace_path == Path(result.workspace_root)
    assert not await runtimes[0].is_running()
    source_value = 1 if folder and not interactive else 999
    assert (repo / "app.py").read_text() == f"def value():\n    return {source_value}\n"
    # Restore only our fixture's intentional dirty change to check applicability to base.
    (repo / "app.py").write_text("def value():\n    return 1\n")
    subprocess.run(  # noqa: S603
        [git, "apply", "--check", result.patch_path],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    if folder:
        assert not (repo / ".git").exists()
        baseline = manifest.parent / "baseline"
        assert (baseline / ".git").is_dir()
        tree = subprocess.run(  # noqa: S603
            [git, "ls-tree", "-r", "--name-only", result.base_commit],
            cwd=baseline,
            capture_output=True,
            check=True,
        )
        assert set(tree.stdout.splitlines()) == {
            b".gitattributes",
            b".gitignore",
            b"app.py",
            b"example.txt",
        }
        original = subprocess.run(  # noqa: S603
            [git, "show", f"{result.base_commit}:example.txt"],
            cwd=baseline,
            capture_output=True,
            check=True,
        )
        assert original.stdout == b"original\r\n"
    branches = subprocess.run(  # noqa: S603
        [git, "branch", "--list", "oswald/task-*"],
        cwd=manifest.parent / "baseline" if folder else repo,
        capture_output=True,
        check=True,
    )
    assert not branches.stdout.strip()
    if docker:
        assert list((output / result.task_id / "logs").glob("*.log"))
