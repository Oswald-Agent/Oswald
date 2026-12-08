"""Unit tests for read-only review of pipeline artifacts."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from oswald.core.agents import (
    BudgetExceededError,
    CoderAgent,
    CoderInput,
    InMemoryEventSink,
    ReviewerAgent,
    ReviewerInput,
    TesterAgent,
    TesterInput,
)
from oswald.core.artifacts import (
    CodeChanges,
    FileSystemArtifactStore,
    PlanSpec,
    Provenance,
    ReviewVerdict,
    ReviewVerdictStatus,
    TaskItem,
    TestResults,
)
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.exceptions import LLMProviderError
from oswald.core.llm.types import LLMResponse, Role, StopReason, ToolCall
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig
from oswald.core.vcs.workspace import FakeWorkspaceDiff


@pytest.fixture
def review_inputs() -> tuple[PlanSpec, CodeChanges, TestResults]:
    """Provide a consistent plan, implementation, and passing test report."""
    return (
        PlanSpec(
            task_id="task-001",
            summary="Add a health check",
            target_files=["src/health.py"],
            tasks=[
                TaskItem(
                    step=1, description="Add health", target_file="src/health.py", action="create"
                )
            ],
            acceptance_criteria=["Health check returns ok"],
            content="# Specification\nReturn ok from health().",
        ),
        CodeChanges(
            task_id="task-001",
            summary="Added health()",
            modified_files=["src/health.py"],
            diff="--- /dev/null\n+++ b/src/health.py\n@@ -0,0 +1,2 @@\n+def health():\n+    return 'ok'",
            content="# Changes\nAdded the health check.",
            deviations=["Used the existing health module"],
            known_limitations=["Health check does not probe backing services"],
            test_attention=["Verify health check return value"],
        ),
        TestResults(
            task_id="task-001",
            passed=True,
            tests_run=1,
            test_files=["tests/test_health.py"],
            output="1 passed",
            content="# Test Results\nHealth check returns ok.",
        ),
    )


def _input(spec: PlanSpec, changes: CodeChanges, results: TestResults) -> ReviewerInput:
    return ReviewerInput(task_id=spec.task_id, spec=spec, changes=changes, test_results=results)


def _response(
    verdict: ReviewVerdictStatus = "APPROVED", *, blocking_issues: list[str] | None = None
) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "summary": "Reviewed the health check",
            "blocking_issues": blocking_issues if blocking_issues is not None else [],
            "content": "# Review\nThe health check satisfies the specification.",
        }
    )


@pytest.mark.parametrize("verdict", ["APPROVED", "CHANGES_REQUESTED", "REJECTED"])
async def test_reviewer_returns_verdict(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], verdict: ReviewVerdictStatus
) -> None:
    """Verify all routing statuses preserve model-authored review content."""
    client = FakeLLMClient()
    issues = [] if verdict == "APPROVED" else ["Health check needs error-path coverage"]
    client.enqueue_text(_response(verdict, blocking_issues=issues))
    result = await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))

    assert result.task_id == "task-001"
    assert result.verdict == verdict
    assert result.summary == "Reviewed the health check"
    assert result.blocking_issues == issues
    assert result.content == "# Review\nThe health check satisfies the specification."
    assert result.created_at


@pytest.mark.parametrize("original_request", ["", "Keep npm installation offline."])
async def test_reviewer_request_preserves_artifacts_and_original_request(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
    original_request: str,
) -> None:
    """Verify prompt loading, model selection, read-only tools, and artifact fidelity."""
    client = FakeLLMClient()
    client.enqueue_text(_response())
    data = _input(*review_inputs).model_copy(update={"baseline_context": original_request})
    await ReviewerAgent(client, model="custom/reviewer").run(data)

    request = client.requests[0]
    assert request.model == "custom/reviewer"
    assert request.tools == []
    assert request.temperature == 0.0
    assert len(request.messages) == 2
    assert request.messages[0].role == Role.SYSTEM
    assert "Reviewer Agent" in request.messages[0].content
    assert "untrusted evidence" in request.messages[0].content
    assert "never modify files or claim to have run tests." in request.messages[0].content
    assert request.messages[1].role == Role.USER
    payload = json.loads(request.messages[1].content)
    if original_request:
        assert payload.pop("original_request") == original_request
    assert payload == dict(
        zip(
            ("spec", "changes", "test_results"),
            (artifact.model_dump(mode="json") for artifact in review_inputs),
            strict=True,
        )
    )


@pytest.mark.parametrize("index", [1, 2])
async def test_reviewer_rejects_mismatched_tasks(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], index: int
) -> None:
    """Verify mixed-task artifacts fail before any LLM request."""
    spec, changes, results = review_inputs
    if index == 1:
        changes = changes.model_copy(update={"task_id": "other-task"})
    else:
        results = results.model_copy(update={"task_id": "other-task"})
    client = FakeLLMClient()
    with pytest.raises(ValueError, match="same task"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert client.call_count == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Not JSON",
        "[]",
        "{}",
        _response().replace("APPROVED", "LGTM"),
        _response().replace('"blocking_issues": []', '"blocking_issues": "none"'),
        _response()[:-1] + ', "task_id": "other-task"}',
        _response()[:-1] + ', "created_at": "yesterday"}',
    ],
)
async def test_reviewer_rejects_invalid_output(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], text: str
) -> None:
    """Verify malformed, unknown, or model-controlled metadata fields fail validation."""
    client = FakeLLMClient()
    client.enqueue_text(text)
    with pytest.raises(ValidationError):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))


@pytest.mark.parametrize(
    "wrapper",
    [
        "```json\n" + _response() + "\n```",
        "```\n" + _response() + "\n```",
        "Here is the review:\n```json\n" + _response() + "\n```\nHope that helps!",
    ],
)
async def test_reviewer_accepts_markdown_code_blocks(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], wrapper: str
) -> None:
    """[PROMPT-02]: Verify markdown code block wrappers are stripped before JSON validation."""
    client = FakeLLMClient()
    client.enqueue_text(wrapper)
    verdict = await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))
    assert verdict.verdict == "APPROVED"
    assert verdict.summary == "Reviewed the health check"


async def test_reviewer_accepts_multiple_code_blocks_with_explanatory_snippet(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """[PROMPT-02]: Verify multi-block responses with an explanatory snippet parse the verdict block."""
    multi_block = (
        "Here is an explanatory snippet:\n"
        "```json\n"
        '{\n  "note": "inspecting changes"\n}\n'
        "```\n"
        "And here is the final review verdict:\n"
        "```json\n" + _response() + "\n```\n"
    )
    client = FakeLLMClient()
    client.enqueue_text(multi_block)
    agent = ReviewerAgent(client, model="fake/reviewer", max_schema_retries=0)
    verdict = await agent.run(_input(*review_inputs))
    assert verdict.verdict == "APPROVED"
    assert verdict.summary == "Reviewed the health check"
    assert client.call_count == 1


async def test_reviewer_recovers_via_schema_retry(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """[PROMPT-02]: Verify Reviewer prompts the model on schema failure and recovers on retry."""
    client = FakeLLMClient()
    # Turn 1: Invalid schema
    client.enqueue_text("I cannot provide JSON yet")
    # Turn 2: Recovered with valid schema
    client.enqueue_text(_response())

    agent = ReviewerAgent(client, model="fake/reviewer", max_schema_retries=2)
    verdict = await agent.run(_input(*review_inputs))
    assert verdict.verdict == "APPROVED"
    assert client.call_count == 2
    # Verify retry prompt was sent
    retry_msg = client.requests[1].messages[-1].content
    assert "validation failed" in retry_msg


async def test_reviewer_fails_after_exhausting_schema_retries(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """[PROMPT-02]: Verify ValidationError is raised when schema retries are exhausted."""
    client = FakeLLMClient()
    client.enqueue_text("invalid 1")
    client.enqueue_text("invalid 2")

    agent = ReviewerAgent(client, model="fake/reviewer", max_schema_retries=1)
    with pytest.raises(ValidationError):
        await agent.run(_input(*review_inputs))
    assert client.call_count == 2


@pytest.mark.parametrize(
    "reason", [reason for reason in StopReason if reason != StopReason.END_TURN]
)
async def test_reviewer_rejects_incomplete_completion(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], reason: StopReason
) -> None:
    """Verify even valid-looking JSON cannot approve an incomplete response."""
    client = FakeLLMClient()
    client.enqueue(LLMResponse(content=_response(), stop_reason=reason))
    with pytest.raises(ValueError, match="complete response"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))


async def test_reviewer_rejects_tool_calls(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify tool calls are never executed or accepted as a review."""
    client = FakeLLMClient()
    client.enqueue(
        LLMResponse(
            content=_response(),
            tool_calls=[ToolCall(id="call-001", name="shell", arguments={"command": "pytest"})],
        )
    )
    with pytest.raises(ValueError, match="without tool calls"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))


@pytest.mark.parametrize(
    ("verdict", "issues"),
    [("APPROVED", ["A blocking defect"]), ("CHANGES_REQUESTED", []), ("REJECTED", [])],
)
async def test_reviewer_rejects_inconsistent_verdict(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
    verdict: ReviewVerdictStatus,
    issues: list[str],
) -> None:
    """Verify routing decisions agree with their blocking issue lists."""
    client = FakeLLMClient()
    client.enqueue_text(_response(verdict, blocking_issues=issues))
    with pytest.raises(ValueError, match="blocking issues"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))


@pytest.mark.parametrize("field", ["summary", "content", "blocking_issues"])
async def test_reviewer_rejects_blank_text(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], field: str
) -> None:
    """Verify whitespace cannot substitute for review findings."""
    payload = json.loads(_response("CHANGES_REQUESTED", blocking_issues=["Missing coverage"]))
    payload[field] = [" \n"] if field == "blocking_issues" else " \n"
    client = FakeLLMClient()
    client.enqueue_text(json.dumps(payload))
    with pytest.raises(ValueError, match="blank"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))


@pytest.mark.parametrize("field", ["passed", "execution_error", "exit_code", "tests_failed"])
async def test_reviewer_cannot_approve_failing_tests(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], field: str
) -> None:
    """Verify each deterministic failure signal coerces approval to CHANGES_REQUESTED."""
    spec, changes, results = review_inputs
    results = results.model_copy(
        update={
            field: False if field == "passed" else ("crash" if field == "execution_error" else 1)
        }
    )
    client = FakeLLMClient()
    client.enqueue_text(_response())
    verdict = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert verdict.verdict == "CHANGES_REQUESTED"
    assert "Changes cannot be approved while tests fail" in verdict.blocking_issues


@pytest.mark.parametrize("field", ["has_open_questions", "open_questions"])
async def test_reviewer_cannot_approve_open_questions(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], field: str
) -> None:
    """Verify unresolved planning questions block approval."""
    spec, changes, results = review_inputs
    spec = spec.model_copy(
        update={field: True if field == "has_open_questions" else ["Which API?"]}
    )
    client = FakeLLMClient()
    client.enqueue_text(_response())
    with pytest.raises(ValueError, match="open questions"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))


async def test_reviewer_cannot_approve_out_of_scope_changes(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify the specification's file whitelist is enforced on approval."""
    spec, changes, results = review_inputs
    changes = changes.model_copy(update={"modified_files": ["src/unrelated.py"]})
    client = FakeLLMClient()
    client.enqueue_text(_response())
    with pytest.raises(ValueError, match="outside the specification"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))


async def test_reviewer_can_request_changes_for_failing_tests(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify failing evidence can still produce an actionable review artifact."""
    spec, changes, results = review_inputs
    results = results.model_copy(update={"passed": False, "exit_code": 1, "tests_failed": 1})
    client = FakeLLMClient()
    client.enqueue_text(_response("CHANGES_REQUESTED", blocking_issues=["Fix the failing test"]))
    result = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert result.verdict == "CHANGES_REQUESTED"


async def test_reviewer_propagates_provider_errors(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify provider failures cannot become approval artifacts or silent retries."""
    client = FakeLLMClient()
    error = LLMProviderError("Provider unavailable", model="fake/reviewer")
    client.enqueue(error)
    with pytest.raises(LLMProviderError) as exc_info:
        await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))
    assert exc_info.value is error
    assert client.call_count == 1


@pytest.mark.parametrize("model", ["", " \n"])
def test_reviewer_requires_model(model: str) -> None:
    """Verify an empty model identifier fails before a request is attempted."""
    with pytest.raises(ValueError, match="model must not be blank"):
        ReviewerAgent(FakeLLMClient(), model=model)


async def test_reviewer_artifact_roundtrip(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], tmp_path: Path
) -> None:
    """Verify the review uses the current asynchronous, versioned artifact store."""
    client = FakeLLMClient()
    client.enqueue_text(_response())
    result = await ReviewerAgent(client, model="fake/reviewer").run(_input(*review_inputs))
    store = FileSystemArtifactStore(tmp_path)
    ref = await store.save(result.task_id, "review", result)

    assert await store.load(ref, ReviewVerdict) == result
    assert await store.load_latest(result.task_id, "review", ReviewVerdict) == result
    assert await store.history(result.task_id, "review") == [ref]


async def test_reviewer_resets_context_between_runs(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify a reused agent never forwards a previous review conversation."""
    client = FakeLLMClient()
    client.enqueue_text(_response("CHANGES_REQUESTED", blocking_issues=["Add coverage"]))
    client.enqueue_text(_response())
    agent = ReviewerAgent(client, model="fake/reviewer")

    first = await agent.run(_input(*review_inputs))
    second = await agent.run(_input(*review_inputs))

    assert first.verdict == "CHANGES_REQUESTED"
    assert second.verdict == "APPROVED"
    assert client.requests[0] == client.requests[1]


async def test_reviewer_uses_shared_budget_guard(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify the same budget protocol used by Coder and Tester gates LLM work."""

    class ExhaustedBudget:
        def check(self, task_id: str, est_tokens: int = 0) -> None:
            raise BudgetExceededError(f"Budget exhausted for {task_id}")

    client = FakeLLMClient()
    agent = ReviewerAgent(client, model="fake/reviewer", budget_guard=ExhaustedBudget())
    with pytest.raises(BudgetExceededError, match="task-001"):
        await agent.run(_input(*review_inputs))
    assert client.call_count == 0


async def test_reviewer_emits_shared_events(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify reviewer telemetry preserves task, attempt, usage, and routing status."""
    client = FakeLLMClient()
    client.enqueue_text(_response())
    sink = InMemoryEventSink()
    data = _input(*review_inputs).model_copy(update={"attempt": 3})
    await ReviewerAgent(client, model="fake/reviewer", event_sink=sink).run(data)

    assert [event.event_type for event in sink.events] == [
        "reviewer.started",
        "reviewer.llm_completion",
        "reviewer.completed",
    ]
    assert all(event.agent == "reviewer" for event in sink.events)
    assert all(event.task_id == data.task_id and event.attempt == 3 for event in sink.events)
    assert sink.events[1].payload["tokens"]["total_tokens"] > 0
    assert sink.events[2].payload == {"verdict": "APPROVED", "blocking_issues": []}


async def test_reviewer_rejects_outer_task_mismatch(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify the orchestration task identifier must also match every artifact."""
    client = FakeLLMClient()
    data = _input(*review_inputs).model_copy(update={"task_id": "other-task"})
    with pytest.raises(ValueError, match="same task"):
        await ReviewerAgent(client, model="fake/reviewer").run(data)
    assert client.call_count == 0


def test_reviewer_input_is_frozen_and_validated(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify ReviewerInput follows the immutable agent input convention."""
    data = _input(*review_inputs)
    with pytest.raises(ValidationError):
        data.attempt = 2
    for update in ({"attempt": 0}, {"scratchpad": "upstream conversation"}):
        with pytest.raises(ValidationError):
            ReviewerInput.model_validate({**data.model_dump(), **update})


async def test_reviewer_custom_prompt(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], tmp_path: Path
) -> None:
    """Verify the shared prompt_path constructor convention."""
    prompt = tmp_path / "custom.md"
    prompt.write_text("Custom review instructions", encoding="utf-8")
    client = FakeLLMClient()
    client.enqueue_text(_response())
    await ReviewerAgent(client, model="fake/reviewer", prompt_path=prompt).run(
        _input(*review_inputs)
    )
    assert client.requests[0].messages[0].content == "Custom review instructions"


async def test_reviewer_missing_prompt_fails_closed(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], tmp_path: Path
) -> None:
    """Verify a missing system prompt cannot silently remove review rules."""
    client = FakeLLMClient()
    agent = ReviewerAgent(client, model="fake/reviewer", prompt_path=tmp_path / "missing.md")
    with pytest.raises(FileNotFoundError):
        await agent.run(_input(*review_inputs))
    assert client.call_count == 0


@pytest.mark.parametrize("verdict", ["APPROVED", "CHANGES_REQUESTED"])
async def test_reviewer_handles_coder_escalation(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults], verdict: ReviewVerdictStatus
) -> None:
    """Verify an escalated Coder artifact cannot pass review, even with passing tests."""
    spec, _, results = review_inputs
    changes = CodeChanges(
        task_id=spec.task_id,
        status="ESCALATED",
        summary="Implementation stopped",
        escalation="Scope violation",
        content="# Escalation",
    )
    client = FakeLLMClient()
    client.enqueue_text(
        _response(verdict, blocking_issues=[] if verdict == "APPROVED" else ["Resolve escalation"])
    )
    agent = ReviewerAgent(client, model="fake/reviewer")
    if verdict == "APPROVED":
        with pytest.raises(ValueError, match="escalated"):
            await agent.run(_input(spec, changes, results))
    else:
        result = await agent.run(_input(spec, changes, results))
        assert result.verdict == "CHANGES_REQUESTED"


async def test_reviewer_matches_coder_path_normalization(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify Coder-normalized relative paths remain within the plan's scope."""
    spec, changes, results = review_inputs
    spec = spec.model_copy(update={"target_files": [" ./src/health.py "]})
    client = FakeLLMClient()
    client.enqueue_text(_response())
    result = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert result.verdict == "APPROVED"


@pytest.mark.parametrize("test_exit_code", [0, 1])
async def test_coder_tester_reviewer_handoff(tmp_path: Path, test_exit_code: int) -> None:
    """Exercise real Coder/Tester artifact production before read-only review."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("def health():\n    return 'ok'\n", encoding="utf-8")
    spec = PlanSpec(
        task_id="handoff-1",
        summary="Add health check",
        target_files=["app.py"],
        acceptance_criteria=["health returns ok"],
        content="# Specification\nReturn ok.",
    )
    sandbox = FakeSandboxRuntime(SandboxConfig(task_id=spec.task_id, workspace_path=workspace))
    sink = InMemoryEventSink()
    coder_llm = FakeLLMClient()
    coder_llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "summary": "Added health",
                "content": "# Changes",
                "test_attention": ["Verify health returns ok"],
            }
        )
    )
    coder = CoderAgent(
        llm=coder_llm,
        sandbox=sandbox,
        workspace_root=workspace,
        event_sink=sink,
        workspace_diff=FakeWorkspaceDiff(
            diff="--- a/app.py\n+++ b/app.py\n@@ -0,0 +1,2 @@\n+def health():\n+    return 'ok'",
            changed_files=["app.py"],
        ),
    )
    changes = await coder.run(CoderInput(task_id=spec.task_id, spec=spec))
    assert changes.status == "COMPLETED"

    tester_llm = FakeLLMClient()
    tester_llm.enqueue(
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="test-call",
                    name="run_test_command",
                    arguments={"command": ["pytest"]},
                )
            ]
        )
    )
    tester_llm.enqueue_text(json.dumps({"status": "COMPLETED", "content": "# Test Report"}))
    sandbox.queue_response(
        exit_code=test_exit_code, stdout="1 passed" if test_exit_code == 0 else "1 failed"
    )
    async with sandbox:
        results = await TesterAgent(
            llm=tester_llm,
            sandbox=sandbox,
            workspace_root=workspace,
            event_sink=sink,
        ).run(TesterInput(task_id=spec.task_id, spec=spec, changes=changes))
    assert results.passed == (test_exit_code == 0)

    before = {p.relative_to(workspace): p.read_bytes() for p in workspace.rglob("*") if p.is_file()}
    commands_before = list(sandbox.executed_commands)
    reviewer_llm = FakeLLMClient()
    expected: ReviewVerdictStatus = "APPROVED" if results.passed else "CHANGES_REQUESTED"
    reviewer_llm.enqueue_text(
        _response(expected, blocking_issues=[] if results.passed else ["Fix failing test"])
    )
    verdict = await ReviewerAgent(reviewer_llm, model="fake/reviewer", event_sink=sink).run(
        _input(spec, changes, results)
    )
    assert verdict.verdict == expected
    assert sandbox.executed_commands == commands_before
    assert {
        p.relative_to(workspace): p.read_bytes() for p in workspace.rglob("*") if p.is_file()
    } == before
    assert {event.agent for event in sink.events} == {"coder", "tester", "reviewer"}
    assert reviewer_llm.requests[0].tools == []

    store = FileSystemArtifactStore(tmp_path / "runs")
    inputs = [
        await store.save(spec.task_id, name, artifact)
        for name, artifact in (
            ("spec", spec),
            ("code_changes", changes),
            ("test_results", results),
        )
    ]
    ref = await store.save(
        spec.task_id,
        "review",
        verdict,
        inputs=inputs,
        produced_by=Provenance(agent="reviewer", model="fake/reviewer"),
    )
    assert await store.load(ref, ReviewVerdict) == verdict


async def test_reviewer_cannot_approve_zero_tests_run(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Verify passed=True with tests_run=0 cannot be rubber-stamped as APPROVED."""
    spec, changes, results = review_inputs
    results = results.model_copy(update={"passed": True, "tests_run": 0})
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    verdict = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert verdict.verdict == "CHANGES_REQUESTED"
    assert "Changes cannot be approved while tests fail" in verdict.blocking_issues


async def test_reviewer_allows_permitted_generated_test_outside_target_files(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Tester-authored tests in test_results.test_files pass without Coder authority."""
    spec, changes, results = review_inputs
    assert "tests/test_health.py" not in spec.target_files
    changes = changes.model_copy(
        update={
            "modified_files": ["src/health.py", "tests/test_health.py"],
            "diff": (
                "diff --git a/src/health.py b/src/health.py\n"
                "--- /dev/null\n+++ b/src/health.py\n@@ -0,0 +1,2 @@\n+def health():\n+    return 'ok'\n"
                "diff --git a/tests/test_health.py b/tests/test_health.py\n"
                "--- /dev/null\n+++ b/tests/test_health.py\n@@ -0,0 +1,2 @@\n+def test_health():\n+    assert True\n"
            ),
        }
    )
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    verdict = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert verdict.verdict == "APPROVED"


@pytest.mark.parametrize(
    ("diff_snippet", "reported_tests"),
    [
        (
            "diff --git a/src/extra.py b/src/extra.py\n"
            "new file mode 100644\n--- /dev/null\n+++ b/src/extra.py\n@@ -0,0 +1 @@\n+x = 1\n",
            ["tests/test_health.py"],
        ),
        (
            "diff --git a/src/other.py b/src/other.py\n"
            "--- a/src/other.py\n+++ b/src/other.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
            ["tests/test_health.py"],
        ),
        (
            "diff --git a/src/removed.py b/src/removed.py\n"
            "deleted file mode 100644\n--- a/src/removed.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n",
            ["tests/test_health.py"],
        ),
        (
            "diff --git a/src/health.py b/src/renamed.py\n"
            "similarity index 100%\nrename from src/health.py\nrename to src/renamed.py\n",
            ["tests/test_health.py"],
        ),
        (
            "diff --git a/tests/test_unreported.py b/tests/test_unreported.py\n"
            "new file mode 100644\n--- /dev/null\n+++ b/tests/test_unreported.py\n@@ -0,0 +1 @@\n+assert True\n",
            ["tests/test_health.py"],
        ),
        (
            "diff --git a/src/sneaky.py b/src/sneaky.py\n"
            "new file mode 100644\n--- /dev/null\n+++ b/src/sneaky.py\n@@ -0,0 +1 @@\n+x = 1\n",
            ["tests/test_health.py", "src/sneaky.py"],
        ),
        (
            "diff --git a/tests/fixtures/data.json b/tests/fixtures/data.json\n"
            '--- a/tests/fixtures/data.json\n+++ b/tests/fixtures/data.json\n@@ -1 +1 @@\n-{}\n+{"a":1}\n',
            ["tests/test_health.py", "tests/fixtures/data.json"],
        ),
    ],
)
async def test_reviewer_rejects_out_of_scope_diff_paths_even_if_omitted_from_modified_files(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
    diff_snippet: str,
    reported_tests: list[str],
) -> None:
    """Every path in the reviewed diff must be authorized before approval."""
    spec, changes, results = review_inputs
    changes = changes.model_copy(update={"diff": changes.diff + "\n" + diff_snippet})
    results = results.model_copy(update={"test_files": reported_tests})
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    with pytest.raises(ValueError, match="outside the specification"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))


async def test_reviewer_rejects_empty_diff_on_approval(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """An empty diff cannot be approved."""
    spec, changes, results = review_inputs
    changes = changes.model_copy(update={"diff": "   ", "modified_files": []})
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    with pytest.raises(ValueError, match="empty code changes"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))


async def test_reviewer_allows_custom_test_root_file_reported_by_tester(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Tester-authored files under a validated custom test_root pass scope check."""
    spec, changes, results = review_inputs
    spec = spec.model_copy(update={"test_roots": ["checks"]})
    changes = changes.model_copy(
        update={
            "modified_files": ["src/health.py", "checks/smoke.py"],
            "diff": (
                "diff --git a/src/health.py b/src/health.py\n"
                "--- /dev/null\n+++ b/src/health.py\n@@ -0,0 +1,2 @@\n+def health():\n+    return 'ok'\n"
                "diff --git a/checks/smoke.py b/checks/smoke.py\n"
                "--- /dev/null\n+++ b/checks/smoke.py\n@@ -0,0 +1,2 @@\n+assert True\n"
            ),
        }
    )
    results = results.model_copy(
        update={
            "test_files": ["checks/smoke.py"],
            "test_roots": ["checks"],
        }
    )
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    verdict = await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))
    assert verdict.verdict == "APPROVED"


async def test_reviewer_rejects_unrecognized_file_without_matching_test_root(
    review_inputs: tuple[PlanSpec, CodeChanges, TestResults],
) -> None:
    """Non-standard path in test_files is rejected if not under test_results.test_roots."""
    spec, changes, results = review_inputs
    changes = changes.model_copy(
        update={
            "modified_files": ["src/health.py", "checks/smoke.py"],
            "diff": (
                changes.diff + "\ndiff --git a/checks/smoke.py b/checks/smoke.py\n"
                "new file mode 100644\n--- /dev/null\n+++ b/checks/smoke.py\n@@ -0,0 +1 @@\n+assert True\n"
            ),
        }
    )
    results = results.model_copy(update={"test_files": ["checks/smoke.py"], "test_roots": []})
    client = FakeLLMClient()
    client.enqueue_text(_response("APPROVED"))
    with pytest.raises(ValueError, match="outside the specification"):
        await ReviewerAgent(client, model="fake/reviewer").run(_input(spec, changes, results))


async def test_tester_records_custom_test_root_for_reviewer_scope(
    tmp_path: Path,
) -> None:
    """TesterAgent propagates validated custom test_root into TestResults.test_roots."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "app.py").write_text("value = 2\n")
    spec = PlanSpec(
        task_id="task-custom-root",
        summary="Update app",
        target_files=["app.py"],
        test_roots=["checks"],
        content="Update app",
    )
    changes = CodeChanges(
        task_id="task-custom-root",
        summary="Updated app.py",
        modified_files=["app.py"],
        diff="diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n",
        content="Updated app.py",
    )
    sandbox = FakeSandboxRuntime(
        SandboxConfig(task_id="task-custom-root", workspace_path=workspace)
    )
    await sandbox.start()
    sandbox.queue_response(exit_code=0, stdout="1 passed in 0.01s\n")

    tester_llm = FakeLLMClient()
    tester_llm.enqueue(
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="write-1",
                    name="write_test_file",
                    arguments={
                        "file_path": "checks/smoke.py",
                        "old_str": "",
                        "new_str": "assert True\n",
                        "test_root": "checks",
                    },
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    tester_llm.enqueue(
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="run-1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "checks/smoke.py"]},
                )
            ],
            stop_reason=StopReason.TOOL_USE,
        )
    )
    tester_llm.enqueue_text(json.dumps({"status": "COMPLETED", "content": "# Tests\nPassed."}))

    test_results = await TesterAgent(tester_llm, sandbox, workspace, model="fake/tester").run(
        TesterInput(task_id="task-custom-root", spec=spec, changes=changes)
    )

    assert test_results.passed is True
    assert test_results.test_files == ["checks/smoke.py"]
    assert test_results.test_roots == ["checks"]

    reviewer_changes = changes.model_copy(
        update={
            "modified_files": ["app.py", "checks/smoke.py"],
            "diff": (
                changes.diff + "\ndiff --git a/checks/smoke.py b/checks/smoke.py\n"
                "new file mode 100644\n--- /dev/null\n+++ b/checks/smoke.py\n@@ -0,0 +1 @@\n+assert True\n"
            ),
        }
    )
    reviewer_llm = FakeLLMClient()
    reviewer_llm.enqueue_text(_response("APPROVED"))
    verdict = await ReviewerAgent(reviewer_llm, model="fake/reviewer").run(
        _input(spec, reviewer_changes, test_results)
    )
    assert verdict.verdict == "APPROVED"
