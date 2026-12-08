"""Unit tests for per-criterion verification outcomes and review handoff (Issue #88)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oswald.core.agents.reviewer import ReviewerAgent, ReviewerInput
from oswald.core.agents.tester import TesterAgent, TesterInput
from oswald.core.artifacts.models import (
    CodeChanges,
    CriterionCheckEvidence,
    PlanSpec,
    TaskItem,
    TestResults,
)
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMResponse, StopReason, ToolCall
from oswald.core.sandbox.fake import FakeSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig


def _make_spec(criteria: list[str]) -> PlanSpec:
    return PlanSpec(
        task_id="task-crit-1",
        summary="Implement input validation and error handling",
        target_files=["src/app.py"],
        tasks=[
            TaskItem(
                step=1,
                description="Add validation",
                target_file="src/app.py",
                action="modify",
            )
        ],
        acceptance_criteria=criteria,
        content="# Spec\nImplement validation.",
    )


def _make_changes() -> CodeChanges:
    return CodeChanges(
        task_id="task-crit-1",
        status="COMPLETED",
        summary="Added validate",
        modified_files=["src/app.py"],
        diff="--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1,2 @@\n+def validate(x): return x > 0\n",
        content="# Changes\nAdded validate.",
    )


@pytest.mark.asyncio
async def test_two_criteria_one_exercised_reports_other_unverified_despite_green_suite(
    tmp_path: Path,
) -> None:
    """Acceptance criterion 1: unexercised criterion is UNVERIFIED even when suite passes."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )

    spec = _make_spec(["Validates positive numbers", "Rejects negative numbers with ValueError"])
    changes = _make_changes()

    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="task-crit-1", workspace_path=tmp_path))
    await sandbox.start()
    sandbox.queue_response(stdout="1 passed in 0.01s\n", exit_code=0)
    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
        )
    )
    llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "criterion_outcomes": [
                    {
                        "criterion": "Validates positive numbers",
                        "outcome": "VERIFIED",
                        "baseline_checks": ["tests/test_app.py::test_ok"],
                        "generated_checks": [],
                        "evidence": "Positive input passes.",
                    }
                ],
                "content": "# Test Results\n## Summary\n1 passed.",
            }
        )
    )

    tester = TesterAgent(llm=llm, sandbox=sandbox, model="gpt-4o-mini", workspace_root=tmp_path)
    result = await tester.run(TesterInput(task_id="task-crit-1", spec=spec, changes=changes))

    assert result.passed is True
    assert len(result.criterion_outcomes) == 2
    by_crit = {item.criterion: item for item in result.criterion_outcomes}
    assert by_crit["Validates positive numbers"].outcome == "VERIFIED"
    assert by_crit["Validates positive numbers"].baseline_checks == ["tests/test_app.py::test_ok"]
    assert by_crit["Rejects negative numbers with ValueError"].outcome == "UNVERIFIED"
    assert by_crit["Rejects negative numbers with ValueError"].unverified_reason
    assert "## Acceptance Criteria Verification" in result.content


@pytest.mark.asyncio
async def test_representative_change_tracks_failure_boundary_regression_and_gaps(
    tmp_path: Path,
) -> None:
    """Acceptance criterion 2: failure, boundary, regression cases or explicit gaps are recorded."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(
        "def test_ok(): assert True\n", encoding="utf-8"
    )

    spec = _make_spec(["Handles boundary and negative inputs"])
    changes = _make_changes()

    sandbox = FakeSandboxRuntime(SandboxConfig(task_id="task-crit-1", workspace_path=tmp_path))
    await sandbox.start()
    sandbox.queue_response(stdout="1 passed in 0.01s\n", exit_code=0)
    llm = FakeLLMClient()
    llm.enqueue(
        LLMResponse(
            content="",
            stop_reason=StopReason.TOOL_USE,
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="run_test_command",
                    arguments={"command": ["pytest", "tests/test_app.py"]},
                )
            ],
        )
    )
    llm.enqueue_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "criterion_outcomes": [
                    {
                        "criterion": "Handles boundary and negative inputs",
                        "outcome": "VERIFIED",
                        "baseline_checks": ["tests/test_app.py::test_existing"],
                        "generated_checks": ["tests/test_app.py::test_zero_boundary"],
                        "evidence": "Zero and negative inputs tested.",
                        "failure_cases": ["test_negative_raises"],
                        "boundary_cases": ["test_zero_boundary"],
                        "regression_cases": [],
                        "missing_case_gaps": ["No regression test for legacy float inputs"],
                    }
                ],
                "content": "# Test Results\n## Summary\n2 passed.",
            }
        )
    )

    tester = TesterAgent(llm=llm, sandbox=sandbox, model="gpt-4o-mini", workspace_root=tmp_path)
    result = await tester.run(TesterInput(task_id="task-crit-1", spec=spec, changes=changes))

    outcome = result.criterion_outcomes[0]
    assert outcome.failure_cases == ["test_negative_raises"]
    assert outcome.boundary_cases == ["test_zero_boundary"]
    assert outcome.regression_cases == []
    assert outcome.missing_case_gaps == ["No regression test for legacy float inputs"]
    assert "Missing case gaps: No regression test for legacy float inputs" in result.content


@pytest.mark.asyncio
async def test_final_report_identifies_checks_and_review_findings_per_criterion() -> None:
    """Acceptance criterion 3: ReviewVerdict identifies checks and findings per criterion."""
    spec = _make_spec(["Validates positive numbers", "Rejects negative numbers"])
    changes = _make_changes()
    test_results = TestResults(
        task_id="task-crit-1",
        passed=True,
        exit_code=0,
        tests_run=1,
        tests_failed=0,
        content="# Test Results\n1 passed.",
        criterion_outcomes=[
            CriterionCheckEvidence(
                criterion="Validates positive numbers",
                outcome="VERIFIED",
                checks=["tests/test_app.py::test_positive"],
                evidence="Positive input returns True.",
            ),
            CriterionCheckEvidence(
                criterion="Rejects negative numbers",
                outcome="UNVERIFIED",
                unverified_reason="Not exercised by any reported test check.",
            ),
        ],
    )

    llm = FakeLLMClient()
    llm.enqueue_text(
        json.dumps(
            {
                "verdict": "CHANGES_REQUESTED",
                "summary": "Negative number criterion is unverified.",
                "blocking_issues": ["Rejects negative numbers has no test evidence."],
                "criterion_findings": [
                    {
                        "criterion": "Validates positive numbers",
                        "outcome": "VERIFIED",
                        "checks": ["tests/test_app.py::test_positive"],
                        "findings": ["Covered by generated unit test."],
                        "gaps": [],
                    },
                    {
                        "criterion": "Rejects negative numbers",
                        "outcome": "UNVERIFIED",
                        "checks": [],
                        "findings": ["Missing negative-case test."],
                        "gaps": ["Not exercised by any reported test check."],
                    },
                ],
                "content": "# Review\nNeeds negative test.",
            }
        )
    )

    reviewer = ReviewerAgent(llm=llm, model="gpt-4o-mini")
    verdict = await reviewer.run(
        ReviewerInput(task_id="task-crit-1", spec=spec, changes=changes, test_results=test_results)
    )

    assert len(verdict.criterion_findings) == 2
    by_crit = {item.criterion: item for item in verdict.criterion_findings}
    assert by_crit["Validates positive numbers"].checks == ["tests/test_app.py::test_positive"]
    assert by_crit["Validates positive numbers"].findings == ["Covered by generated unit test."]
    assert by_crit["Rejects negative numbers"].outcome == "UNVERIFIED"
    assert by_crit["Rejects negative numbers"].findings == ["Missing negative-case test."]
    assert "## Acceptance Criteria" in verdict.content
    assert "tests/test_app.py::test_positive" in verdict.content
