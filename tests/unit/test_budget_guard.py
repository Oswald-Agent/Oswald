"""Unit tests for TokenAndCostBudgetGuard and agent budget enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from oswald.config import Settings
from oswald.core.agents.budget import (
    BudgetConfig,
    BudgetExceededError,
    NoOpBudgetGuard,
    TokenAndCostBudgetGuard,
    record_budget_usage,
)
from oswald.core.agents.reviewer import ReviewerAgent, ReviewerInput
from oswald.core.artifacts.models import CodeChanges, PlanSpec, TestResults
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMResponse, StopReason, TokenUsage


def test_noop_budget_guard_allows_any_usage() -> None:
    guard = NoOpBudgetGuard()
    guard.check("task-1", est_tokens=1_000_000)


def test_token_budget_enforced_per_task() -> None:
    guard = TokenAndCostBudgetGuard(BudgetConfig(max_tokens=100))
    guard.record("task-a", prompt_tokens=60, completion_tokens=30)
    guard.check("task-a", est_tokens=10)

    # Another task has independent budget
    guard.check("task-b", est_tokens=100)

    with pytest.raises(BudgetExceededError, match="exceeded token budget"):
        guard.check("task-a", est_tokens=11)


def test_cost_budget_enforced_with_model_pricing() -> None:
    guard = TokenAndCostBudgetGuard(
        BudgetConfig(
            max_cost_usd=0.05,
            input_cost_per_million=1.0,
            output_cost_per_million=2.0,
            model_pricing={"custom/expensive": (10.0, 30.0)},
        )
    )
    # 1,000 prompt @ $10/1M ($0.01) + 2,000 completion @ $30/1M ($0.06) = $0.07 > $0.05
    usage = guard.record(
        "task-cost",
        prompt_tokens=1_000,
        completion_tokens=2_000,
        model="custom/expensive",
    )
    assert usage.cost_usd == pytest.approx(0.07)
    with pytest.raises(BudgetExceededError, match="exceeded cost budget"):
        guard.check("task-cost")


def test_budget_guard_from_settings_reads_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASK_MAX_TOKENS", "500")
    monkeypatch.setenv("TASK_MAX_COST_USD", "1.25")
    monkeypatch.setenv("LLM_INPUT_COST_PER_MILLION", "2.5")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_MILLION", "5.0")

    settings = Settings()
    guard = TokenAndCostBudgetGuard.from_settings(settings)
    usage = guard.record("task-env", prompt_tokens=200, completion_tokens=300)
    assert usage.total_tokens == 500
    guard.check("task-env")

    guard.record("task-env", prompt_tokens=1, completion_tokens=0)
    with pytest.raises(BudgetExceededError):
        guard.check("task-env")


def test_record_budget_usage_helper_triggers_on_overflow() -> None:
    guard = TokenAndCostBudgetGuard(BudgetConfig(max_tokens=50))
    resp = LLMResponse(
        content="ok",
        stop_reason=StopReason.END_TURN,
        usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        model="test-model",
    )
    with pytest.raises(BudgetExceededError):
        record_budget_usage(guard, "task-helper", resp)


async def test_reviewer_agent_enforces_budget_guard(tmp_path: Path) -> None:
    prompt_file = tmp_path / "reviewer.md"
    prompt_file.write_text("Review changes.", encoding="utf-8")

    fake_llm = FakeLLMClient()
    fake_llm.enqueue(
        LLMResponse(
            content='{"verdict": "APPROVED", "summary": "ok", "blocking_issues": [], "content": "ok"}',
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=80, completion_tokens=40, total_tokens=120),
            model="test-model",
        )
    )
    guard = TokenAndCostBudgetGuard(BudgetConfig(max_tokens=100))
    agent = ReviewerAgent(
        fake_llm,
        model="test-model",
        budget_guard=guard,
        prompt_path=prompt_file,
    )
    data = ReviewerInput(
        task_id="task-rev",
        attempt=1,
        spec=PlanSpec(
            task_id="task-rev",
            summary="Summary",
            content="Content",
            target_files=["app.py"],
            acceptance_criteria=["works"],
        ),
        changes=CodeChanges(
            task_id="task-rev",
            status="COMPLETED",
            summary="Done",
            content="Done",
            modified_files=["app.py"],
            diff="--- a/app.py\n+++ b/app.py\n",
        ),
        test_results=TestResults(
            task_id="task-rev",
            passed=True,
            exit_code=0,
            content="Passed",
        ),
    )

    with pytest.raises(BudgetExceededError):
        await agent.run(data)


def test_exact_exhaustion_rejects_dispatch_but_allows_recording_at_limit() -> None:
    from oswald.core.agents.budget import check_dispatch_budget

    guard = TokenAndCostBudgetGuard(
        BudgetConfig(max_tokens=100, max_cost_usd=0.01, input_cost_per_million=100.0)
    )
    resp = LLMResponse(
        content="ok",
        stop_reason=StopReason.END_TURN,
        usage=TokenUsage(prompt_tokens=100, completion_tokens=0, total_tokens=100),
        model="test-model",
    )
    # Recording at exact limit succeeds
    record_budget_usage(guard, "task-exact", resp)
    # Dispatching another request at exact exhaustion is rejected
    with pytest.raises(BudgetExceededError, match="exceeded token budget"):
        check_dispatch_budget(guard, "task-exact")


def test_missing_pricing_rejected_when_disallowed() -> None:
    guard = TokenAndCostBudgetGuard(
        BudgetConfig(max_cost_usd=1.0, allow_missing_pricing=False)
    )
    with pytest.raises(BudgetExceededError, match="missing pricing"):
        guard.record("task-noprice", prompt_tokens=10, completion_tokens=5, model="unknown")


def test_unreported_usage_calls_tracked_and_enforced() -> None:
    from oswald.core.agents.budget import check_dispatch_budget

    guard = TokenAndCostBudgetGuard(BudgetConfig(max_unreported_usage_calls=2))
    guard.record("task-unrep", prompt_tokens=0, completion_tokens=0)
    check_dispatch_budget(guard, "task-unrep")
    usage = guard.record("task-unrep", prompt_tokens=0, completion_tokens=0)
    assert usage.unreported_usage_calls == 2
    with pytest.raises(BudgetExceededError, match="unreported usage"):
        check_dispatch_budget(guard, "task-unrep")


def test_restore_usage_persists_across_continuation() -> None:
    from oswald.core.agents.budget import TaskBudgetUsage, check_dispatch_budget

    guard = TokenAndCostBudgetGuard(BudgetConfig(max_tokens=150))
    saved = TaskBudgetUsage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        cost_usd=0.02,
    )
    guard.restore_usage("task-resumed", saved)
    assert guard.get_usage("task-resumed") == saved
    with pytest.raises(BudgetExceededError, match="exceeded token budget"):
        check_dispatch_budget(guard, "task-resumed")
