"""Configurable token and cost budget enforcement for agent runs."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from oswald.core.llm.types import LLMResponse

if TYPE_CHECKING:
    from oswald.config import Settings


class BudgetExceededError(RuntimeError):
    """Raised when token or compute budget ceiling is exceeded."""


@runtime_checkable
class BudgetGuard(Protocol):
    """Protocol enforcing resource and token ceilings during agent execution."""

    def check(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining budget; raises BudgetExceededError if exhausted."""
        ...


@runtime_checkable
class BudgetRecorder(BudgetGuard, Protocol):
    """Optional extension of BudgetGuard that also records observed LLM usage."""

    def record(
        self,
        task_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        model: str = "",
    ) -> TaskBudgetUsage:
        """Record actual token usage for a task and return updated totals."""
        ...


class NoOpBudgetGuard:
    """Default pass-through budget guard for testing and unconstrained runs."""

    def check(self, task_id: str, est_tokens: int = 0) -> None:
        pass


class BudgetConfig(BaseModel):
    """Configurable token and cost ceilings (all limits optional, no hardcoded pricing)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description="Maximum cumulative tokens (prompt + completion) allowed per task",
    )
    max_cost_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Maximum cumulative estimated cost in USD allowed per task",
    )
    input_cost_per_million: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Default input token cost in USD per 1M tokens",
    )
    output_cost_per_million: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Default output token cost in USD per 1M tokens",
    )
    model_pricing: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="Optional per-model (input_per_1m, output_per_1m) USD pricing overrides",
    )


class TaskBudgetUsage(BaseModel):
    """Immutable snapshot of cumulative token and cost usage for a single task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class TokenAndCostBudgetGuard:
    """Thread-safe per-task token and cost ceiling enforcer."""

    def __init__(self, config: BudgetConfig | None = None) -> None:
        self._config = config or BudgetConfig()
        self._lock = threading.Lock()
        self._usage: dict[str, TaskBudgetUsage] = {}

    @classmethod
    def from_settings(cls, settings: Settings) -> TokenAndCostBudgetGuard:
        """Build a budget guard from application Settings."""
        return cls(
            BudgetConfig(
                max_tokens=settings.task_max_tokens,
                max_cost_usd=settings.task_max_cost_usd,
                input_cost_per_million=settings.llm_input_cost_per_million,
                output_cost_per_million=settings.llm_output_cost_per_million,
                model_pricing=settings.llm_model_pricing,
            )
        )

    def _pricing_for(self, model: str) -> tuple[float, float]:
        if model and model in self._config.model_pricing:
            return self._config.model_pricing[model]
        return (
            self._config.input_cost_per_million,
            self._config.output_cost_per_million,
        )

    def get_usage(self, task_id: str) -> TaskBudgetUsage:
        """Return current cumulative usage for a task."""
        with self._lock:
            return self._usage.get(task_id, TaskBudgetUsage())

    def check(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining token and cost budget; raise BudgetExceededError if exceeded."""
        with self._lock:
            usage = self._usage.get(task_id, TaskBudgetUsage())

        projected_tokens = usage.total_tokens + max(0, est_tokens)
        if self._config.max_tokens is not None and projected_tokens > self._config.max_tokens:
            raise BudgetExceededError(
                f"Task '{task_id}' exceeded token budget: "
                f"{projected_tokens} > {self._config.max_tokens}"
            )

        if self._config.max_cost_usd is not None and usage.cost_usd > self._config.max_cost_usd:
            raise BudgetExceededError(
                f"Task '{task_id}' exceeded cost budget: "
                f"${usage.cost_usd:.4f} > ${self._config.max_cost_usd:.4f}"
            )

    def record(
        self,
        task_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        model: str = "",
    ) -> TaskBudgetUsage:
        """Record actual token usage from an LLM completion and return updated totals."""
        safe_prompt = max(0, prompt_tokens)
        safe_completion = max(0, completion_tokens)
        in_price, out_price = self._pricing_for(model)
        delta_cost = (safe_prompt / 1_000_000.0) * in_price + (
            safe_completion / 1_000_000.0
        ) * out_price

        with self._lock:
            prev = self._usage.get(task_id, TaskBudgetUsage())
            updated = TaskBudgetUsage(
                prompt_tokens=prev.prompt_tokens + safe_prompt,
                completion_tokens=prev.completion_tokens + safe_completion,
                total_tokens=prev.total_tokens + safe_prompt + safe_completion,
                cost_usd=prev.cost_usd + delta_cost,
            )
            self._usage[task_id] = updated
            return updated


def record_budget_usage(
    guard: BudgetGuard,
    task_id: str,
    response: LLMResponse,
    *,
    model: str = "",
) -> None:
    """Record LLMResponse token usage if the guard supports recording, then enforce limits."""
    if isinstance(guard, BudgetRecorder):
        guard.record(
            task_id=task_id,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            model=model or response.model,
        )
        guard.check(task_id)
