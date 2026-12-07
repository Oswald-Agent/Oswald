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

    def check_dispatch(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining budget before dispatching a new LLM request."""
        self.check(task_id, est_tokens=est_tokens, for_dispatch=True)

    def check(self, task_id: str, est_tokens: int = 0, *, for_dispatch: bool = False) -> None:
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


@runtime_checkable
class BudgetPersister(BudgetRecorder, Protocol):
    """Optional extension of BudgetRecorder supporting persistence across continuation."""

    def get_usage(self, task_id: str) -> TaskBudgetUsage:
        """Return current cumulative usage for a task."""
        ...

    def restore_usage(self, task_id: str, usage: TaskBudgetUsage) -> None:
        """Restore previously persisted cumulative usage for a task."""
        ...


class NoOpBudgetGuard:
    """Default pass-through budget guard for testing and unconstrained runs."""

    def check_dispatch(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining budget before dispatching a new LLM request."""
        self.check(task_id, est_tokens=est_tokens, for_dispatch=True)

    def check(self, task_id: str, est_tokens: int = 0, *, for_dispatch: bool = False) -> None:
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
    allow_missing_pricing: bool = Field(
        default=True,
        description="Whether to allow recording usage when max_cost_usd is set but model pricing is zero/missing",
    )
    max_unreported_usage_calls: int | None = Field(
        default=None,
        ge=0,
        description="Optional ceiling on consecutive/total calls with missing (0-token) usage reports",
    )


class TaskBudgetUsage(BaseModel):
    """Immutable snapshot of cumulative token and cost usage for a single task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    unreported_usage_calls: int = Field(default=0, ge=0)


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

    def restore_usage(self, task_id: str, usage: TaskBudgetUsage) -> None:
        """Restore previously persisted cumulative usage for a task."""
        with self._lock:
            self._usage[task_id] = usage

    def check_dispatch(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining budget before dispatching a new LLM request."""
        self.check(task_id, est_tokens=est_tokens, for_dispatch=True)

    def check(self, task_id: str, est_tokens: int = 0, *, for_dispatch: bool = False) -> None:
        """Verify task has remaining token and cost budget; raise BudgetExceededError if exceeded."""
        with self._lock:
            usage = self._usage.get(task_id, TaskBudgetUsage())

        safe_est = max(0, est_tokens)
        projected_tokens = usage.total_tokens + safe_est
        if self._config.max_tokens is not None:
            at_or_over = (
                projected_tokens >= self._config.max_tokens
                if (for_dispatch and safe_est == 0)
                else projected_tokens > self._config.max_tokens
            )
            if at_or_over:
                raise BudgetExceededError(
                    f"Task '{task_id}' exceeded token budget: "
                    f"{projected_tokens} >= {self._config.max_tokens}"
                    if (for_dispatch and safe_est == 0)
                    else f"Task '{task_id}' exceeded token budget: "
                    f"{projected_tokens} > {self._config.max_tokens}"
                )

        if self._config.max_cost_usd is not None:
            cost_exhausted = (
                usage.cost_usd >= self._config.max_cost_usd
                if for_dispatch
                else usage.cost_usd > self._config.max_cost_usd
            )
            if cost_exhausted:
                op = ">=" if for_dispatch else ">"
                raise BudgetExceededError(
                    f"Task '{task_id}' exceeded cost budget: "
                    f"${usage.cost_usd:.4f} {op} ${self._config.max_cost_usd:.4f}"
                )

        if self._config.max_unreported_usage_calls is not None:
            unreported_exhausted = (
                usage.unreported_usage_calls >= self._config.max_unreported_usage_calls
                if for_dispatch
                else usage.unreported_usage_calls > self._config.max_unreported_usage_calls
            )
            if unreported_exhausted:
                raise BudgetExceededError(
                    f"Task '{task_id}' exceeded unreported usage call limit: "
                    f"{usage.unreported_usage_calls} / {self._config.max_unreported_usage_calls}"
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
        if (
            not self._config.allow_missing_pricing
            and self._config.max_cost_usd is not None
            and in_price == 0.0
            and out_price == 0.0
            and (safe_prompt > 0 or safe_completion > 0)
        ):
            raise BudgetExceededError(
                f"Task '{task_id}' cannot track cost budget: missing pricing for model '{model or 'default'}'"
            )
        delta_cost = (safe_prompt / 1_000_000.0) * in_price + (
            safe_completion / 1_000_000.0
        ) * out_price
        unreported_delta = 1 if (safe_prompt == 0 and safe_completion == 0) else 0

        with self._lock:
            prev = self._usage.get(task_id, TaskBudgetUsage())
            updated = TaskBudgetUsage(
                prompt_tokens=prev.prompt_tokens + safe_prompt,
                completion_tokens=prev.completion_tokens + safe_completion,
                total_tokens=prev.total_tokens + safe_prompt + safe_completion,
                cost_usd=prev.cost_usd + delta_cost,
                unreported_usage_calls=prev.unreported_usage_calls + unreported_delta,
            )
            self._usage[task_id] = updated
            return updated


def check_dispatch_budget(guard: BudgetGuard, task_id: str, est_tokens: int = 0) -> None:
    """Check remaining budget before dispatching an LLM request, rejecting at exact exhaustion."""
    dispatch_fn = getattr(guard, "check_dispatch", None)
    if callable(dispatch_fn):
        dispatch_fn(task_id, est_tokens=est_tokens)
    else:
        guard.check(task_id, est_tokens=est_tokens)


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
