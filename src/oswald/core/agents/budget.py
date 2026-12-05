"""Configurable per-task token and LLM-call budget guard."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from oswald.core.agents.coder import BudgetExceededError
from oswald.core.agents.telemetry import current_task_id
from oswald.core.llm.protocol import LLMClient
from oswald.core.llm.types import LLMRequest, LLMResponse


@dataclass(frozen=True)
class TaskBudgetUsage:
    """Cumulative token and call usage tracked for a single task."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0


class TokenBudgetGuard:
    """Thread-safe per-task token and LLM-call ceiling enforcer."""

    def __init__(
        self,
        *,
        max_tokens: int | None = 500_000,
        max_llm_calls: int | None = 120,
    ) -> None:
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if max_llm_calls is not None and max_llm_calls <= 0:
            raise ValueError("max_llm_calls must be positive")
        self.max_tokens = max_tokens
        self.max_llm_calls = max_llm_calls
        self._lock = threading.Lock()
        self._usage: dict[str, TaskBudgetUsage] = {}

    def get_usage(self, task_id: str) -> TaskBudgetUsage:
        """Return current cumulative usage for a task."""
        with self._lock:
            return self._usage.get(task_id, TaskBudgetUsage())

    def record(self, task_id: str, prompt_tokens: int, completion_tokens: int) -> TaskBudgetUsage:
        """Record actual token and call usage for a task."""
        safe_in = max(0, prompt_tokens)
        safe_out = max(0, completion_tokens)
        with self._lock:
            prev = self._usage.get(task_id, TaskBudgetUsage())
            updated = TaskBudgetUsage(
                prompt_tokens=prev.prompt_tokens + safe_in,
                completion_tokens=prev.completion_tokens + safe_out,
                total_tokens=prev.total_tokens + safe_in + safe_out,
                llm_calls=prev.llm_calls + 1,
            )
            self._usage[task_id] = updated
            return updated

    def check(self, task_id: str, est_tokens: int = 0) -> None:
        """Verify task has remaining budget; raise BudgetExceededError if exhausted."""
        with self._lock:
            usage = self._usage.get(task_id, TaskBudgetUsage())

        projected = usage.total_tokens + max(0, est_tokens)
        if self.max_tokens is not None and projected > self.max_tokens:
            raise BudgetExceededError(
                f"Task '{task_id}' exceeded token budget ({projected} > {self.max_tokens})"
            )
        if self.max_llm_calls is not None and usage.llm_calls >= self.max_llm_calls:
            raise BudgetExceededError(
                f"Task '{task_id}' exceeded LLM call budget ({usage.llm_calls} >= {self.max_llm_calls})"
            )


class BudgetedLLMClient:
    """LLMClient wrapper that records token and call usage into a TokenBudgetGuard."""

    def __init__(self, inner: LLMClient, guard: TokenBudgetGuard) -> None:
        self._inner = inner
        self._guard = guard

    async def complete(self, request: LLMRequest) -> LLMResponse:
        response = await self._inner.complete(request)
        task_id = current_task_id() or "default"
        self._guard.record(
            task_id,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
        return response
