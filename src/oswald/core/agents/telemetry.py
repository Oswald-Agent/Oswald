"""Small, context-local counters for readable agent progress; never stores event history."""

import asyncio
import math
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import structlog
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, Field
from structlog.typing import EventDict

from oswald.core.artifacts.models import CodeChanges, PlanSpec, ReviewVerdict, TestResults
from oswald.core.llm.protocol import LLMClient
from oswald.core.llm.types import LLMRequest, LLMResponse
from oswald.observability.otel import get_meter, get_tracer

logger = structlog.get_logger()
_tracer = get_tracer("oswald.agents")
_meter = get_meter("oswald.agents")
_llm_duration_hist = _meter.create_histogram(
    "oswald.llm.duration_seconds",
    unit="s",
    description="Duration of LLM completion calls",
)
_llm_tokens_counter = _meter.create_counter(
    "oswald.llm.tokens",
    unit="1",
    description="Cumulative LLM tokens by direction and model",
)
_tool_calls_counter = _meter.create_counter(
    "oswald.tool.calls",
    unit="1",
    description="Count of agent tool dispatches",
)


class ToolStats(BaseModel):
    calls: int = 0
    errors: int = 0
    skipped: int = 0
    seconds: float = 0


class UsageStats(BaseModel):
    model_wait_seconds: float = 0
    api_seconds: float | None = None
    response_seconds: list[float] = Field(default_factory=list)
    skipped_checks: list[str] = Field(default_factory=list)
    first_token_seconds: list[float] = Field(default_factory=list)
    tool_seconds: float = 0
    tools: dict[str, ToolStats] = Field(default_factory=dict)
    cached_tokens: int = 0
    repeated_commands: int = 0
    model_errors: int = 0
    elapsed_seconds: float = 0
    tokens_in: int | None = 0
    tokens_out: int | None = 0
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0


class AgentStats(UsageStats):
    agent: str
    attempt: int
    outcome: str


class RunStats(UsageStats):
    agents: list[AgentStats] = Field(default_factory=list)


@dataclass
class RunProgress:
    task_id: str
    interval: float = 10
    started: float = field(default_factory=time.monotonic)
    agents: list[AgentStats] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError("Progress interval must be finite and positive")

    def snapshot(self) -> RunStats:
        tools: dict[str, ToolStats] = {}
        for agent in self.agents:
            for name, stats in agent.tools.items():
                total = tools.setdefault(name, ToolStats())
                total.calls += stats.calls
                total.errors += stats.errors
                total.skipped += stats.skipped
                total.seconds = round(total.seconds + stats.seconds, 6)
        api_times = [a.api_seconds for a in self.agents if a.api_seconds is not None]
        return RunStats(
            tools=tools,
            response_seconds=[t for a in self.agents for t in a.response_seconds],
            skipped_checks=[c for a in self.agents for c in a.skipped_checks],
            api_seconds=round(sum(api_times), 4) if api_times else None,
            model_wait_seconds=round(sum(a.model_wait_seconds for a in self.agents), 4),
            tool_seconds=round(sum(a.tool_seconds for a in self.agents), 6),
            cached_tokens=sum(a.cached_tokens for a in self.agents),
            repeated_commands=sum(a.repeated_commands for a in self.agents),
            model_errors=sum(a.model_errors for a in self.agents),
            first_token_seconds=[t for a in self.agents for t in a.first_token_seconds],
            elapsed_seconds=round(time.monotonic() - self.started, 3),
            tokens_in=(
                sum(a.tokens_in for a in self.agents if a.tokens_in is not None)
                if all(a.tokens_in is not None for a in self.agents)
                else None
            ),
            tokens_out=(
                sum(a.tokens_out for a in self.agents if a.tokens_out is not None)
                if all(a.tokens_out is not None for a in self.agents)
                else None
            ),
            llm_calls=sum(a.llm_calls for a in self.agents),
            tool_calls=sum(a.tool_calls for a in self.agents),
            tool_errors=sum(a.tool_errors for a in self.agents),
            agents=list(self.agents),
        )


@dataclass
class AgentProgress:
    task_id: str
    agent: str
    attempt: int
    started: float = field(default_factory=time.monotonic)
    last_event: float = field(default_factory=time.monotonic)
    tokens_in: int = 0
    tokens_out: int = 0
    usage_known: bool = True
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    timings: UsageStats = field(default_factory=UsageStats)
    active_tools: int = 0
    tools_started: float = 0
    action: str = "processing"
    details: dict[str, Any] = field(default_factory=dict)
    outcome: str = "completed"

    def fields(self) -> dict[str, Any]:
        return dict(
            task_id=self.task_id,
            agent=self.agent,
            attempt=self.attempt,
            elapsed_seconds=round(time.monotonic() - self.started, 3),
            tokens_in=self.tokens_in if self.usage_known else None,
            tokens_out=self.tokens_out if self.usage_known else None,
            llm_calls=self.llm_calls,
            tool_calls=self.tool_calls,
            tool_errors=self.tool_errors,
        )

    def log(self, event: str, *, level: str = "info", **extra: Any) -> None:
        self.last_event = time.monotonic()
        getattr(logger, level)(event, **self.fields(), **extra)

    def result(self, artifact: object) -> None:
        # Only small control fields enter logs; never copy reports, diffs, or tool arguments.
        if isinstance(artifact, CodeChanges):
            self.details["files_changed"] = len(artifact.modified_files)
            if artifact.status == "ESCALATED":
                self.outcome = "stopped"
                self.details["reason"] = "Agent escalated; see saved artifact"
        elif isinstance(artifact, PlanSpec):
            self.details["target_files"] = len(artifact.target_files)
            if artifact.has_open_questions or artifact.open_questions:
                self.outcome = "stopped"
                self.details["reason"] = "Unresolved planning questions"
        elif isinstance(artifact, TestResults):
            self.details.update(
                tests_run=artifact.tests_run,
                tests_failed=artifact.tests_failed,
                exit_code=artifact.exit_code,
                passed=artifact.passed,
            )
            if artifact.tests_run == 0:
                self.details["test_collection"] = "No tests reported"
            if not artifact.passed or artifact.execution_error:
                self.outcome = "failed"
        elif isinstance(artifact, ReviewVerdict):
            self.details.update(
                verdict=artifact.verdict, blocking_issues=len(artifact.blocking_issues)
            )
            if artifact.verdict != "APPROVED":
                self.outcome = "stopped"


_active: ContextVar[AgentProgress | None] = ContextVar("agent_progress", default=None)


def add_progress_context(_logger: Any, _method: str, event: EventDict) -> EventDict:
    """Enrich existing warnings/errors and provider retries with the active agent identity."""
    progress = _active.get()
    if progress is not None:
        event = {**progress.fields(), **event}
    return event


async def _heartbeat(progress: AgentProgress, interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        if time.monotonic() - progress.last_event >= interval:
            progress.log("agent.running", action=progress.action)


@asynccontextmanager
async def agent_scope(
    agent: str,
    task_id: str,
    attempt: int = 1,
    *,
    run: RunProgress | None = None,
) -> AsyncIterator[AgentProgress]:
    """Own one progress timer, including exception/cancellation cleanup.

    The orchestrator's outer scope also covers saved/custom planners and stage deadlines.
    Built-in agents reuse that scope and work independently when called directly.
    """
    active = _active.get()
    if active is not None and (active.agent, active.task_id, active.attempt) == (
        agent,
        task_id,
        attempt,
    ):
        yield active
        return
    progress = AgentProgress(task_id, agent, attempt)
    token = _active.set(progress)
    progress.log("agent.started")
    heartbeat = asyncio.create_task(_heartbeat(progress, run.interval if run else 10))
    with _tracer.start_as_current_span(
        f"oswald.agent.{agent}",
        attributes={
            "oswald.task_id": task_id,
            "oswald.agent": agent,
            "oswald.attempt": attempt,
        },
    ) as span:
        try:
            yield progress
        except asyncio.CancelledError:
            progress.outcome = "cancelled"
            progress.details = {"reason": "Cancelled during agent execution"}
            span.set_status(StatusCode.ERROR, "cancelled")
            raise
        except Exception as exc:
            progress.outcome = "failed"
            progress.details = {"error_type": type(exc).__name__}
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, str(exc))
            raise
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            span.set_attribute("oswald.agent.outcome", progress.outcome)
            span.set_attribute("oswald.agent.llm_calls", progress.llm_calls)
            span.set_attribute("oswald.agent.tool_calls", progress.tool_calls)
            span.set_attribute("oswald.agent.tool_errors", progress.tool_errors)
            if progress.usage_known:
                span.set_attribute("oswald.agent.tokens_in", progress.tokens_in)
                span.set_attribute("oswald.agent.tokens_out", progress.tokens_out)
            progress.log(
                "agent." + progress.outcome,
                level="error"
                if progress.outcome == "failed"
                else "warning"
                if progress.outcome in {"cancelled", "stopped"}
                else "info",
                **progress.details,
            )
            if run is not None:
                fields = progress.fields()
                fields.pop("task_id")
                fields.update(progress.timings.model_dump(exclude=set(fields)))
                run.agents.append(AgentStats(**fields, outcome=progress.outcome))
            _active.reset(token)


def current_task_id() -> str | None:
    """Return the active task_id from agent_scope telemetry context, if any."""
    active = _active.get()
    return active.task_id if active is not None else None


async def complete(llm: LLMClient, request: LLMRequest, *, turn: int = 1) -> LLMResponse:
    """Account for completed responses once, regardless of injected LLM implementation."""
    progress = _active.get()
    if progress is not None:
        progress.llm_calls += 1
        progress.action = "waiting_for_model"
    start = time.monotonic()
    with _tracer.start_as_current_span(
        "oswald.llm.complete",
        attributes={"oswald.model": request.model, "oswald.turn": turn},
    ) as span:
        try:
            response = await llm.complete(request)
        except BaseException as exc:
            if progress is not None:
                # A failed/cancelled request may have consumed tokens without returning usage.
                progress.usage_known = False
                progress.timings.model_errors += 1
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, str(exc))
            raise
        finally:
            _llm_duration_hist.record(
                time.monotonic() - start,
                attributes={"model": request.model},
            )
            if progress is not None:
                progress.timings.model_wait_seconds += time.monotonic() - start
                progress.action = "processing"
        span.set_attribute("oswald.llm.stop_reason", str(response.stop_reason))
        span.set_attribute("oswald.llm.prompt_tokens", response.usage.prompt_tokens)
        span.set_attribute("oswald.llm.completion_tokens", response.usage.completion_tokens)
        _llm_tokens_counter.add(
            response.usage.prompt_tokens,
            attributes={"direction": "input", "model": request.model},
        )
        _llm_tokens_counter.add(
            response.usage.completion_tokens,
            attributes={"direction": "output", "model": request.model},
        )
    if progress is not None:
        known = response.provider_metadata.get(
            "usage_available",
            {"prompt_tokens", "completion_tokens"} <= response.usage.model_fields_set,
        )
        progress.usage_known = progress.usage_known and bool(known)
        progress.tokens_in += response.usage.prompt_tokens
        progress.tokens_out += response.usage.completion_tokens
        progress.timings.cached_tokens += response.usage.cached_tokens
        api = response.provider_metadata.get("elapsed_seconds")
        first = response.provider_metadata.get("first_token_seconds")
        if isinstance(api, (float, int)):
            progress.timings.response_seconds.append(api)
            progress.timings.api_seconds = (progress.timings.api_seconds or 0) + api
        if isinstance(first, (float, int)):
            progress.timings.first_token_seconds.append(first)
        progress.log(
            "agent.llm_completed",
            turn=turn,
            model=request.model,
            request_seconds=round(time.monotonic() - start, 4),
            api_seconds=api,
            first_token_seconds=first,
        )
    return response


@dataclass
class ToolProgress:
    success: bool = True
    repeated: bool = False
    skipped_check: str = ""


@contextmanager
def tool_call(name: str) -> Iterator[ToolProgress]:
    """Count dispatches, rather than model proposals; log before potentially slow tools."""
    progress = _active.get()
    tool = ToolProgress()
    start = time.monotonic()
    if progress is not None:
        if not progress.active_tools:
            progress.tools_started = start
        progress.active_tools += 1
        progress.tool_calls += 1
        call_id = progress.tool_calls
        progress.action = "tool:" + name[:80]
        progress.log("agent.tool_started", tool=name[:80], call_id=call_id)
    with _tracer.start_as_current_span(
        f"oswald.tool.{name[:80]}",
        attributes={"oswald.tool.name": name[:80]},
    ) as span:
        try:
            yield tool
        except BaseException as exc:
            tool.success = False
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, str(exc))
            raise
        finally:
            span.set_attribute("oswald.tool.success", tool.success)
            _tool_calls_counter.add(
                1,
                attributes={"tool": name[:80], "success": str(tool.success).lower()},
            )
            if progress is not None:
                end = time.monotonic()
                progress.active_tools -= 1
                if not progress.active_tools:
                    progress.timings.tool_seconds += end - progress.tools_started
                stats = progress.timings.tools.setdefault(name[:80], ToolStats())
                stats.calls += 1
                if tool.skipped_check:
                    stats.skipped += 1
                    progress.timings.skipped_checks.append(tool.skipped_check)
                stats.errors += int(not tool.success)
                stats.seconds += end - start
                progress.timings.repeated_commands += int(tool.repeated)
                progress.tool_errors += int(not tool.success)
                progress.action = "processing"
                progress.log(
                    "agent.tool_completed" if tool.success else "agent.tool_failed",
                    level="debug" if tool.success else "warning",
                    tool=name[:80],
                    call_id=call_id,
                    duration_seconds=round(end - start, 6),
                    reused=tool.repeated,
                    skipped_check=tool.skipped_check or None,
                )
