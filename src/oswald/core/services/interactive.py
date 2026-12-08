"""Application contract for interactive clients, independent of execution and UI."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

type RunState = Literal[
    "Succeeded",
    "Failed",
    "Stopped",
    "Cancelled",
    "Awaiting clarification",
    "Awaiting plan approval",
    "Recovery required",
]
type Stage = Literal["planner", "setup", "coder", "tester", "reviewer"]
type LogLevel = Literal["info", "warning", "error"]
type AgentName = Literal["planner", "coder", "tester", "reviewer"]
type AgentTarget = Literal["all", "planner", "coder", "tester", "reviewer"]


class ExecutionError(Exception):
    """An actionable execution error suitable for display."""


@dataclass(frozen=True, slots=True)
class Project:
    name: str
    reference: str


@dataclass(frozen=True, slots=True)
class Workspace:
    project: Project
    paths: tuple[tuple[str, bool], ...]  # Workspace-relative path and is-directory flag.


@dataclass(frozen=True, slots=True)
class SavedRun:
    id: str
    title: str
    activity: datetime
    state: RunState
    stage: str
    repository: str
    current_project: bool
    unavailable: str = ""


@dataclass(frozen=True, slots=True)
class Clarification:
    run_id: str
    questions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str | None


@dataclass(frozen=True, slots=True)
class ReviewFile:
    source: str | None
    destination: str | None
    kind: str
    diff: str


@dataclass(frozen=True, slots=True)
class PatchReview:
    run_id: str
    repository: str
    files: tuple[ReviewFile, ...]


@dataclass(frozen=True, slots=True)
class PlanStep:
    number: int
    action: str
    description: str
    target: str | None
    details: str


@dataclass(frozen=True, slots=True)
class PlanReview:
    run_id: str
    approval_token: str
    path: str
    repository: str
    baseline: str
    summary: str
    steps: tuple[PlanStep, ...]
    files: tuple[str, ...]
    dependencies: tuple[str, ...]
    acceptance_criteria: tuple[str, ...]
    specification: str
    fields_json: str = "{}"


@dataclass(frozen=True, slots=True)
class Outcome:
    state: RunState
    report: str = ""
    patch: str = ""
    clarification: Clarification | None = None
    detail: str = ""
    review: PatchReview | None = None
    review_error: str = ""
    plan: PlanReview | None = None


@dataclass(frozen=True, slots=True)
class AttemptProgress:
    stage: Stage
    attempt: int
    tokens_in: int | None
    tokens_out: int | None


@dataclass(frozen=True, slots=True)
class LogEvent:
    text: str
    level: LogLevel = "info"
    stage: Stage | None = None


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    name: str
    prefixes: tuple[str, ...]
    api_key_env: str | None
    env_configured: bool


@dataclass(frozen=True, slots=True)
class ConfiguredModel:
    id: str
    label: str
    model: str
    provider: str
    base_url: str | None
    masked_key: str
    has_key: bool


@dataclass(frozen=True, slots=True)
class AgentModelState:
    role: AgentName
    entry_id: str | None
    model: str
    configured: bool


@dataclass(frozen=True, slots=True)
class ModelConfigView:
    entries: tuple[ConfiguredModel, ...]
    providers: tuple[ProviderInfo, ...]
    agents: tuple[AgentModelState, ...]
    providers_ready: bool
    config_path: str
    has_unsaved_changes: bool
    warning: str = ""


@dataclass(frozen=True, slots=True)
class ModelEntryInput:
    id: str | None
    label: str
    model: str
    api_key: str | None
    base_url: str | None
    targets: tuple[AgentTarget, ...] = ()


type ProgressSink = Callable[[Project | AttemptProgress | LogEvent], None]


class InteractiveExecution(Protocol):
    """Execution calls own their lifetime, including cleanup on asyncio cancellation."""

    async def workspace(self) -> Workspace: ...

    async def runs(self) -> tuple[SavedRun, ...]: ...

    async def submit(self, request: str, progress: ProgressSink) -> Outcome: ...

    async def resume(
        self,
        run_id: str,
        progress: ProgressSink,
        *,
        answers: tuple[Answer, ...] = (),
        approval_token: str | None = None,
    ) -> Outcome: ...

    async def save_plan(
        self, plan: PlanReview, *, specification: str, fields_json: str
    ) -> PlanReview: ...

    async def cancel_plan(self, run_id: str, approval_token: str) -> Outcome: ...

    async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
        """Complete a review with True for accepted and False for rejected, in file order."""
        ...

    async def model_state(self) -> ModelConfigView: ...

    async def save_model_entry(self, entry: ModelEntryInput) -> ModelConfigView: ...

    async def delete_model_entry(self, entry_id: str) -> ModelConfigView: ...

    async def select_agent_model(
        self,
        target: AgentTarget,
        *,
        entry_id: str | None = None,
        model: str | None = None,
    ) -> ModelConfigView: ...

    async def persist_models(self) -> ModelConfigView: ...
