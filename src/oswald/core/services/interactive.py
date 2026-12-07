"""Application contract for interactive clients, independent of execution and UI."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

type RunState = Literal[
    "Succeeded", "Failed", "Stopped", "Cancelled", "Awaiting clarification", "Recovery required"
]
type Stage = Literal["planner", "setup", "coder", "tester", "reviewer"]
type LogLevel = Literal["info", "warning", "error"]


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
class Outcome:
    state: RunState
    report: str = ""
    patch: str = ""
    clarification: Clarification | None = None
    detail: str = ""
    review: PatchReview | None = None
    review_error: str = ""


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


type ProgressSink = Callable[[Project | AttemptProgress | LogEvent], None]


class InteractiveExecution(Protocol):
    """Execution calls own their lifetime, including cleanup on asyncio cancellation."""

    async def workspace(self) -> Workspace: ...

    async def runs(self) -> tuple[SavedRun, ...]: ...

    async def submit(self, request: str, progress: ProgressSink) -> Outcome: ...

    async def resume(
        self, run_id: str, progress: ProgressSink, *, answers: tuple[Answer, ...] = ()
    ) -> Outcome: ...

    async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
        """Complete a review with True for accepted and False for rejected, in file order."""
        ...
