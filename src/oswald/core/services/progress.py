"""Select the structured fields that are safe and useful to interactive clients."""

import re
from typing import cast

from structlog.typing import EventDict

from oswald.core.services.interactive import (
    AttemptProgress,
    LogEvent,
    LogLevel,
    ProgressSink,
    Stage,
)

_MESSAGES = {
    "run.started": "Opening isolated workspace",
    "run.worktree_residual": "Worktree remains after cleanup. Inspect the saved report.",
    "run.report_write_failed": "Could not write the execution report",
    "agent.started": "Started",
    "agent.completed": "Finished",
    "agent.failed": "Failed. See the saved report.",
    "agent.stopped": "Stopped",
    "agent.cancelled": "Cancelled",
    "agent.llm_completed": "Model response received",
    "agent.tool_started": "Running tool",
    "agent.tool_failed": "Tool failed",
    "agent.running": "Working",
}


def _confirmed(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def publish_progress(event: EventDict, sink: ProgressSink) -> None:
    name = event.get("event")
    agent = event.get("agent")
    stage: Stage | None = None
    if agent in ("planner", "setup", "coder", "tester", "reviewer"):
        stage = cast(Stage, agent)
    attempt = _confirmed(event.get("attempt"))
    if stage is not None and attempt is not None and "tokens_in" in event and "tokens_out" in event:
        sink(
            AttemptProgress(
                stage, attempt, _confirmed(event["tokens_in"]), _confirmed(event["tokens_out"])
            )
        )

    if not isinstance(name, str) or name == "run.completed":
        return
    level: LogLevel = "info"
    if event.get("level") in ("warning", "error"):
        level = event["level"]
    message = _MESSAGES.get(name)
    if message is None:
        if level != "info":
            sink(LogEvent(f"Execution {level}. See the saved logs for details.", level, stage))
        return
    tool = event.get("tool")
    if (
        name in ("agent.tool_started", "agent.tool_failed")
        and isinstance(tool, str)
        and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", tool)
    ):
        message += f" · {tool}"
    if event.get("action") == "waiting_for_model" and name == "agent.running":
        message = "Waiting for model response"
    if event.get("reason") == "Unresolved planning questions":
        message = "Clarification required"
    tests, failed = _confirmed(event.get("tests_run")), _confirmed(event.get("tests_failed"))
    if tests is not None and failed is not None:
        message += f" · {tests} tests, {failed} failed"
    verdict = event.get("verdict")
    if verdict in ("APPROVED", "REJECTED", "CHANGES_REQUESTED"):
        message += f" · {verdict}"
    sink(LogEvent(message, level, stage))
