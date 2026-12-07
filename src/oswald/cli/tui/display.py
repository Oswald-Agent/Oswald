"""Plain-text rendering and bounded, scrollable execution logs."""

from rich.text import Text
from textual.widgets import RichLog

from oswald.core.services.interactive import AttemptProgress, LogEvent, Project, Stage

_AGENT_COLORS: dict[Stage, str] = {
    "planner": "cyan",
    "setup": "bright_blue",
    "coder": "bright_magenta",
    "tester": "bright_cyan",
    "reviewer": "bright_blue",
}
_STATE_COLORS = {
    "Succeeded": "green",
    "Failed": "red",
    "Recovery required": "red",
    "Awaiting clarification": "yellow",
    "Cancelling": "yellow",
    "Stopped": "yellow",
    "Cancelled": "yellow",
}


def plain(value: str, *, multiline: bool = False, tabs: bool = False) -> str:
    preserved = ("\n" if multiline else "") + ("\t" if tabs else "")
    return "".join(char if char.isprintable() or char in preserved else "�" for char in value)


class ExecutionLog(RichLog):
    def __init__(self) -> None:
        super().__init__(id="log", max_lines=500, min_width=1, wrap=True, auto_scroll=False)

    def on_mount(self) -> None:
        self.anchor()

    def append(self, event: LogEvent) -> None:
        line = Text()
        if event.stage is not None:
            line.append(event.stage.upper() + "  ", style=_AGENT_COLORS[event.stage])
        if event.level != "info":
            line.append(
                event.level.upper() + "  ", style="red" if event.level == "error" else "yellow"
            )
        line.append(plain(event.text[:4096]))
        self.write(line)


def status(project: Project, state: str, attempt: AttemptProgress | None) -> Text:
    result = Text()
    result.append(plain(project.name), style="bold bright_cyan")
    result.append(" | ", style="dim")
    result.append(plain(project.reference), style="bright_magenta")
    result.append(" | ", style="dim")
    active = attempt is not None and state == attempt.stage.title()
    result.append(
        state,
        style=_AGENT_COLORS[attempt.stage]
        if attempt and active
        else _STATE_COLORS.get(state, "cyan"),
    )
    incoming = f"{attempt.tokens_in:,}" if attempt and attempt.tokens_in is not None else "—"
    outgoing = f"{attempt.tokens_out:,}" if attempt and attempt.tokens_out is not None else "—"
    result.append(" | ", style="dim")
    result.append(f"↑ {incoming}", style="bright_blue")
    result.append(" | ", style="dim")
    result.append(f"↓ {outgoing}", style="bright_green")
    return result
