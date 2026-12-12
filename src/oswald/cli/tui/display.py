"""Plain-text rendering and the session transcript."""

from bisect import bisect_right
from collections import deque
from typing import ClassVar, Self

from rich.console import RenderableType
from rich.padding import Padding
from rich.table import Column, Table
from rich.text import Text
from textual.events import Resize
from textual.reactive import reactive
from textual.widgets import RichLog

from oswald.core.services.interactive import AttemptProgress, LogEvent, Stage

_AGENT_COLORS: dict[Stage, str] = {
    "planner": "#85dafa",
    "setup": "#92bfff",
    "coder": "#d9afff",
    "tester": "#74e5dd",
    "reviewer": "#92bfff",
}
_STATE_COLORS = {
    "Succeeded": "#89e6ae",
    "Failed": "#ff9299",
    "Recovery required": "#ff9299",
    "Awaiting clarification": "#ffce80",
    "Awaiting plan approval": "#ffce80",
    "Cancelling": "#ffce80",
    "Stopped": "#ffce80",
    "Cancelled": "#ffce80",
}


def plain(value: str, *, multiline: bool = False, tabs: bool = False) -> str:
    preserved = ("\n" if multiline else "") + ("\t" if tabs else "")
    return "".join(char if char.isprintable() or char in preserved else "�" for char in value)


class ExecutionLog(RichLog):
    empty = reactive(True)
    COMPONENT_CLASSES: ClassVar[set[str]] = {"execution-log--task"}

    def __init__(self, *, max_entries: int = 5000) -> None:
        super().__init__(id="log", min_width=1, wrap=True, auto_scroll=False)
        self._max_entries = max_entries
        self._entries: deque[RenderableType] = deque(maxlen=max_entries)
        self._entry_rows: list[int] = []
        self._wrap_width = 0

    def on_mount(self) -> None:
        self.anchor()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        # ScrollView's watcher redraws the lines but skips Widget's anchor check.
        self._check_anchor()

    def on_resize(self, event: Resize) -> None:
        if event.size.width:
            if self.scrollable_content_region.width:
                self._rewrap()
            else:
                self.call_after_refresh(self._rewrap)

    def _at_bottom(self) -> bool:
        bottom = self.max_scroll_y
        # An upward scroll animation may have been requested before the viewport moves.
        return self.scroll_y >= bottom and self.scroll_target_y >= bottom

    def _rewrap(self) -> None:
        width = self.scrollable_content_region.width
        if not width or width == self._wrap_width:
            return

        at_bottom = self._at_bottom()
        top = self.scroll_offset.y
        entry = bisect_right(self._entry_rows, top) - 1
        row_in_entry = top - self._entry_rows[entry] if entry >= 0 else 0

        self._wrap_width = width
        super().clear()
        self._entry_rows.clear()
        for text in self._entries:
            self._write_entry(text)

        if at_bottom:
            self.scroll_end(animate=False, immediate=True, x_axis=False)
        elif entry >= 0:
            next_row = (
                self._entry_rows[entry + 1]
                if entry + 1 < len(self._entry_rows)
                else len(self.lines)
            )
            row = min(self._entry_rows[entry] + row_in_entry, next_row - 1)
            self.scroll_to(x=0, y=row, animate=False)

    def clear(self) -> Self:
        self.empty = True
        self._entries.clear()
        self._entry_rows.clear()
        return super().clear()

    def _write_entry(self, text: RenderableType) -> None:
        self._entry_rows.append(len(self.lines))
        self.write(text, width=self._wrap_width)

    def _append(self, text: RenderableType) -> None:
        self.empty = False
        self._entries.append(text)
        if self._wrap_width:
            if self._at_bottom():
                # A no-op scroll at the bottom can release Textual's anchor without moving it.
                self.scroll_end(animate=False, immediate=True, x_axis=False)
            self._write_entry(text)

    def append_task(self, request: str) -> None:
        task = Table.grid(Column(width=1), Column(ratio=1), padding=(0, 1), expand=True)
        task.add_row(
            Text("→", style="bold #74e5dd"), Text(plain(request, multiline=True, tabs=True))
        )
        style = self.get_component_rich_style("execution-log--task")
        self._append(Padding(task, (1, 1), style=style))

    def append(self, event: LogEvent) -> None:
        line = Text()
        if event.stage is not None:
            line.append(event.stage.upper() + "  ", style=_AGENT_COLORS[event.stage])
        if event.level != "info":
            line.append(
                event.level.upper() + "  ", style="#ff9299" if event.level == "error" else "#ffce80"
            )
        line.append(plain(event.text[:4096], multiline=True))
        self._append(line)


def status(
    state: str,
    attempt: AttemptProgress | None,
    *,
    model_label: str = "",
) -> Text:
    result = Text("● ", style="bold")
    active = attempt is not None and state == attempt.stage.title()
    result.append(
        state,
        style=_AGENT_COLORS[attempt.stage]
        if attempt and active
        else _STATE_COLORS.get(state, "#85dafa"),
    )
    if attempt:
        incoming = f"{attempt.tokens_in:,}" if attempt.tokens_in is not None else "—"
        outgoing = f"{attempt.tokens_out:,}" if attempt.tokens_out is not None else "—"
        result.append(" | ", style="dim")
        result.append(f"↑ {incoming}", style="#92bfff")
        result.append(" | ", style="dim")
        result.append(f"↓ {outgoing}", style="#89e6ae")
        if active:
            result.append(f"  ·  Try {attempt.attempt}")
    if model_label:
        result.append(" | ", style="dim")
        result.append(plain(model_label), style="#85dafa")
    return result
