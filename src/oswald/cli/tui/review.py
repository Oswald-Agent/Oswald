"""Session-local decisions and a scrollable per-file patch review screen."""

import asyncio
from dataclasses import dataclass, field
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.screen import ModalScreen
from textual.widgets import Button, Label, OptionList, TextArea
from textual.widgets.option_list import Option

from oswald.cli.tui.display import plain
from oswald.core.services.interactive import ExecutionError, InteractiveExecution, PatchReview

type Decision = bool | None

_DECISIONS: dict[Decision, str] = {None: "○ Pending", True: "✓ Accepted", False: "✗ Rejected"}


@dataclass
class ReviewSession:
    review: PatchReview
    decisions: list[Decision] = field(init=False)
    selected: int = 0

    def __post_init__(self) -> None:
        self.decisions = [None] * len(self.review.files)


class DiffView(TextArea):
    def get_line(self, line_index: int) -> Text:
        line = super().get_line(line_index)
        plain_line = line.plain
        if plain_line.startswith(("diff --git ", "+++ ", "--- ")):
            line.stylize("bold")
        elif plain_line.startswith("@@"):
            line.stylize("cyan")
        elif plain_line.startswith("+"):
            line.stylize("green")
        elif plain_line.startswith("-"):
            line.stylize("red")
        return line


class ReviewScreen(ModalScreen[tuple[int, int] | None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        # Textual decodes the terminal's Ctrl+H byte as Backspace.
        Binding("ctrl+h,backspace", "focus_files", show=False, priority=True),
        Binding("ctrl+l", "focus_diff", show=False, priority=True),
        Binding("a", "decide('accept')", show=False),
        Binding("r", "decide('reject')", show=False),
        Binding("u", "decide('reset')", show=False),
        Binding("shift+a", "decide_remaining('accept')", show=False),
        Binding("shift+r", "decide_remaining('reject')", show=False),
        Binding("n", "jump_hunk(1)", show=False),
        Binding("p", "jump_hunk(-1)", show=False),
        Binding("escape", "back", show=False),
    ]

    def __init__(self, session: ReviewSession, execution: InteractiveExecution) -> None:
        super().__init__()
        self.session = session
        self.execution = execution
        self.busy = False
        self.files = OptionList(id="review-files")
        self.title_line = Label(id="review-title", markup=False)
        self.diff = DiffView(id="review-diff", read_only=True, soft_wrap=False)
        self.counts = Label(id="review-counts")
        self.error = Label(id="review-error", markup=False)
        self.error_scroll = VerticalScroll(self.error, id="review-error-scroll")
        self.apply_button = Button(id="review-apply", variant="primary", disabled=True)
        self.back_button = Button("Back", id="review-back")
        self.accept_button = Button("A Accept", id="review-accept", name="accept")
        self.reject_button = Button("R Reject", id="review-reject", name="reject")
        self.reset_button = Button("U Reset", id="review-reset", name="reset")
        self._preview_index: int | None = None

    def compose(self) -> ComposeResult:
        yield Label("Oswald · Patch review", id="heading")
        repository = plain(self.session.review.repository)
        target = Label(f"Workspace  {repository}", id="review-repository", markup=False)
        target.tooltip = Text(repository)
        yield target
        with Horizontal(id="review-panes"):
            with Vertical(id="review-file-pane"):
                yield Label("Changed files")
                yield self.files
            with Vertical(id="review-diff-pane"):
                yield self.title_line
                yield self.diff
                with Horizontal(classes="review-actions"):
                    yield self.accept_button
                    yield self.reject_button
                    yield self.reset_button
        yield self.counts
        yield Label("Applies unstaged to the workspace.")
        yield self.error_scroll
        with Horizontal(classes="review-actions"):
            yield self.back_button
            yield self.apply_button
        yield Label(
            "^H Files · ^L Diff · N/P Hunk · A/R/U Decide · Shift+A/R Rest · Esc Back",
            id="hints",
        )

    def on_resize(self, event: Resize) -> None:
        compact = event.size.width < 58
        self.accept_button.label = "Accept" if compact else "A Accept"
        self.reject_button.label = "Reject" if compact else "R Reject"
        self.reset_button.label = "Reset" if compact else "U Reset"
        self._refresh_controls()

    def on_mount(self) -> None:
        self.error_scroll.display = False
        self.files.add_options(
            Option(self._option(index)) for index in range(len(self.session.review.files))
        )
        self.files.highlighted = self.session.selected
        self.files.focus()
        self._preview()
        self._refresh_controls()

    def _path(self, index: int) -> str:
        file = self.session.review.files[index]
        if file.source and file.destination and file.source != file.destination:
            return plain(f"{file.source} → {file.destination}")
        return plain(file.destination or file.source or "")

    def _option(self, index: int) -> Text:
        return Text(f"{_DECISIONS[self.session.decisions[index]]}  {self._path(index)}")

    @on(OptionList.OptionHighlighted, "#review-files")
    def _preview(self) -> None:
        index = self.files.highlighted
        if index is None or index == self._preview_index:
            return
        self.session.selected = self._preview_index = index
        file = self.session.review.files[index]
        title = f"{self._path(index)} · {file.kind}"
        self.title_line.update(title)
        self.title_line.tooltip = Text(title)
        self.diff.load_text("")
        self.run_worker(self._load_diff(index, file.diff), exclusive=True, group="preview")

    async def _load_diff(self, index: int, diff: str) -> None:
        safe = await asyncio.to_thread(plain, diff, multiline=True, tabs=True)
        if self._preview_index == index:
            self.diff.load_text(safe)
            self.diff.scroll_home(animate=False)

    @on(OptionList.OptionSelected, "#review-files")
    def action_focus_diff(self) -> None:
        self.diff.focus()

    def action_focus_files(self) -> None:
        self.files.focus()

    def _refresh_controls(self) -> None:
        accepted = self.session.decisions.count(True)
        rejected = self.session.decisions.count(False)
        pending = self.session.decisions.count(None)
        self.counts.update(f"{accepted} Accepted · {rejected} Rejected · {pending} Pending")
        if self.busy:
            label = "Applying…" if accepted else "Finishing…"
        elif not pending and not accepted:
            label = "Finish review"
        else:
            label = (
                f"Apply ({accepted})" if self.size.width < 46 else f"Apply accepted ({accepted})"
            )
        self.apply_button.label = label
        self.apply_button.disabled = self.busy or bool(pending)
        for button in (self.back_button, self.accept_button, self.reject_button, self.reset_button):
            button.disabled = self.busy

    def action_decide(self, action: str) -> None:
        index = self.files.highlighted
        if self.busy or index is None:
            return
        self.session.decisions[index] = {"accept": True, "reject": False, "reset": None}[action]
        self.files.replace_option_prompt_at_index(index, self._option(index))
        self.error_scroll.display = False
        self._refresh_controls()

    def action_decide_remaining(self, action: str) -> None:
        if self.busy:
            return
        value = action == "accept"
        changed = False
        for index, current in enumerate(self.session.decisions):
            if current is None:
                self.session.decisions[index] = value
                self.files.replace_option_prompt_at_index(index, self._option(index))
                changed = True
        if changed:
            self.error_scroll.display = False
            self._refresh_controls()

    def action_jump_hunk(self, direction: int) -> None:
        lines = self.diff.document.lines
        if not lines:
            return
        hunks = [idx for idx, line in enumerate(lines) if line.startswith("@@")]
        if not hunks:
            return
        cursor_row = self.diff.cursor_location[0]
        if direction > 0:
            target = next((row for row in hunks if row > cursor_row), hunks[0])
        else:
            target = next((row for row in reversed(hunks) if row < cursor_row), hunks[-1])
        self.diff.move_cursor((target, 0))
        self.diff.scroll_cursor_visible(animate=False)

    def action_back(self) -> None:
        if not self.busy:
            self.dismiss(None)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        if event.button is self.back_button:
            self.action_back()
        elif event.button is self.apply_button:
            if self.busy or None in self.session.decisions:
                return
            decisions = tuple(decision is True for decision in self.session.decisions)
            self.busy = True
            self.error_scroll.display = False
            self._refresh_controls()
            self.run_worker(self._complete(decisions), exit_on_error=False, group="apply")
        elif event.button.name:
            self.action_decide(event.button.name)

    async def _complete(self, decisions: tuple[bool, ...]) -> None:
        try:
            await self.execution.complete_review(self.session.review.run_id, decisions)
        except ExecutionError as exc:
            self._show_review_error(plain(str(exc), multiline=True))
        except Exception as exc:
            self._show_review_error(f"Unexpected review error ({type(exc).__name__}).")
        else:
            self.dismiss((decisions.count(True), decisions.count(False)))

    def _show_review_error(self, message: str) -> None:
        self.error.update(message)
        self.error_scroll.display = True
        self.error_scroll.scroll_home(animate=False)
        self.busy = False
        self._refresh_controls()
        self.apply_button.focus()
