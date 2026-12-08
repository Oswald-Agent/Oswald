"""Searchable keyboard-driven picker for saved run summaries."""

from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.events import Key
from textual.screen import ModalScreen
from textual.widgets import Checkbox, Input, Label, OptionList
from textual.widgets.option_list import Option

from oswald.cli.tui.display import plain
from oswald.core.services.interactive import SavedRun


class RunPicker(ModalScreen[str | None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss", show=False)]

    def __init__(self, runs: tuple[SavedRun, ...]) -> None:
        super().__init__()
        self.runs = runs
        self.visible_runs: list[SavedRun] = []
        self.search = Input(
            placeholder="Search title, repository, status, or stage", id="run-search"
        )
        self.options = OptionList(id="run-options")
        self.all_projects = Checkbox("All repositories", id="all-projects")
        self.detail = Label("", id="run-detail", markup=False)

    def compose(self) -> ComposeResult:
        with Vertical(id="run-picker"):
            yield Label("Resume a saved run")
            yield self.search
            yield self.all_projects
            yield self.options
            yield self.detail

    def on_mount(self) -> None:
        self._filter()
        self.search.focus()

    @on(Input.Changed)
    @on(Checkbox.Changed)
    def _filter(self) -> None:
        words = self.search.value.casefold().split()
        self.visible_runs = [
            run
            for run in self.runs
            if (self.all_projects.value or run.current_project)
            and all(
                word in f"{run.title} {run.repository} {run.state} {run.stage}".casefold()
                for word in words
            )
        ]
        self.options.set_options(
            Option(
                Text(plain(f"{run.title}\n", multiline=True)).append(
                    plain(
                        f"{run.activity.astimezone():%Y-%m-%d %H:%M}  ·  {run.state}  ·  {run.stage}"
                        + (
                            f"  ·  {run.repository}"
                            if self.all_projects.value and run.repository
                            else ""
                        )
                    ),
                    style="dim",
                )
            )
            for run in self.visible_runs
        )
        self.options.highlighted = 0 if self.visible_runs else None
        self._detail()

    @on(OptionList.OptionHighlighted)
    def _detail(self) -> None:
        index = self.options.highlighted
        if index is None or index >= len(self.visible_runs):
            if not self.runs:
                hint = "No saved runs found. Esc Close"
            elif not self.all_projects.value and any(not run.current_project for run in self.runs):
                hint = "No matching runs. Use Tab to include all repositories."
            else:
                hint = "No matching runs. Clear search or Esc Close"
        else:
            hint = self.visible_runs[index].unavailable or "↑↓ Navigate · Enter Open · Esc Close"
        self.detail.update(plain(hint))

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def _choose(self) -> None:
        index = self.options.highlighted
        if index is not None and index < len(self.visible_runs):
            run = self.visible_runs[index]
            if not run.unavailable:
                self.dismiss(run.id)

    def on_key(self, event: Key) -> None:
        # Input keeps focus while arrows move the run highlight.
        if self.search.has_focus and event.key in {"up", "down"}:
            event.stop()
            event.prevent_default()
            if event.key == "up":
                self.options.action_cursor_up()
            else:
                self.options.action_cursor_down()
