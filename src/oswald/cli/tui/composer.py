"""Task input with committed-path and slash-command completion."""

import heapq
import json
import re
from dataclasses import dataclass
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import OptionList, TextArea
from textual.widgets.option_list import Option

from oswald.cli.tui.display import plain
from oswald.cli.tui.editor import WrappedEditor

COMMANDS = {
    "/resume": "Browse saved runs",
    "/help": "Show commands and shortcuts",
    "/exit": "Exit Oswald",
    "/clear": "Clear the transcript",
    "/model": "Configure models, API keys, and agent routing",
    "/api": "Add or edit model API keys and provider URLs",
}
_MENTION = re.compile(r'(?<!\S)@(?:"(?:[^"\\]|\\.)*(?:"|$)|[^\s"]*)')


@dataclass(frozen=True, slots=True)
class Mention:
    start: int
    end: int
    query: str


def active_mention(value: str, cursor: int) -> Mention | None:
    for match in _MENTION.finditer(value):
        if match.start() < cursor <= match.end():
            return Mention(match.start(), match.end(), value[match.start() + 1 : cursor].strip('"'))
    return None


def _rank(path: str, query: str) -> tuple[int, int, int, str] | None:
    folded = path.casefold()
    if folded.startswith(query):
        return (0, 0, len(path), path)
    position = folded.find(query)
    if position != -1:
        return (1, position, len(path), path)
    index = 0
    start = -1
    for character in query:
        index = folded.find(character, index)
        if index == -1:
            return None
        if start == -1:
            start = index
        index += 1
    return (2, index - start, len(path), path)


class Composer(Vertical):
    suggesting = reactive(False)
    drafting = reactive(False)
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", show=False, priority=True),
        Binding("shift+enter", "new_line", show=False, priority=True),
        Binding("up", "suggestion_up", show=False, priority=True),
        Binding("down", "suggestion_down", show=False, priority=True),
        Binding("tab", "complete", show=False, priority=True),
        Binding("escape", "dismiss_suggestions", show=False, priority=True),
    ]

    class Submitted(Message):
        def __init__(self, request: str, *, is_command: bool) -> None:
            super().__init__()
            self.request = request
            self.is_command = is_command

    class PathSearchStarted(Message):
        pass

    def __init__(self) -> None:
        super().__init__(id="composer")
        self.paths: tuple[tuple[str, bool], ...] = ()
        self._matches: list[str] = []
        self._mention: Mention | None = None
        self._dismissed: tuple[str, int] | None = None
        self.prompt = WrappedEditor(placeholder="Describe a task", id="task-input")
        self.suggestions = OptionList(id="suggestions")
        self.suggestions.can_focus = False

    def compose(self) -> ComposeResult:
        yield self.suggestions
        yield self.prompt

    def on_mount(self) -> None:
        self.suggestions.display = False
        self.watch(self.prompt, "selection", self.refresh_suggestions, init=False)

    def refresh_suggestions(self) -> None:
        value = self.prompt.text
        self.drafting = bool(value)
        cursor = self.prompt.document_index(self.prompt.cursor_location)
        previous_mention = self._mention
        self._mention = active_mention(value, cursor)
        options = []
        self._matches = []
        if self._dismissed != (value, cursor):
            stripped = value.lstrip()
            if stripped.startswith("/") and not any(char.isspace() for char in stripped):
                for command, description in COMMANDS.items():
                    if command.startswith(stripped):
                        self._matches.append(command)
                        options.append(
                            Option(Text.assemble((f"{command:<9}", "bold"), description))
                        )
                self._mention = None
            elif self._mention is not None:
                if previous_mention is None or previous_mention.start != self._mention.start:
                    self.post_message(self.PathSearchStarted())
                query = self._mention.query.casefold()
                ranked = (
                    (rank, directory)
                    for path, directory in self.paths
                    if (rank := _rank(path, query)) is not None
                )
                for rank, directory in heapq.nsmallest(8, ranked):
                    path = rank[-1]
                    self._matches.append(path)
                    label = f"{path}/  · directory" if directory else f"{path}  · file"
                    options.append(Option(Text(plain(label))))
        self.suggestions.set_options(options)
        self.suggestions.highlighted = 0 if options else None
        self.suggestions.display = bool(options)
        self.suggesting = bool(options)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in {"submit", "new_line"}:
            return self.prompt.has_focus and not self.prompt.disabled
        if action in {"suggestion_up", "suggestion_down", "complete", "dismiss_suggestions"}:
            return bool(self._matches) and self.prompt.has_focus
        return super().check_action(action, parameters)

    @on(TextArea.Changed)
    def _changed(self) -> None:
        self.refresh_suggestions()

    def action_submit(self) -> None:
        # Priority bindings run before the editor processes earlier keys in a terminal burst.
        self.prompt.call_later(self._submit_current)

    def _submit_current(self) -> None:
        if self._matches and self.prompt.text not in COMMANDS:
            self.action_complete()
        else:
            draft = self.prompt.snapshot()
            if (value := draft.text).strip():
                self.post_message(
                    self.Submitted(value, is_command=draft.preview.lstrip().startswith("/"))
                )

    def action_new_line(self) -> None:
        self.prompt.replace("\n", *self.prompt.selection, maintain_selection_offset=False)

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.action_complete()

    def action_suggestion_up(self) -> None:
        self.suggestions.action_cursor_up()

    def action_suggestion_down(self) -> None:
        self.suggestions.action_cursor_down()

    def action_dismiss_suggestions(self) -> None:
        self._dismissed = (
            self.prompt.text,
            self.prompt.document_index(self.prompt.cursor_location),
        )
        self.refresh_suggestions()

    def action_complete(self) -> None:
        index = self.suggestions.highlighted
        if index is None or index >= len(self._matches):
            return
        match = self._matches[index]
        if self._mention is None:
            self.prompt.replace(
                match, (0, 0), self.prompt.document.end, maintain_selection_offset=False
            )
        else:
            mention = self._mention
            path = (
                json.dumps(match, ensure_ascii=False)
                if any(char.isspace() or char == '"' for char in match)
                else match
            )
            suffix = self.prompt.text[mention.end :]
            self.prompt.replace(
                f"@{path}" + ("" if suffix.startswith(" ") else " "),
                self.prompt.location_at(mention.start),
                self.prompt.location_at(mention.end),
                maintain_selection_offset=False,
            )
            if suffix.startswith(" "):
                self.prompt.move_cursor_relative(columns=1)
        self.action_dismiss_suggestions()
        self.prompt.focus()
