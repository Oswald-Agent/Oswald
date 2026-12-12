"""Bottom-docked model, API key, provider URL, and per-agent routing panel."""

from typing import ClassVar

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key, Resize
from textual.message import Message
from textual.widgets import Button, Checkbox, Input, Label, OptionList
from textual.widgets.option_list import Option

from oswald.cli.tui.display import plain
from oswald.core.services.interactive import (
    AgentName,
    AgentTarget,
    ConfiguredModel,
    ExecutionError,
    InteractiveExecution,
    ModelConfigView,
    ModelEntryInput,
)

_AGENT_TARGETS: tuple[tuple[AgentTarget, str], ...] = (
    ("all", "All"),
    ("planner", "Planner"),
    ("coder", "Coder"),
    ("tester", "Tester"),
    ("reviewer", "Reviewer"),
)
_AGENT_NAMES: tuple[AgentName, ...] = ("planner", "coder", "tester", "reviewer")


def _short_model(model: str, limit: int = 24) -> str:
    short = model.split("/", 1)[-1] if "/" in model else model
    return short if len(short) <= limit else short[: limit - 1] + "…"


class ModelPanel(Vertical):
    """Bottom-up panel for configuring models, API keys, provider URLs, and agent routing."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close_or_cancel", show=False, priority=True),
        Binding("a", "add_entry", show=False),
        Binding("e", "edit_entry", show=False),
        Binding("d", "delete_entry", show=False),
        Binding("delete", "delete_entry", show=False),
        Binding("left", "prev_target", show=False),
        Binding("right", "next_target", show=False),
        Binding("1", "select_target('all')", show=False),
        Binding("2", "select_target('planner')", show=False),
        Binding("3", "select_target('coder')", show=False),
        Binding("4", "select_target('tester')", show=False),
        Binding("5", "select_target('reviewer')", show=False),
    ]

    class ModeChanged(Message):
        pass

    class Closed(Message):
        def __init__(self, view: ModelConfigView) -> None:
            super().__init__()
            self.view = view

    def __init__(
        self,
        execution: InteractiveExecution,
        initial_view: ModelConfigView,
        *,
        start_in_form: bool = False,
    ) -> None:
        super().__init__(id="model-panel")
        self.execution = execution
        self.view = initial_view
        self.target: AgentTarget = "all"
        self._start_in_form = start_in_form
        self._editing_id: str | None = None
        self._busy = False
        self._visible_entries: list[ConfiguredModel] = []

        self.heading = Label("Models", id="model-heading", markup=False)
        self.status_badge = Label("", id="model-status-badge", markup=False)
        self.agent_summary = Label("", id="model-agent-summary", markup=False)
        self.empty_label = Label(
            "No models added yet. Press A to add a model, API key, and provider URL.",
            id="model-empty",
            markup=False,
        )
        self.feedback = Label("", id="model-feedback", markup=False)
        self.agent_buttons: dict[AgentTarget, Button] = {
            target: Button(label, id=f"model-target-{target}", classes="model-target")
            for target, label in _AGENT_TARGETS
        }

        # Browse / assign view widgets
        self.browse_box = Vertical(id="model-browse")
        self.options = OptionList(id="model-options")
        self.add_btn = Button("Add", id="model-add")
        self.edit_btn = Button("Edit", id="model-edit")
        self.delete_btn = Button("Delete", id="model-delete")
        self.done_btn = Button("Done", id="model-done", variant="primary")

        # Add / Edit entry form widgets
        self.form_container = Vertical(id="model-form-container")
        self.form_box = VerticalScroll(id="model-form")
        self.model_input = Input(
            placeholder="LiteLLM model ID (e.g. openai/gpt-4o, ollama/qwen3.5:9b)",
            id="entry-model",
        )
        self.label_input = Input(placeholder="Display name (optional)", id="entry-label")
        self.key_input = Input(
            placeholder="API key (optional for local endpoints)",
            password=True,
            id="entry-key",
        )
        self.url_input = Input(
            placeholder="Provider URL (optional, e.g. http://localhost:11434/v1)",
            id="entry-url",
        )
        self.role_checks: dict[AgentName, Checkbox] = {
            role: Checkbox(role.title(), id=f"entry-role-{role}", classes="entry-role")
            for role in _AGENT_NAMES
        }
        self.entry_save_btn = Button("Save", id="entry-save", variant="primary")
        self.entry_cancel_btn = Button("Cancel", id="entry-cancel")

    def compose(self) -> ComposeResult:
        with Horizontal(id="model-header"):
            yield self.heading
            yield self.status_badge
        with Horizontal(id="model-agent-tabs"):
            for target, _ in _AGENT_TARGETS:
                yield self.agent_buttons[target]
        yield self.agent_summary
        with self.browse_box:
            yield self.empty_label
            yield self.options
            with Horizontal(id="model-actions"):
                yield self.add_btn
                yield self.edit_btn
                yield self.delete_btn
                yield self.done_btn
        with self.form_container:
            with self.form_box:
                yield Label("Model ID", classes="model-field-label")
                yield self.model_input
                yield Label("Label", classes="model-field-label")
                yield self.label_input
                yield Label("API Key (masked)", classes="model-field-label")
                yield self.key_input
                yield Label("Provider URL", classes="model-field-label")
                yield self.url_input
                yield Label("Assign to", classes="model-field-label")
                with Horizontal(id="model-role-checks"):
                    for role in _AGENT_NAMES:
                        yield self.role_checks[role]
            with Horizontal(id="model-form-actions"):
                yield self.entry_save_btn
                yield self.entry_cancel_btn
        yield self.feedback

    def on_mount(self) -> None:
        for button in self.query(Button):
            button.active_effect_duration = 0
        self.feedback.display = False
        self._sync_view()
        if self._start_in_form:
            self._open_form(None)
        else:
            self._show_browse()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in {
            "add_entry",
            "edit_entry",
            "delete_entry",
            "prev_target",
            "next_target",
            "select_target",
        }:
            return self.browse_box.display and not self._busy
        return super().check_action(action, parameters)

    def _set_feedback(self, message: str, *, is_error: bool = False) -> None:
        self.feedback.set_class(is_error, "error")
        self.feedback.update(plain(message))
        self.feedback.display = bool(message)

    def _sync_view(self) -> None:
        self.status_badge.update("ready" if self.view.providers_ready else "no provider")

        self._target_labels(self.size.width)
        self._refresh_options()

    def on_resize(self, event: Resize) -> None:
        self._target_labels(event.size.width)

    def _target_labels(self, width: int) -> None:
        agents_by_role = {agent.role: agent for agent in self.view.agents}
        for target, title in _AGENT_TARGETS:
            if width < 48:
                title = {
                    "planner": "Plan",
                    "coder": "Code",
                    "tester": "Test",
                    "reviewer": "Review",
                }.get(target, title)
            btn = self.agent_buttons[target]
            btn.variant = "primary" if target == self.target else "default"
            if target == "all":
                btn.label = title if self.view.providers_ready else f"{title}!"
            else:
                btn.label = title if agents_by_role[target].configured else f"{title}!"

        if self.target == "all":
            configured = [
                f"{a.role.title()}: {_short_model(a.model)}" for a in self.view.agents if a.model
            ]
            summary = " · ".join(configured) if configured else "No models configured"
        else:
            agent = agents_by_role[self.target]
            if not agent.model:
                summary = f"{agent.role.title()}: not set"
            else:
                state_text = "ready" if agent.configured else "missing key"
                summary = f"{agent.role.title()}: {agent.model} ({state_text})"
        self.agent_summary.update(plain(summary))

    def _refresh_options(self) -> None:
        previous = self.options.highlighted
        self._visible_entries = list(self.view.entries)
        options: list[Option] = []
        for entry in self._visible_entries:
            parts = [plain(entry.label)]
            if entry.model != entry.label:
                parts.append(plain(entry.model))
            if entry.has_key:
                parts.append(f"key {plain(entry.masked_key)}")
            if entry.base_url:
                parts.append(plain(entry.base_url))
            line = Text(parts[0])
            if len(parts) > 1:
                line.append(" · " + " · ".join(parts[1:]))
            options.append(Option(line))

        has_entries = bool(options)
        self.empty_label.display = not has_entries
        self.options.display = has_entries
        self.options.set_options(options)
        if has_entries:
            self.options.highlighted = (
                min(previous, len(options) - 1) if previous is not None else 0
            )
        else:
            self.options.highlighted = None
        self._update_entry_buttons()

    def _selected_entry(self) -> ConfiguredModel | None:
        idx = self.options.highlighted
        if idx is None or idx >= len(self._visible_entries):
            return None
        return self._visible_entries[idx]

    def _update_entry_buttons(self) -> None:
        has_entry = self._selected_entry() is not None
        self.edit_btn.display = has_entry
        self.delete_btn.display = has_entry
        self.edit_btn.disabled = not has_entry
        self.delete_btn.disabled = not has_entry

    def _focus_browse_default(self) -> None:
        if self._visible_entries:
            self.options.focus()
        else:
            self.add_btn.focus()

    def _show_browse(self) -> None:
        self.form_container.display = False
        self.browse_box.display = True
        self.post_message(self.ModeChanged())
        self._update_entry_buttons()
        self._focus_browse_default()

    def _open_form(self, entry: ConfiguredModel | None) -> None:
        self._editing_id = entry.id if entry is not None else None
        self.browse_box.display = False
        self.form_container.display = True
        self.post_message(self.ModeChanged())

        if entry is not None:
            self.label_input.value = entry.label if entry.label != entry.model else ""
            self.model_input.value = entry.model
            self.key_input.value = ""
            self.key_input.placeholder = (
                f"Unchanged ({entry.masked_key}) - enter new key to replace"
                if entry.has_key
                else "API key (optional for local endpoints)"
            )
            self.url_input.value = entry.base_url or ""
            assigned = {a.role for a in self.view.agents if a.entry_id == entry.id}
            for role in _AGENT_NAMES:
                self.role_checks[role].value = role in assigned
        else:
            self.label_input.value = ""
            self.model_input.value = ""
            self.key_input.value = ""
            self.key_input.placeholder = "API key (optional for local endpoints)"
            self.url_input.value = ""
            for role in _AGENT_NAMES:
                self.role_checks[role].value = self.target in ("all", role)

        self._set_feedback("")
        self.model_input.focus()

    @on(OptionList.OptionHighlighted, "#model-options")
    def _option_highlighted(self) -> None:
        self._update_entry_buttons()

    @on(OptionList.OptionSelected, "#model-options")
    def _option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if not self._busy:
            entry = self._selected_entry()
            if entry is not None:
                self._run_assign(entry_id=entry.id)

    @on(Input.Submitted)
    def _form_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.input is self.model_input:
            self.label_input.focus()
        elif event.input is self.label_input:
            self.key_input.focus()
        elif event.input is self.key_input:
            self.url_input.focus()
        elif event.input is self.url_input:
            self._submit_entry()

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        btn = event.button
        if btn is self.done_btn:
            self.post_message(self.Closed(self.view))
            return
        if self._busy:
            return
        for target, _ in _AGENT_TARGETS:
            if btn is self.agent_buttons[target]:
                self.target = target
                self._sync_view()
                self._focus_browse_default()
                return

        if btn is self.add_btn:
            self.action_add_entry()
        elif btn is self.edit_btn:
            self.action_edit_entry()
        elif btn is self.delete_btn:
            self.action_delete_entry()
        elif btn is self.entry_cancel_btn:
            self._set_feedback("")
            self._show_browse()
        elif btn is self.entry_save_btn:
            self._submit_entry()

    def action_add_entry(self) -> None:
        self._open_form(None)

    def action_edit_entry(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self._open_form(entry)

    def action_delete_entry(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self._run_delete(entry.id)

    def action_select_target(self, target: AgentTarget) -> None:
        self.target = target
        self._sync_view()

    def action_prev_target(self) -> None:
        order = [t for t, _ in _AGENT_TARGETS]
        idx = (order.index(self.target) - 1) % len(order)
        self.target = order[idx]
        self._sync_view()

    def action_next_target(self) -> None:
        order = [t for t, _ in _AGENT_TARGETS]
        idx = (order.index(self.target) + 1) % len(order)
        self.target = order[idx]
        self._sync_view()

    def _submit_entry(self) -> None:
        selected_roles = tuple(role for role in _AGENT_NAMES if self.role_checks[role].value)
        raw_key = self.key_input.value
        api_key = None if self._editing_id is not None and not raw_key else raw_key
        draft = ModelEntryInput(
            id=self._editing_id,
            label=self.label_input.value,
            model=self.model_input.value,
            api_key=api_key,
            base_url=self.url_input.value,
            targets=selected_roles,
        )
        self._run_save_entry(draft)

    @work(exclusive=True, exit_on_error=False)
    async def _run_assign(self, *, entry_id: str) -> None:
        self._busy = True
        try:
            self.view = await self.execution.select_agent_model(self.target, entry_id=entry_id)
            self._sync_view()
            self._set_feedback(f"Assigned to {self.target}.")
        except ExecutionError as exc:
            self._set_feedback(str(exc), is_error=True)
        finally:
            self._busy = False

    @work(exclusive=True, exit_on_error=False)
    async def _run_save_entry(self, draft: ModelEntryInput) -> None:
        self._busy = True
        try:
            self.view = await self.execution.save_model_entry(draft)
            self._editing_id = None
            self._sync_view()
            self._show_browse()
            self._set_feedback("Added.")
        except ExecutionError as exc:
            self._set_feedback(str(exc), is_error=True)
        finally:
            self._busy = False

    @work(exclusive=True, exit_on_error=False)
    async def _run_delete(self, entry_id: str) -> None:
        self._busy = True
        try:
            self.view = await self.execution.delete_model_entry(entry_id)
            self._sync_view()
            self._focus_browse_default()
            self._set_feedback("Deleted.")
        except ExecutionError as exc:
            self._set_feedback(str(exc), is_error=True)
        finally:
            self._busy = False

    def action_close_or_cancel(self) -> None:
        if self.form_container.display:
            if self._busy:
                return
            self._set_feedback("")
            self._show_browse()
            return
        self.post_message(self.Closed(self.view))

    def on_key(self, event: Key) -> None:
        if self.browse_box.display and self._visible_entries:
            if event.key == "up" and not self.options.has_focus:
                event.stop()
                event.prevent_default()
                self.options.focus()
                self.options.action_cursor_up()
            elif event.key == "down" and not self.options.has_focus:
                event.stop()
                event.prevent_default()
                self.options.focus()
                self.options.action_cursor_down()
        elif self.form_container.display and isinstance(self.screen.focused, Input):
            fields = [self.model_input, self.label_input, self.key_input, self.url_input]
            if event.key == "down" and self.screen.focused in fields:
                idx = fields.index(self.screen.focused)
                if idx + 1 < len(fields):
                    event.stop()
                    event.prevent_default()
                    fields[idx + 1].focus()
                else:
                    event.stop()
                    event.prevent_default()
                    self.role_checks["planner"].focus()
            elif event.key == "up" and self.screen.focused in fields:
                idx = fields.index(self.screen.focused)
                if idx > 0:
                    event.stop()
                    event.prevent_default()
                    fields[idx - 1].focus()
