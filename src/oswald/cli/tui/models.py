"""Bottom-docked model, API key, provider URL, and per-agent routing panel."""

from dataclasses import dataclass
from typing import ClassVar, Literal

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.events import Key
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
    ProviderInfo,
)

_AGENT_TARGETS: tuple[tuple[AgentTarget, str], ...] = (
    ("all", "All"),
    ("planner", "Planner"),
    ("coder", "Coder"),
    ("tester", "Tester"),
    ("reviewer", "Reviewer"),
)
_AGENT_NAMES: tuple[AgentName, ...] = ("planner", "coder", "tester", "reviewer")


@dataclass(frozen=True, slots=True)
class _ChoiceItem:
    kind: Literal["entry", "add", "custom", "provider"]
    entry: ConfiguredModel | None = None
    provider: ProviderInfo | None = None
    model_id: str = ""


def _short_model(model: str, limit: int = 18) -> str:
    short = model.split("/", 1)[-1] if "/" in model else model
    return short if len(short) <= limit else short[: limit - 1] + "…"


class ModelPanel(Vertical):
    """Bottom-up panel for configuring models, API keys, provider URLs, and agent routing."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close_or_cancel", show=False, priority=True),
    ]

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
        self._confirming_save = False
        self._busy = False
        self._choices: list[_ChoiceItem] = []

        self.heading = Label("Models & Providers", id="model-heading", markup=False)
        self.agent_summary = Label("", id="model-agent-summary", markup=False)
        self.feedback = Label("", id="model-feedback", markup=False)
        self.agent_buttons: dict[AgentTarget, Button] = {
            target: Button(label, id=f"model-target-{target}", classes="model-target")
            for target, label in _AGENT_TARGETS
        }

        # Browse / assign view widgets
        self.browse_box = Vertical(id="model-browse")
        self.search = Input(
            placeholder="Filter or type model ID (e.g. openai/gpt-4o)",
            id="model-search",
        )
        self.options = OptionList(id="model-options")
        self.assign_btn = Button("Assign", id="model-assign", variant="primary")
        self.add_btn = Button("+ Add", id="model-add")
        self.edit_btn = Button("Edit", id="model-edit")
        self.delete_btn = Button("Delete", id="model-delete")
        self.save_btn = Button("Save", id="model-save")
        self.done_btn = Button("Done", id="model-done")

        # Save-to-disk confirmation bar
        self.persist_bar = Horizontal(id="model-persist-confirm")
        self.persist_prompt = Label("", id="model-persist-label", markup=False)
        self.persist_confirm_btn = Button("Confirm Save", id="model-persist-yes", variant="primary")
        self.persist_cancel_btn = Button("Cancel", id="model-persist-no")

        # Add / Edit entry form widgets
        self.form_container = Vertical(id="model-form-container")
        self.form_box = VerticalScroll(id="model-form")
        self.label_input = Input(placeholder="Display name (optional)", id="entry-label")
        self.model_input = Input(
            placeholder="LiteLLM model ID (e.g. openai/gpt-4o, ollama/qwen3.5:9b)",
            id="entry-model",
        )
        self.key_input = Input(
            placeholder="API key (optional for local endpoints)",
            password=True,
            id="entry-key",
        )
        self.url_input = Input(
            placeholder="Provider base URL (optional, e.g. http://localhost:11434/v1)",
            id="entry-url",
        )
        self.role_checks: dict[AgentName, Checkbox] = {
            role: Checkbox(role.title(), id=f"entry-role-{role}", classes="entry-role")
            for role in _AGENT_NAMES
        }
        self.entry_save_btn = Button("Save Entry", id="entry-save", variant="primary")
        self.entry_cancel_btn = Button("Cancel", id="entry-cancel")

    def compose(self) -> ComposeResult:
        yield self.heading
        with Horizontal(id="model-agent-tabs"):
            for target, _ in _AGENT_TARGETS:
                yield self.agent_buttons[target]
        yield self.agent_summary
        with self.browse_box:
            yield self.search
            yield self.options
            with self.persist_bar:
                yield self.persist_prompt
                yield self.persist_confirm_btn
                yield self.persist_cancel_btn
            with Grid(id="model-actions"):
                yield self.assign_btn
                yield self.add_btn
                yield self.edit_btn
                yield self.delete_btn
                yield self.save_btn
                yield self.done_btn
        with self.form_container:
            with self.form_box:
                yield Label("Model ID", classes="model-field-label")
                yield self.model_input
                yield Label("Label", classes="model-field-label")
                yield self.label_input
                yield Label("API Key (masked)", classes="model-field-label")
                yield self.key_input
                yield Label("Provider Base URL", classes="model-field-label")
                yield self.url_input
                yield Label("Assign to agents", classes="model-field-label")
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
        self.persist_bar.display = False
        self.feedback.display = False
        self._sync_view()
        if self._start_in_form:
            self._open_form(None)
        else:
            self._show_browse()

    def _set_feedback(self, message: str, *, is_error: bool = False) -> None:
        self.feedback.set_class(is_error, "error")
        self.feedback.update(plain(message))
        self.feedback.display = bool(message)

    def _sync_view(self) -> None:
        state_tag = "unsaved changes" if self.view.has_unsaved_changes else "saved"
        ready_tag = "ready" if self.view.providers_ready else "missing provider"
        self.heading.update(f"Models & Providers · {ready_tag} · {state_tag}")

        agents_by_role = {agent.role: agent for agent in self.view.agents}
        for target, title in _AGENT_TARGETS:
            btn = self.agent_buttons[target]
            btn.variant = "primary" if target == self.target else "default"
            if target == "all":
                mark = "✓" if self.view.providers_ready else "!"
            else:
                mark = "✓" if agents_by_role[target].configured else "!"
            btn.label = f"{title} {mark}"

        if self.target == "all":
            summary = " · ".join(
                f"{a.role.title()}: {_short_model(a.model, 24)}" for a in self.view.agents
            )
        else:
            agent = agents_by_role[self.target]
            status_word = "ready" if agent.configured else "missing provider/key"
            summary = f"{agent.role.title()}: {agent.model} ({status_word})"
        self.agent_summary.update(plain(summary))

        self._refresh_options()

    def _refresh_options(self) -> None:
        query = self.search.value.strip()
        words = query.casefold().split()
        items: list[_ChoiceItem] = []
        options: list[Option] = []

        for entry in self.view.entries:
            searchable = f"{entry.label} {entry.model} {entry.provider} {entry.base_url or ''}"
            if all(word in searchable.casefold() for word in words):
                items.append(_ChoiceItem(kind="entry", entry=entry))
                key_text = f"key {entry.masked_key}" if entry.has_key else "no key"
                url_text = f" · {plain(entry.base_url)}" if entry.base_url else ""
                line = Text(plain(f"{entry.label} · {entry.model}"))
                line.append(
                    plain(f"\n{entry.provider} · {key_text}{url_text}"),
                    style="dim",
                )
                options.append(Option(line))

        if query and not any(ch.isspace() for ch in query):
            items.append(_ChoiceItem(kind="custom", model_id=query))
            options.append(
                Option(
                    Text(f"Assign custom model '{plain(query)}'").append(
                        f"\nApplies to {self.target}", style="dim"
                    )
                )
            )

        items.append(
            _ChoiceItem(
                kind="add",
                model_id=query if query and not any(ch.isspace() for ch in query) else "",
            )
        )
        options.append(Option(Text("+ Add model / API key / provider URL", style="bold")))

        for provider in self.view.providers:
            prefixes = ", ".join(provider.prefixes)
            searchable = f"{provider.name} {prefixes} {provider.api_key_env or ''}"
            if all(word in searchable.casefold() for word in words):
                items.append(_ChoiceItem(kind="provider", provider=provider))
                env_desc = (
                    f"{provider.api_key_env} ({'set' if provider.env_configured else 'unset'})"
                    if provider.api_key_env
                    else "no API key required"
                )
                line = Text(plain(f"Provider · {provider.name} ({prefixes})"))
                line.append(plain(f"\n{env_desc} · Select to configure"), style="dim")
                options.append(Option(line))

        self._choices = items
        self.options.set_options(options)
        self.options.highlighted = 0 if options else None
        self._update_entry_buttons()

    def _selected_choice(self) -> _ChoiceItem | None:
        idx = self.options.highlighted
        if idx is None or idx >= len(self._choices):
            return None
        return self._choices[idx]

    def _update_entry_buttons(self) -> None:
        choice = self._selected_choice()
        has_entry = choice is not None and choice.kind == "entry"
        self.edit_btn.disabled = not has_entry
        self.delete_btn.disabled = not has_entry
        self.assign_btn.disabled = choice is None

    def _show_browse(self) -> None:
        self.form_container.display = False
        self.browse_box.display = True
        self.search.focus()

    def _open_form(self, entry: ConfiguredModel | None, *, preset_model: str = "") -> None:
        self._confirming_save = False
        self.persist_bar.display = False
        self._editing_id = entry.id if entry is not None else None
        self.browse_box.display = False
        self.form_container.display = True

        if entry is not None:
            self.label_input.value = entry.label if entry.label != entry.model else ""
            self.model_input.value = entry.model
            self.key_input.value = ""
            self.key_input.placeholder = (
                f"Unchanged ({entry.masked_key}) — enter new key to replace"
                if entry.has_key
                else "API key (optional for local endpoints)"
            )
            self.url_input.value = entry.base_url or ""
            assigned = {a.role for a in self.view.agents if a.entry_id == entry.id}
            for role in _AGENT_NAMES:
                self.role_checks[role].value = role in assigned
        else:
            self.label_input.value = ""
            self.model_input.value = preset_model
            self.key_input.value = ""
            self.key_input.placeholder = "API key (optional for local endpoints)"
            self.url_input.value = ""
            for role in _AGENT_NAMES:
                self.role_checks[role].value = self.target in ("all", role)

        self._set_feedback("")
        self.model_input.focus()

    @on(Input.Changed, "#model-search")
    def _filter_changed(self) -> None:
        self._refresh_options()

    @on(OptionList.OptionHighlighted, "#model-options")
    def _option_highlighted(self) -> None:
        self._update_entry_buttons()

    @on(Input.Submitted, "#model-search")
    @on(OptionList.OptionSelected, "#model-options")
    def _activate_option(self, event: Input.Submitted | OptionList.OptionSelected) -> None:
        event.stop()
        self._activate_current_choice()

    def _activate_current_choice(self) -> None:
        if self._busy:
            return
        choice = self._selected_choice()
        if choice is None:
            return
        if choice.kind == "add":
            self._open_form(None, preset_model=choice.model_id)
        elif choice.kind == "provider" and choice.provider is not None:
            prefix = choice.provider.prefixes[0] if choice.provider.prefixes else ""
            self._open_form(None, preset_model=prefix)
        elif choice.kind == "entry" and choice.entry is not None:
            self._run_assign(entry_id=choice.entry.id, model=None)
        elif choice.kind == "custom" and choice.model_id:
            self._run_assign(entry_id=None, model=choice.model_id)

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._busy:
            return
        btn = event.button
        for target, _ in _AGENT_TARGETS:
            if btn is self.agent_buttons[target]:
                self.target = target
                self._sync_view()
                return

        if btn is self.assign_btn:
            self._activate_current_choice()
        elif btn is self.add_btn:
            query = self.search.value.strip()
            preset = query if query and not any(ch.isspace() for ch in query) else ""
            self._open_form(None, preset_model=preset)
        elif btn is self.edit_btn:
            choice = self._selected_choice()
            if choice and choice.kind == "entry" and choice.entry is not None:
                self._open_form(choice.entry)
        elif btn is self.delete_btn:
            choice = self._selected_choice()
            if choice and choice.kind == "entry" and choice.entry is not None:
                self._run_delete(choice.entry.id)
        elif btn is self.save_btn:
            self._confirming_save = True
            self.persist_prompt.update(f"Save config to {plain(self.view.config_path)}?")
            self.persist_bar.display = True
            self.persist_confirm_btn.focus()
        elif btn is self.persist_cancel_btn:
            self._confirming_save = False
            self.persist_bar.display = False
            self.search.focus()
        elif btn is self.persist_confirm_btn:
            self._run_persist()
        elif btn is self.done_btn:
            self.post_message(self.Closed(self.view))
        elif btn is self.entry_cancel_btn:
            self._set_feedback("")
            self._show_browse()
        elif btn is self.entry_save_btn:
            self._submit_entry()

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
    async def _run_assign(self, *, entry_id: str | None, model: str | None) -> None:
        self._busy = True
        try:
            self.view = await self.execution.select_agent_model(
                self.target, entry_id=entry_id, model=model
            )
            self._sync_view()
            self._set_feedback(f"Updated {self.target} model.")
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
            self._set_feedback("Saved model entry in session. Click Save to persist to disk.")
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
            self._set_feedback("Deleted model entry.")
        except ExecutionError as exc:
            self._set_feedback(str(exc), is_error=True)
        finally:
            self._busy = False

    @work(exclusive=True, exit_on_error=False)
    async def _run_persist(self) -> None:
        self._busy = True
        try:
            self.view = await self.execution.persist_models()
            self._confirming_save = False
            self.persist_bar.display = False
            self._sync_view()
            self._set_feedback(f"Saved configuration to {self.view.config_path}")
            self.search.focus()
        except ExecutionError as exc:
            self._set_feedback(str(exc), is_error=True)
        finally:
            self._busy = False

    def action_close_or_cancel(self) -> None:
        if self._busy:
            return
        if self.form_container.display:
            self._set_feedback("")
            self._show_browse()
            return
        if self._confirming_save:
            self._confirming_save = False
            self.persist_bar.display = False
            self.search.focus()
            return
        self.post_message(self.Closed(self.view))

    def on_key(self, event: Key) -> None:
        if self.search.has_focus and event.key in {"up", "down"}:
            event.stop()
            event.prevent_default()
            if event.key == "up":
                self.options.action_cursor_up()
            else:
                self.options.action_cursor_down()
