"""Review and edit the saved plan before Coder starts."""

from typing import ClassVar

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key, Resize
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static, TextArea

from oswald.cli.tui.display import plain
from oswald.core.services.interactive import (
    ExecutionError,
    InteractiveExecution,
    Outcome,
    PlanReview,
)

type PlanDecision = PlanReview | Outcome | None

_REVIEW_HINT = "↑↓ PgUp/PgDn Home/End · E Edit · Tab · Esc Later"
_EDIT_HINT = "Ctrl+E Switch field · Ctrl+S Save · Esc Back"


class PlanReviewScreen(ModalScreen[PlanDecision]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "back", priority=True, show=False),
        Binding("e", "edit", show=False),
        Binding("ctrl+e", "switch_field", priority=True, show=False),
        Binding("ctrl+s", "save", priority=True, show=False),
    ]

    def __init__(self, plan: PlanReview, execution: InteractiveExecution) -> None:
        super().__init__()
        self.plan = plan
        self.execution = execution
        self.busy = False
        self.confirming = False
        self.editing = False
        self.discard_pending: tuple[str, str] | None = None
        self.document = Static(self._render_plan(), id="plan-document")
        self.body = VerticalScroll(self.document, id="plan-body")
        self.specification = TextArea(id="plan-specification", soft_wrap=True)
        self.fields = TextArea(id="plan-fields", soft_wrap=True)
        self.editor_heading = Label("Specification · Markdown", id="plan-editor-heading")
        self.editor = Vertical(
            self.editor_heading, self.specification, self.fields, id="plan-editor"
        )
        self.error = Label("", id="plan-error", markup=False)
        self.hint = Label(_REVIEW_HINT, id="plan-hint", markup=False)

    def _render_plan(self) -> Text:
        plan = self.plan
        text = Text(overflow="fold")

        def append(value: str) -> None:
            text.append(plain(value, multiline=True, tabs=True))

        def section(title: str, items: tuple[str, ...]) -> None:
            if items:
                text.append(f"\n\n{title}\n", style="bold")
                append("\n".join(items))

        append(f"{plan.summary}\n\nRepository  {plan.repository}\nBaseline  {plan.baseline[:12]}")
        if plan.steps:
            text.append("\n\nTasks", style="bold")
        for index, step in enumerate(plan.steps):
            action = "Read-only check" if step.action == "check" else step.action.capitalize()
            target = f" · {step.target}" if step.target else ""
            details = f"\n   {step.details}" if step.details else ""
            text.append("\n\n" if index else "\n")
            text.append(plain(f"{step.number}. {action}{target}"), style="bold")
            append(f"\n{step.description}{details}")
        section("Files in scope", tuple(f"• {path}" for path in plan.files))
        section("Dependencies", tuple(f"• {item}" for item in plan.dependencies))
        section("Acceptance criteria", tuple(f"• {item}" for item in plan.acceptance_criteria))
        if plan.specification:
            text.append("\n\nFull specification\n", style="bold")
            spec_lines = plain(plan.specification, multiline=True, tabs=True).splitlines(
                keepends=True
            )
            for spec_line in spec_lines:
                stripped = spec_line.lstrip()
                if stripped.startswith("#"):
                    text.append(spec_line, style="bold cyan")
                elif stripped.startswith("```"):
                    text.append(spec_line, style="dim")
                else:
                    text.append(spec_line)
        return text

    def compose(self) -> ComposeResult:
        with Vertical(id="plan-dialog"):
            yield Label("Review plan", id="plan-heading")
            yield Label(
                "Execution starts after approval.",
                id="plan-intro",
                markup=False,
            )
            yield self.body
            yield self.editor
            yield self.error
            yield self.hint
            with Horizontal(id="plan-actions"):
                yield Button("Approve and run", id="plan-approve", variant="primary")
                yield Button("Review later", id="plan-later")
                yield Button("Cancel run", id="plan-cancel")
                yield Button("Edit plan", id="plan-edit")
            with Horizontal(id="plan-edit-actions"):
                yield Button("Switch field", id="plan-switch")
                yield Button("Back", id="plan-edit-back")
                yield Button("Save edits", id="plan-save", variant="primary")
            with Horizontal(id="plan-confirm-actions"):
                yield Button("Keep plan", id="plan-keep")
                yield Button("Confirm cancellation", id="plan-confirm", variant="error")

    def on_resize(self, event: Resize) -> None:
        compact = event.size.width < 76
        for action, short, full in (
            ("approve", "Run", "Approve and run"),
            ("later", "Later", "Review later"),
            ("cancel", "Cancel", "Cancel run"),
            ("edit", "Edit", "Edit plan"),
            ("switch", "Switch", "Switch field"),
            ("save", "Save", "Save edits"),
            ("confirm", "Confirm cancel", "Confirm cancellation"),
        ):
            button = self.query_one(f"#plan-{action}", Button)
            button.label = short if compact else full
            button.tooltip = full

    def on_mount(self) -> None:
        for button in self.query(Button):
            button.active_effect_duration = 0
        self.error.display = False
        self.editor.display = False
        self.query_one("#plan-edit-actions").display = False
        self.query_one("#plan-confirm-actions").display = False
        self.body.focus()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "edit":
            return not (self.editing or self.confirming or self.busy)
        if action in {"switch_field", "save"}:
            return self.editing and not self.busy
        return super().check_action(action, parameters)

    def on_key(self, event: Key) -> None:
        if self.busy or self.editing:
            return
        if event.key in {"left", "right"} and isinstance(self.focused, Button):
            event.stop()
            event.prevent_default()
            if event.key == "right":
                self.focus_next()
            else:
                self.focus_previous()

    def _plain_spec(self) -> str:
        return plain(self.plan.specification, multiline=True, tabs=True)

    def _plain_fields(self) -> str:
        return plain(self.plan.fields_json, multiline=True, tabs=True)

    def action_edit(self) -> None:
        if not self.check_action("edit", ()):
            return
        self.editing = True
        self.discard_pending = None
        self.specification.load_text(self._plain_spec())
        self.fields.load_text(self._plain_fields())
        self._show_editor(fields=False)

    def _show_editor(self, *, fields: bool) -> None:
        self.body.display = not self.editing
        self.editor.display = self.editing
        self.specification.display = self.editing and not fields
        self.fields.display = self.editing and fields
        self.query_one("#plan-actions").display = not self.editing
        self.query_one("#plan-edit-actions").display = self.editing
        self.hint.update(_EDIT_HINT if self.editing else _REVIEW_HINT)
        self.error.display = False
        if self.editing:
            self.editor_heading.update(
                "Plan fields · JSON" if fields else "Specification · Markdown"
            )
            (self.fields if fields else self.specification).focus()
        else:
            self.body.focus()

    def action_switch_field(self) -> None:
        if self.editing and not self.busy:
            self.discard_pending = None
            self._show_editor(fields=not self.fields.display)

    @on(TextArea.Changed)
    def _edited(self) -> None:
        if self.discard_pending is not None and self.discard_pending != (
            self.specification.text,
            self.fields.text,
        ):
            self.discard_pending = None
            self.hint.update(_EDIT_HINT)

    def action_save(self) -> None:
        if self.editing and not self.busy:
            self.busy = True
            self.query_one("#plan-edit-actions").disabled = True
            self.specification.read_only = self.fields.read_only = True
            self._save()

    @work(exit_on_error=False)
    async def _save(self) -> None:
        # Preserve the original bytes when a field is unchanged.
        specification = self.specification.text
        if specification == self._plain_spec():
            specification = self.plan.specification
        fields_json = self.fields.text
        if fields_json == self._plain_fields():
            fields_json = self.plan.fields_json
        try:
            self.plan = await self.execution.save_plan(
                self.plan,
                specification=specification,
                fields_json=fields_json,
            )
        except ExecutionError as exc:
            self.error.update(plain(str(exc), multiline=True))
            self.error.display = True
        except Exception as exc:
            self.error.update(f"Unexpected save error ({type(exc).__name__}).")
            self.error.display = True
        else:
            self.editing = False
            self.document.update(self._render_plan())
            self._show_editor(fields=False)
            self.body.scroll_home(animate=False, immediate=True)
            self.hint.update(f"Edits saved · {_REVIEW_HINT}")
        finally:
            self.busy = False
            self.query_one("#plan-edit-actions").disabled = False
            self.specification.read_only = self.fields.read_only = False
            if self.editing:
                (self.fields if self.fields.display else self.specification).focus()

    def _confirm(self, confirming: bool) -> None:
        self.confirming = confirming
        self.error.display = False
        self.query_one("#plan-actions").display = not confirming
        self.query_one("#plan-confirm-actions").display = confirming
        self.hint.update(
            "Cancel this run? The report is kept. To start again, submit a new task."
            if confirming
            else _REVIEW_HINT
        )
        self.query_one("#plan-keep" if confirming else "#plan-cancel").focus()

    def action_back(self) -> None:
        if self.busy:
            return
        if self.confirming:
            self._confirm(False)
        elif self.editing:
            dirty = (
                self.specification.text != self._plain_spec()
                or self.fields.text != self._plain_fields()
            )
            draft = (self.specification.text, self.fields.text)
            if dirty and draft != self.discard_pending:
                self.discard_pending = draft
                self.hint.update("Esc or Back again discards edits · Ctrl+S saves")
                return
            self.editing = False
            self.discard_pending = None
            self._show_editor(fields=False)
        else:
            self.dismiss(None)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        if self.busy:
            return
        match event.button.id:
            case "plan-approve":
                self.busy = True
                self.dismiss(self.plan)
            case "plan-edit":
                self.action_edit()
            case "plan-switch":
                self.action_switch_field()
            case "plan-edit-back":
                self.action_back()
            case "plan-save":
                self.action_save()
            case "plan-later":
                self.action_back()
            case "plan-cancel":
                self._confirm(True)
            case "plan-keep":
                self._confirm(False)
            case "plan-confirm":
                self.busy = True
                self.query_one("#plan-confirm-actions").disabled = True
                self._cancel()

    @work(exit_on_error=False)
    async def _cancel(self) -> None:
        try:
            result = await self.execution.cancel_plan(self.plan.run_id, self.plan.approval_token)
        except ExecutionError as exc:
            self._confirm(False)
            self.error.update(plain(f"{exc} Use Review later to close this plan.", multiline=True))
            self.error.display = True
            self.query_one("#plan-later").focus()
        except Exception as exc:
            self._confirm(False)
            self.error.update(
                f"Unexpected cancellation error ({type(exc).__name__}). Use Review later to close this plan."
            )
            self.error.display = True
            self.query_one("#plan-later").focus()
        else:
            self.dismiss(result)
        finally:
            self.busy = False
            self.query_one("#plan-confirm-actions").disabled = False
