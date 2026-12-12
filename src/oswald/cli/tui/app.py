"""Textual composition and interactive execution lifecycle."""

import asyncio
from collections.abc import Coroutine
from typing import Any, ClassVar

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Label

from oswald.cli.tui.clarification import Draft, QuestionPanel
from oswald.cli.tui.composer import COMMANDS, Composer
from oswald.cli.tui.display import ExecutionLog, plain, status
from oswald.cli.tui.models import ModelPanel
from oswald.cli.tui.plan import PlanDecision, PlanReviewScreen
from oswald.cli.tui.resume import RunPicker
from oswald.cli.tui.review import ReviewScreen, ReviewSession
from oswald.core.services.interactive import (
    AttemptProgress,
    ExecutionError,
    InteractiveExecution,
    LogEvent,
    LogLevel,
    ModelConfigView,
    Outcome,
    PlanReview,
    Project,
)

_HELP = (
    "Enter submits a task. Shift+Enter adds a line.",
    "Use /model or Ctrl+M to configure models, API keys, provider URLs, and per-agent routing.",
    "In suggestions, ↑/↓ navigate, Tab or Enter selects, and Esc dismisses.",
    "Tab moves between controls. Focus the log to scroll with Page Up and Page Down.",
    "Ctrl+C cancels a run. Ctrl+Q exits after cleanup. Ctrl+L focuses the log.",
    "Clarification answers support multiple lines. Tab moves to Next, Back, Skip and Answer later.",
    "Review and approve the saved plan before execution. Use /resume to reopen a deferred plan.",
)


class OswaldApp(App[None]):
    ENABLE_COMMAND_PALETTE = False
    CSS_PATH = "oswald.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "cancel_run", show=False, priority=True),
        Binding("ctrl+l", "focus_log", show=False, priority=True),
        Binding("ctrl+m", "open_models", show=False, priority=True),
    ]

    def __init__(self, execution: InteractiveExecution) -> None:
        super().__init__()
        self.register_theme(
            Theme(
                name="oswald",
                primary="#638bec",
                accent="#77e3d4",
                background="#10141d",
                surface="#151b26",
                panel="#222c3e",
                foreground="#f2f5ff",
                warning="#ffce80",
                error="#ff9299",
            )
        )
        self.theme = "oswald"
        self.heading = Label(id="heading")
        self.welcome = Label(id="welcome")
        self.execution = execution
        self.composer = Composer()
        self.log_view = ExecutionLog()
        self.status_line = Label(id="status")
        self.hints = Label(id="hints", markup=False)
        self.project = Project("Project", "—")
        self.state = "Idle"
        self.attempt: AttemptProgress | None = None
        self._execution_task: asyncio.Task[Outcome] | None = None
        self._exit_when_done = False
        self._confirm_discard = False
        self._drafts: dict[str, Draft] = {}
        self._panel: QuestionPanel | None = None
        self._model_panel: ModelPanel | None = None
        self._model_view: ModelConfigView | None = None
        self._reviews: dict[str, tuple[ReviewSession, Button]] = {}
        self._review_actions = VerticalScroll(id="review-results", can_focus=False)
        self._review_actions.display = False

    def compose(self) -> ComposeResult:
        yield self.heading
        yield self.welcome
        yield self.log_view
        yield self._review_actions
        with Vertical(id="input-area"):
            yield self.composer
        yield self.hints
        yield self.status_line

    def on_mount(self) -> None:
        self.watch(self.log_view, "empty", self._refresh_workspace)
        self.watch(self.log_view, "has_focus", self._refresh_hints)
        self.watch(self.composer, "suggesting", self._refresh_hints)
        self.watch(self.composer, "drafting", self._refresh_workspace)
        self._refresh_status()
        self.composer.prompt.focus()
        self._load_workspace()
        self._load_model_state()

    @work(group="models", exclusive=True, exit_on_error=False)
    async def _load_model_state(self) -> None:
        try:
            view = await self.execution.model_state()
        except ExecutionError as exc:
            self.log_view.append(LogEvent(str(exc), "warning"))
            return
        self._model_view = view
        if view.warning:
            self.log_view.append(LogEvent(view.warning, "warning"))
        self._refresh_status()

    @work(group="workspace", exclusive=True, exit_on_error=False)
    async def _load_workspace(self) -> None:
        try:
            workspace = await self.execution.workspace()
        except ExecutionError as exc:
            self.log_view.append(LogEvent(str(exc), "warning"))
            return
        if self.project.name == "Project":
            self.project = workspace.project
            self._refresh_status()
        if self.composer.paths != workspace.paths:
            self.composer.paths = workspace.paths
            self.composer.refresh_suggestions()

    @on(Composer.PathSearchStarted)
    def _refresh_folder_paths(self) -> None:
        if self.project.reference == "Folder" and self._execution_task is None:
            self._load_workspace()

    def _model_label(self) -> str:
        view = self._model_view
        if view is None or not view.agents:
            return ""
        configured_models = {agent.model for agent in view.agents if agent.model}
        if not configured_models:
            return "no model !"
        base = (
            next(iter(configured_models))
            if len(configured_models) == 1
            else f"{len(configured_models)} models"
        )
        return base if view.providers_ready else f"{base} !"

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 56, "narrow")
        self.set_class(event.size.height < 18, "short")
        self.call_after_refresh(self._refresh_status)

    def _refresh_workspace(self) -> None:
        heading = Text("◆ Oswald", style="bold #77e3d4")
        heading.append("  /  " + plain(self.project.name), style="bold #f2f5ff")
        heading.append("  ·  " + plain(self.project.reference), style="#c3ceec")
        self.heading.update(heading)
        self.welcome.display = (
            self.log_view.empty
            and self.size.height >= 18
            and self.size.width >= 36
            and not self._model_panel
            and not self._panel
            and not self.composer.drafting
            and not self._reviews
            and not self._execution_task
        )
        if self.welcome.display:
            ready = self._model_view is None or self._model_view.providers_ready
            intro = Text(
                "What should we work on?" if ready else "Set up a model to start", style="bold"
            )
            intro.append("\n\n/model   ", style="bold #77e3d4")
            intro.append("Models and API keys")
            intro.append("\n/resume  ", style="bold #77e3d4")
            intro.append("Continue a saved run")
            intro.append("\n/help    ", style="bold #77e3d4")
            intro.append("Commands and shortcuts")
            self.welcome.update(intro)

    def _refresh_status(self) -> None:
        self._refresh_workspace()
        model = "" if self.size.width < 56 and self.attempt else self._model_label()
        self.status_line.update(status(self.state, self.attempt, model_label=model))
        self._review_actions.disabled = (
            self._execution_task is not None
            or self._panel is not None
            or self._model_panel is not None
        )
        self._refresh_hints()

    def _refresh_hints(self) -> None:
        narrow = self.size.width < 56
        if self._confirm_discard:
            hint = (
                "^Q again to discard draft answers"
                if narrow
                else "Ctrl+Q again to discard draft answers and exit"
            )
        elif self.log_view.has_focus:
            hint = "PgUp/PgDn · End Latest"
            hint += " · ^C Stop" if self._execution_task else " · ^L Back"
        elif self._execution_task is not None:
            hint = (
                "^C Cancel · ^L Log · ^Q Exit"
                if narrow
                else "Ctrl+C Cancel · Ctrl+L Log · Ctrl+Q Cancel and exit"
            )
        elif self._model_panel is not None:
            if self._model_panel.form_container.display:
                hint = "Tab Next · Esc Back"
            elif self.size.width < 74:
                hint = "←→ Agent · A Add · E Edit · Esc"
            else:
                hint = "↑↓ Model · ←→ Agent · Enter Assign · A Add · E Edit · D Del · Esc Done"
        elif self._panel is not None:
            hint = "Tab Move · ^L Log · ^Q Exit"
        elif self.composer.suggesting:
            hint = "↑↓ Move · Tab Select · Esc Close"
        elif narrow:
            hint = "Enter Send · / Menu · @ Path · ^Q"
        elif self.size.width < 82:
            hint = "Enter Send · @ Paths · / Menu · ^M Models · ^L Log"
        else:
            hint = "Enter Send · Shift+Enter New line · @ Paths · / Menu · Ctrl+L Log · Ctrl+Q Exit"
        self.hints.update(hint)

    def _progress(self, event: Project | AttemptProgress | LogEvent) -> None:
        if isinstance(event, LogEvent):
            self.log_view.append(event)
        elif isinstance(event, Project):
            self.project = event
            self._refresh_status()
        else:
            self.attempt = event
            if self.state != "Cancelling":
                self.state = event.stage.title()
            self._refresh_status()

    @on(Composer.Submitted)
    async def _submit(self, event: Composer.Submitted) -> None:
        if (
            self._execution_task is not None
            or self._panel is not None
            or self._model_panel is not None
        ):
            return
        if event.request != "/exit":
            self._confirm_discard = False
        if not event.is_command:
            view = self._model_view
            if view is not None and not view.providers_ready:
                missing = [agent for agent in view.agents if not agent.configured]
                if len(missing) == len(view.agents):
                    message = "No LLM provider is set. Use /model (or Ctrl+M) to configure models and API keys."
                else:
                    details = ", ".join(
                        f"{agent.role} ({agent.model or 'unset'})" for agent in missing
                    )
                    message = (
                        f"No LLM provider is set for {details}. "
                        "Use /model (or Ctrl+M) to configure."
                    )
                self.log_view.append(LogEvent(message, "warning"))
                return
            self.composer.prompt.load_text("")
            self.log_view.append_task(event.request)
            self._start(self.execution.submit(event.request, self._progress))
            return

        self.composer.prompt.load_text("")
        if event.request == "/exit":
            await self.action_quit()
        elif event.request == "/clear":
            self.log_view.clear()
        elif event.request == "/model":
            await self._open_model_panel(start_in_form=False)
        elif event.request == "/api":
            await self._open_model_panel(start_in_form=True)
        elif event.request == "/resume":
            self._open_picker()
        elif event.request == "/help":
            for command, description in COMMANDS.items():
                self.log_view.append(LogEvent(f"{command}  {description}"))
            for line in _HELP:
                self.log_view.append(LogEvent(line))
        else:
            self.log_view.append(
                LogEvent("Unknown command. Use /help for available commands.", "warning")
            )

    async def _open_model_panel(self, *, start_in_form: bool = False) -> None:
        if (
            self._execution_task is not None
            or self._panel is not None
            or self._model_panel is not None
        ):
            return
        try:
            view = await self.execution.model_state()
        except ExecutionError as exc:
            self.log_view.append(LogEvent(str(exc), "error"))
            return
        self._model_view = view
        self._model_panel = ModelPanel(self.execution, view, start_in_form=start_in_form)
        self.composer.display = False
        await self.query_one("#input-area", Vertical).mount(self._model_panel)
        self._refresh_status()

    @on(ModelPanel.ModeChanged)
    def _model_mode_changed(self) -> None:
        self._refresh_hints()

    @on(ModelPanel.Closed)
    async def _close_model_panel(self, event: ModelPanel.Closed) -> None:
        self._model_view = event.view
        if self._model_panel is not None:
            panel, self._model_panel = self._model_panel, None
            await panel.remove()
        self.composer.display = True
        self.composer.prompt.focus()
        self._refresh_status()
        if event.view.has_unsaved_changes:
            try:
                self._model_view = await self.execution.persist_models()
            except ExecutionError as exc:
                self.log_view.append(LogEvent(str(exc), "warning"))
            else:
                self._refresh_status()

    @work(exclusive=True, exit_on_error=False)
    async def _open_picker(self) -> None:
        try:
            runs = await self.execution.runs()
        except ExecutionError as exc:
            self.log_view.append(LogEvent(str(exc), "error"))
            return
        if self._execution_task is None:
            self.push_screen(RunPicker(runs), self._resume)

    def _resume(self, run_id: str | None) -> None:
        if run_id is not None and self._execution_task is None:
            self._start(self.execution.resume(run_id, self._progress))

    def _start(
        self,
        operation: Coroutine[Any, Any, Outcome],
        *,
        submitted_run_id: str | None = None,
        approving_plan: bool = False,
    ) -> None:
        self.state, self.attempt = "Starting", None
        self.composer.display = False
        self.composer.prompt.disabled = True
        self.composer.suggestions.display = False
        self._execution_task = asyncio.create_task(operation)
        self._refresh_status()
        self.run_worker(
            self._finish(self._execution_task, submitted_run_id, approving_plan),
            exit_on_error=False,
        )

    async def _finish(
        self, task: asyncio.Task[Outcome], submitted_run_id: str | None, approving_plan: bool
    ) -> None:
        restore_composer = False
        try:
            outcome = await task
        except asyncio.CancelledError:
            restore_composer = True
            self.state = "Cancelled"
            self.log_view.append(LogEvent("Cancelled"))
        except ExecutionError as exc:
            restore_composer = approving_plan or self.state == "Cancelling"
            self.state = "Failed"
            self.log_view.append(LogEvent(str(exc), "error"))
        except Exception as exc:
            restore_composer = self.state == "Cancelling"
            self.state = "Failed"
            self.log_view.append(
                LogEvent(f"Unexpected execution error ({type(exc).__name__}).", "error")
            )
        else:
            restore_composer = self.state == "Cancelling" or outcome.state == "Cancelled"
            if submitted_run_id is not None:
                self._drafts.pop(submitted_run_id, None)
            await self._show_outcome(outcome)
        finally:
            self._execution_task = None
            self.composer.display = self._panel is None
            self.composer.prompt.disabled = False
            if self._exit_when_done:
                self.exit()
            elif (
                self._panel is None
                and self._model_panel is None
                and not isinstance(self.screen, (ReviewScreen, PlanReviewScreen))
                and (restore_composer or not self.log_view.has_focus)
            ):
                self.composer.prompt.focus()
            self._refresh_status()

    async def _show_outcome(self, outcome: Outcome) -> None:
        self.state = outcome.state
        level: LogLevel = "error" if outcome.state in {"Failed", "Recovery required"} else "info"
        self.log_view.append(LogEvent(outcome.state, level))
        if outcome.detail:
            self.log_view.append(LogEvent(outcome.detail, level))
        if outcome.patch:
            self.log_view.append(LogEvent(f"Patch  {outcome.patch}"))
        if outcome.report:
            self.log_view.append(LogEvent(f"Report  {outcome.report}"))
        if outcome.review_error:
            self.log_view.append(
                LogEvent(f"Patch review unavailable: {outcome.review_error}", "warning")
            )
        if outcome.plan and not self._exit_when_done:
            self.log_view.append(LogEvent(f"Plan  {outcome.plan.path}"))
            self._open_plan(outcome.plan)
        review = outcome.review
        if outcome.state == "Succeeded" and review and not self._exit_when_done:
            if review.run_id not in self._reviews:
                path_text = Text(f"Patch  {plain(outcome.patch)}\nReport  {plain(outcome.report)}")
                paths = Label(path_text, classes="review-paths")
                paths.tooltip = path_text
                action = Button("Review patch", name=review.run_id, classes="patch-action")
                self._reviews[review.run_id] = ReviewSession(review), action
                self._review_actions.display = True
                await self._review_actions.mount(Horizontal(action, paths, classes="review-result"))
                self._review_actions.scroll_end(animate=False)
            self._open_review(review.run_id)
        if outcome.clarification and not self._exit_when_done:
            clarification = outcome.clarification
            draft = self._drafts.get(clarification.run_id)
            if draft is None or draft.clarification != clarification:
                draft = Draft(clarification)
                self._drafts[clarification.run_id] = draft
            self._panel = QuestionPanel(draft)
            self.composer.display = False
            await self.query_one("#input-area", Vertical).mount(self._panel)

    def _open_plan(self, plan: PlanReview) -> None:
        async def decided(result: PlanDecision) -> None:
            if isinstance(result, PlanReview):
                self._start(
                    self.execution.resume(
                        result.run_id,
                        self._progress,
                        approval_token=result.approval_token,
                    ),
                    approving_plan=True,
                )
                return
            if result is None:
                self.log_view.append(LogEvent("Plan saved. Reopen it with /resume."))
            else:
                await self._show_outcome(result)
            self.composer.prompt.focus()
            self._refresh_status()

        self.push_screen(PlanReviewScreen(plan, self.execution), decided)

    @on(Button.Pressed, ".patch-action")
    def _review_patch(self, event: Button.Pressed) -> None:
        run_id = event.button.name
        if (
            run_id is not None
            and run_id in self._reviews
            and self._execution_task is None
            and self._panel is None
            and self._model_panel is None
        ):
            self._open_review(run_id)

    def _open_review(self, run_id: str) -> None:
        if isinstance(self.screen, ReviewScreen):
            return
        session, action = self._reviews[run_id]

        def reviewed(result: tuple[int, int] | None) -> None:
            if result is None:
                return
            accepted, rejected = result
            del self._reviews[run_id]
            action.disabled = True
            action.label = "Review complete"
            message = (
                f"Applied changes · {accepted} accepted · {rejected} rejected."
                if accepted
                else f"Review complete · 0 accepted · {rejected} rejected."
            )
            self.log_view.append(LogEvent(message))
            self.composer.prompt.focus()
            self._refresh_status()

        self.push_screen(ReviewScreen(session, self.execution), reviewed)

    async def _close_questions(self) -> None:
        if self._panel is not None:
            panel, self._panel = self._panel, None
            await panel.remove()
        self.composer.display = True
        self.composer.prompt.focus()

    @on(QuestionPanel.Later)
    async def _answer_later(self) -> None:
        if self._panel is None:
            return
        has_draft = bool(self._panel.draft.answers)
        self._confirm_discard = False
        await self._close_questions()
        message = "Run saved. Reopen it with /resume."
        if has_draft:
            message += " Draft answers stay in this session and are discarded when you exit."
        self.log_view.append(LogEvent(message))
        self._refresh_status()

    @on(QuestionPanel.Submitted)
    async def _answer(self, event: QuestionPanel.Submitted) -> None:
        if self._panel is None or self._execution_task is not None:
            return
        await self._close_questions()
        self._start(
            self.execution.resume(event.run_id, self._progress, answers=event.answers),
            submitted_run_id=event.run_id,
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "cancel_run":
            return self._execution_task is not None
        if action == "open_models":
            return (
                self._execution_task is None
                and self._panel is None
                and self._model_panel is None
                and not isinstance(self.screen, (RunPicker, PlanReviewScreen, ReviewScreen))
            )
        if action == "focus_log" and isinstance(self.screen, (ReviewScreen, PlanReviewScreen)):
            return False
        return super().check_action(action, parameters)

    async def action_open_models(self) -> None:
        await self._open_model_panel(start_in_form=False)

    def action_focus_log(self) -> None:
        if isinstance(self.screen, RunPicker):
            return
        if self.log_view.has_focus and self._execution_task is None:
            if self._model_panel or self._panel:
                self.screen.focus_next()
            else:
                self.composer.prompt.focus()
        else:
            self.log_view.focus()

    def action_cancel_run(self) -> None:
        if (
            self._execution_task is not None
            and not self._execution_task.done()
            and self.state != "Cancelling"
        ):
            self.state = "Cancelling"
            self._refresh_status()
            self._execution_task.cancel()

    async def action_quit(self) -> None:
        if isinstance(self.screen, (ReviewScreen, PlanReviewScreen)) and self.screen.busy:
            return
        if self._panel is not None:
            self._panel.save_draft()
        if not self._confirm_discard and any(draft.answers for draft in self._drafts.values()):
            self._confirm_discard = True
            self._refresh_status()
            if isinstance(self.screen, (RunPicker, PlanReviewScreen, ReviewScreen)):
                self.notify(
                    "Press Ctrl+Q again to discard draft answers and exit.",
                    severity="warning",
                )
            return
        if self._execution_task is None:
            self.exit()
        else:
            self._exit_when_done = True
            self.action_cancel_run()
