"""Drive the Textual app with a deterministic substitute for local execution."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from textual import events
from textual.pilot import Pilot
from textual.widgets import Button, Input, Static

from oswald.cli.tui.app import OswaldApp
from oswald.cli.tui.clarification import QuestionPanel
from oswald.cli.tui.models import ModelPanel
from oswald.cli.tui.plan import PlanReviewScreen
from oswald.cli.tui.resume import RunPicker
from oswald.cli.tui.review import ReviewScreen
from oswald.core.services.interactive import (
    AgentModelState,
    AgentName,
    AgentTarget,
    Answer,
    AttemptProgress,
    Clarification,
    ConfiguredModel,
    ExecutionError,
    LogEvent,
    ModelConfigView,
    ModelEntryInput,
    Outcome,
    PatchReview,
    PlanReview,
    PlanStep,
    ProgressSink,
    Project,
    ProviderInfo,
    ReviewFile,
    RunState,
    SavedRun,
    Workspace,
)

QUESTIONS = Clarification("internal", ("What should fail?", "How many attempts?"))


class FakeExecution:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.continuations: list[tuple[str, tuple[Answer, ...]]] = []
        self.approvals: list[tuple[str, str]] = []
        self.plan_edits: list[tuple[str, str, str]] = []
        self.plan_cancellations: list[tuple[str, str]] = []
        self.cancel_release = asyncio.Event()
        self.cancel_release.set()
        self.plan_error = ""
        self.started = asyncio.Event()
        self.cancelling = asyncio.Event()
        self.cleaned = asyncio.Event()
        self.release_cleanup = asyncio.Event()
        self.block = False
        self.cancel_outcome: Outcome | None = None
        self.review_calls: list[tuple[str, tuple[bool, ...]]] = []
        self.review_release = asyncio.Event()
        self.review_release.set()
        self.sink: ProgressSink | None = None
        self.run_logs: tuple[LogEvent, ...] = ()
        self.outcome = Outcome("Succeeded", "report.json", "final.patch")
        self.resume_outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
        self.providers_ready = True
        self.has_unsaved_models = False
        self.persisted_count = 0
        self.saved_entry_inputs: list[ModelEntryInput] = []
        self.model_entries: list[ConfiguredModel] = [
            ConfiguredModel(
                id="gemini-flash",
                label="Gemini Flash",
                model="gemini/gemini-2.0-flash",
                provider="gemini",
                base_url=None,
                masked_key="****1234",
                has_key=True,
            )
        ]
        self.agent_assignments: dict[AgentName, tuple[str | None, str]] = {
            "planner": ("gemini-flash", "gemini/gemini-2.0-flash"),
            "coder": ("gemini-flash", "gemini/gemini-2.0-flash"),
            "tester": ("gemini-flash", "gemini/gemini-2.0-flash"),
            "reviewer": ("gemini-flash", "gemini/gemini-2.0-flash"),
        }
        self.saved_runs: tuple[SavedRun, ...] = (
            SavedRun(
                "internal",
                "Fix errors",
                datetime.now(UTC),
                "Awaiting clarification",
                "planner",
                "test-repo",
                True,
            ),
            SavedRun(
                "other",
                "Other project work",
                datetime.now(UTC),
                "Failed",
                "coder",
                "other-repo",
                False,
            ),
        )

    async def workspace(self) -> Workspace:
        return Workspace(
            Project("test-repo", "prototype"),
            (("docs", True), ("docs/é notes.md", False), ("src", True), ("src/main.py", False)),
        )

    async def runs(self) -> tuple[SavedRun, ...]:
        return self.saved_runs

    async def submit(self, request: str, progress: ProgressSink) -> Outcome:
        self.requests.append(request)
        self.sink = progress
        self.started.set()
        for log in self.run_logs:
            progress(log)
        if self.block:
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                self.cancelling.set()
                await self.release_cleanup.wait()
                self.cleaned.set()
                if self.cancel_outcome is not None:
                    return self.cancel_outcome
                raise
        return self.outcome

    async def resume(
        self,
        run_id: str,
        progress: ProgressSink,
        *,
        answers: tuple[Answer, ...] = (),
        approval_token: str | None = None,
    ) -> Outcome:
        if approval_token is not None:
            self.approvals.append((run_id, approval_token))
            if self.plan_error:
                raise ExecutionError(self.plan_error)
            return _review_outcome()
        self.continuations.append((run_id, answers))
        return self.resume_outcome

    async def save_plan(
        self, plan: PlanReview, *, specification: str, fields_json: str
    ) -> PlanReview:
        self.plan_edits.append((plan.approval_token, specification, fields_json))
        if self.plan_error:
            raise ExecutionError(self.plan_error)
        return replace(
            plan,
            approval_token=f"edited:{plan.approval_token}",
            specification=specification,
            fields_json=fields_json,
        )

    async def cancel_plan(self, run_id: str, approval_token: str) -> Outcome:
        self.plan_cancellations.append((run_id, approval_token))
        await self.cancel_release.wait()
        if self.plan_error:
            raise ExecutionError(self.plan_error)
        return Outcome("Cancelled", detail="Cancelled before running the plan.")

    async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
        self.review_calls.append((run_id, decisions))
        await self.review_release.wait()

    def _view(self) -> ModelConfigView:
        return ModelConfigView(
            entries=tuple(self.model_entries),
            providers=(
                ProviderInfo("gemini", ("gemini/",), "GEMINI_API_KEY", True),
                ProviderInfo("openai", ("openai/", "gpt-"), "OPENAI_API_KEY", False),
                ProviderInfo("ollama", ("ollama/",), None, False),
            ),
            agents=tuple(
                AgentModelState(
                    role=role,
                    entry_id=self.agent_assignments[role][0],
                    model=self.agent_assignments[role][1],
                    configured=self.providers_ready,
                )
                for role in ("planner", "coder", "tester", "reviewer")
            ),
            providers_ready=self.providers_ready,
            config_path="~/.config/oswald/models.json",
            has_unsaved_changes=self.has_unsaved_models,
        )

    async def model_state(self) -> ModelConfigView:
        return self._view()

    async def save_model_entry(self, entry: ModelEntryInput) -> ModelConfigView:
        self.saved_entry_inputs.append(entry)
        model = entry.model.strip()
        if not model:
            raise ExecutionError("Model identifier must not be empty.")
        base_url = (entry.base_url or "").strip() or None
        if base_url and not base_url.startswith(("http://", "https://")):
            raise ExecutionError("Provider URL must be a valid http:// or https:// URL.")
        entry_id = entry.id or f"entry-{len(self.model_entries) + 1}"
        existing = next((item for item in self.model_entries if item.id == entry_id), None)
        if entry.api_key is None:
            has_key = existing.has_key if existing else False
            masked = existing.masked_key if existing else ""
        else:
            key = entry.api_key.strip()
            has_key = bool(key)
            masked = f"****{key[-4:]}" if len(key) > 4 else ("****" if key else "")
        updated = ConfiguredModel(
            id=entry_id,
            label=entry.label.strip() or model,
            model=model,
            provider=model.split("/", 1)[0] if "/" in model else "default",
            base_url=base_url,
            masked_key=masked,
            has_key=has_key,
        )
        self.model_entries = [
            updated if item.id == entry_id else item for item in self.model_entries
        ]
        if existing is None:
            self.model_entries.append(updated)
        roles: tuple[AgentName, ...] = (
            ("planner", "coder", "tester", "reviewer")
            if "all" in entry.targets
            else tuple(t for t in entry.targets if t != "all")
        )
        for role in roles:
            self.agent_assignments[role] = (entry_id, model)
        self.has_unsaved_models = True
        self.providers_ready = True
        return self._view()

    async def delete_model_entry(self, entry_id: str) -> ModelConfigView:
        self.model_entries = [item for item in self.model_entries if item.id != entry_id]
        for role, (bound_id, model) in list(self.agent_assignments.items()):
            if bound_id == entry_id:
                self.agent_assignments[role] = (None, model)
        self.has_unsaved_models = True
        return self._view()

    async def select_agent_model(
        self,
        target: AgentTarget,
        *,
        entry_id: str | None = None,
        model: str | None = None,
    ) -> ModelConfigView:
        roles: tuple[AgentName, ...] = (
            ("planner", "coder", "tester", "reviewer") if target == "all" else (target,)
        )
        if entry_id is not None:
            found = next((item for item in self.model_entries if item.id == entry_id), None)
            if found is None:
                raise ExecutionError("Missing entry")
            for role in roles:
                self.agent_assignments[role] = (found.id, found.model)
        elif model is not None:
            for role in roles:
                self.agent_assignments[role] = (None, model.strip())
        self.has_unsaved_models = True
        return self._view()

    async def persist_models(self) -> ModelConfigView:
        self.persisted_count += 1
        self.has_unsaved_models = False
        return self._view()


async def _type_request(app: OswaldApp, pilot: Pilot[None], request: str) -> None:
    app.composer.prompt.load_text(request)
    app.composer.prompt.move_cursor(app.composer.prompt.document.end)
    await pilot.press("enter")
    await pilot.pause()


def _log(app: OswaldApp) -> str:
    return "\n".join(line.text for line in app.log_view.lines)


async def test_submission_tokens_and_graceful_exit() -> None:
    fake = FakeExecution()
    fake.block = True
    app = OswaldApp(fake)
    async with app.run_test(size=(48, 17)) as pilot:
        await _type_request(app, pilot, "Repair retry logic")
        await asyncio.wait_for(fake.started.wait(), 2)
        await pilot.press("enter", "enter")
        assert fake.requests == ["Repair retry logic"]
        assert fake.sink is not None
        fake.sink(AttemptProgress("planner", 1, 0, 0))
        assert "Planner | ↑ 0 | ↓ 0" in str(app.status_line.content)
        fake.sink(AttemptProgress("planner", 1, 12_480, 2146))
        assert "12,480 | ↓ 2,146" in str(app.status_line.content)
        fake.sink(AttemptProgress("coder", 1, None, None))
        assert "Coder | ↑ — | ↓ —" in str(app.status_line.content)
        fake.sink(AttemptProgress("coder", 2, 0, 0))
        assert "Coder | ↑ 0 | ↓ 0" in str(app.status_line.content)
        fake.sink(LogEvent("[bold]unsafe\x1b]52;clipboard\x07"))
        assert "[bold]unsafe" in _log(app)
        assert "\x1b" not in _log(app)
        await pilot.press("ctrl+q")
        await asyncio.wait_for(fake.cancelling.wait(), 2)
        assert "Cancelling" in str(app.status_line.content)
        assert not fake.cleaned.is_set()
        await pilot.press("ctrl+c", "ctrl+q")
        assert not fake.cleaned.is_set()
        fake.release_cleanup.set()
        await asyncio.wait_for(fake.cleaned.wait(), 2)


@pytest.mark.parametrize("outcome", [None, Outcome("Cancelled"), Outcome("Recovery required")])
async def test_ctrl_c_returns_keyboard_to_new_task(outcome: Outcome | None) -> None:
    fake = FakeExecution()
    fake.block = True
    fake.cancel_outcome = outcome
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "First request")
        await pilot.press("ctrl+l", "ctrl+c")
        await asyncio.wait_for(fake.cancelling.wait(), 2)
        await pilot.press("n", "o", "enter")
        assert fake.requests == ["First request"]
        assert app.composer.prompt.disabled

        fake.block = False
        fake.release_cleanup.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not app.composer.prompt.disabled and app.composer.prompt.has_focus
        await pilot.press("n", "e", "w", "enter")
        assert fake.requests == ["First request", "new"]


async def test_composer_suggestions_do_not_submit_and_replace_one_mention() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await pilot.pause()
        composer = app.composer
        composer.prompt.load_text('Check @src/m and @"docs/é no" for gaps')
        composer.prompt.move_cursor(composer.prompt.location_at(len("Check @src/m")))
        await pilot.pause()
        assert composer.suggestions.option_count == 1
        await pilot.press("tab")
        assert composer.prompt.text == 'Check @src/main.py and @"docs/é no" for gaps'
        composer.prompt.move_cursor(
            composer.prompt.location_at(len('Check @src/main.py and @"docs/é no'))
        )
        await pilot.pause()
        await pilot.press("enter")
        assert composer.prompt.text == 'Check @src/main.py and @"docs/é notes.md" for gaps'
        assert fake.requests == []
        composer.prompt.move_cursor(composer.prompt.document.end)
        await pilot.press("enter")
        await pilot.pause()
        assert fake.requests == ['Check @src/main.py and @"docs/é notes.md" for gaps']
        assert "Patch  final.patch" in _log(app)
        assert "Report  report.json" in _log(app)


async def test_prompt_wraps_and_submits_original_pasted_blocks() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test(size=(42, 20)) as pilot:
        prompt = app.composer.prompt
        assert prompt.size.height == 1
        prefix = "Describe the changes to the service in enough detail."
        prompt.load_text(prefix)
        prompt.move_cursor(prompt.document.end)
        await pilot.pause()
        assert prompt.size.height == 2
        assert prompt.max_scroll_x == 0

        prompt.load_text(prefix * 20)
        await pilot.pause()
        assert prompt.size.height == 5
        assert prompt.max_scroll_y > 0
        prompt.load_text(prefix)
        prompt.move_cursor(prompt.document.end)
        await pilot.pause()

        await pilot.press("shift+enter")
        first = "a" * 401 + "\n"
        second = "é" * 401 + "\n"
        marker = f"[pasted text {len(first)} chars]"
        for paste in (first, second):
            app.post_message(events.Paste(paste))
            await pilot.pause()
        assert prompt.text == f"{prefix}\n{marker}{marker}"
        assert prompt.size.height <= 5
        assert app.log_view.size.height > prompt.size.height

        await pilot.press("shift+left", "ctrl+x")
        assert prompt.text == f"{prefix}\n{marker}"
        assert app.clipboard == second
        await pilot.press("ctrl+z", "ctrl+y", "ctrl+z")
        assert prompt.text == f"{prefix}\n{marker}{marker}"
        await pilot.press("enter")
        await pilot.pause()
        assert fake.requests == [f"{prefix}\n{first}{second}"]
        assert prompt.size.height == 1


async def test_answer_wraps_and_restores_compact_paste_when_revisited() -> None:
    fake = FakeExecution()
    fake.outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
    app = OswaldApp(fake)
    async with app.run_test(size=(44, 20)) as pilot:
        await _type_request(app, pilot, "Fix errors")
        answer = app.query_one(QuestionPanel).answer
        assert answer.size.height == 1
        short = "Keep the original error, even when retries are enabled.\n"
        app.post_message(events.Paste(short))
        await pilot.pause()
        assert answer.text == short
        assert answer.size.height >= 2
        assert answer.max_scroll_x == 0
        large = "failure details\r\n" * 20
        app.copy_to_clipboard(large)
        await pilot.press("ctrl+v")
        expected = f"{short}[pasted text {len(large)} chars]"
        assert answer.text == expected
        await pilot.click("#question-next")
        await pilot.click("#question-back")
        assert answer.text == expected
        await pilot.click("#question-next")
        await pilot.click("#question-skip")
        await pilot.pause()
        await pilot.click("#question-next")
        await app.workers.wait_for_complete()
        assert fake.continuations == [
            (
                "internal",
                (
                    Answer(QUESTIONS.questions[0], short + large),
                    Answer(QUESTIONS.questions[1], None),
                ),
            )
        ]


async def test_multiline_input_keeps_cursor_visible_through_overflow_and_resize() -> None:
    app = OswaldApp(FakeExecution())
    async with app.run_test(size=(100, 54)) as pilot:
        prompt = app.composer.prompt
        for letter in "abcdefghijklmnop":
            await pilot.press(letter, "shift+enter")
            assert prompt.scrollable_content_region.contains(*prompt.cursor_screen_offset)
        assert prompt.show_vertical_scrollbar
        assert prompt.scrollable_content_region.height <= 6
        assert not app.log_view.show_vertical_scrollbar

        await pilot.resize_terminal(36, 12)
        assert prompt.scrollable_content_region.contains(*prompt.cursor_screen_offset)
        assert not app.log_view.show_vertical_scrollbar

        for index in range(30):
            app.log_view.append(LogEvent(f"Log line {index}"))
        await pilot.pause()
        assert app.log_view.show_vertical_scrollbar
        log_scrollbar = app.log_view.vertical_scrollbar
        editor_scrollbar = prompt.vertical_scrollbar
        assert log_scrollbar.region.bottom <= prompt.region.y
        assert editor_scrollbar.region.bottom < prompt.region.bottom
        assert app.log_view.styles.scrollbar_color != prompt.styles.scrollbar_color

        prompt.load_text("")
        await pilot.pause()
        assert not prompt.show_vertical_scrollbar
        assert app.log_view.show_vertical_scrollbar
        app.log_view.clear()
        await pilot.pause()
        assert not app.log_view.show_vertical_scrollbar


async def test_slash_picker_keyboard_and_search() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await pilot.press("slash")
        assert app.composer.suggestions.option_count == 6
        await pilot.press("down", "enter")
        assert app.composer.prompt.text == "/help"
        await pilot.press("enter")
        assert "/resume" in _log(app)
        assert fake.requests == []
        await pilot.press("slash", "escape")
        assert not app.composer.suggestions.display
        await _type_request(app, pilot, "/resume")
        assert isinstance(app.screen, RunPicker)
        assert app.screen.options.option_count == 1
        app.screen.query_one(Input).value = "other"
        await pilot.pause()
        assert app.screen.options.option_count == 0
        await pilot.press("tab", "space", "shift+tab", "enter")
        await pilot.pause()
        assert fake.continuations == [("other", ())]
        assert isinstance(app.query_one(QuestionPanel), QuestionPanel)


async def test_questions_review_partial_answers_and_repeated_questions() -> None:
    fake = FakeExecution()
    fake.outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
    next_questions = Clarification("internal", ("Should failures be logged?",))
    fake.resume_outcome = Outcome("Awaiting clarification", clarification=next_questions)
    app = OswaldApp(fake)
    async with app.run_test(size=(54, 20)) as pilot:
        await _type_request(app, pilot, "Fix errors")
        assert "Awaiting clarification" in str(app.status_line.content)
        panel = app.query_one(QuestionPanel)
        assert "Question 1 of 2" in str(panel.heading.content)
        app.query_one(QuestionPanel).answer.load_text("Report failures.\nKeep the original error.")
        await pilot.click("#question-next")
        assert "Question 2 of 2" in str(panel.heading.content)
        await pilot.click("#question-back")
        assert (
            app.query_one(QuestionPanel).answer.text == "Report failures.\nKeep the original error."
        )
        await pilot.click("#question-next")
        await pilot.click("#question-skip")
        assert "Unanswered" in str(panel.query_one("#question-text", Static).content)
        assert not fake.continuations
        await pilot.click("#question-next")
        await pilot.pause()
        assert fake.continuations == [
            (
                "internal",
                (
                    Answer("What should fail?", "Report failures.\nKeep the original error."),
                    Answer("How many attempts?", None),
                ),
            )
        ]
        assert "Question 1 of 1" in str(app.query_one(QuestionPanel).heading.content)


async def test_all_skipped_and_answer_later_reopens_draft() -> None:
    fake = FakeExecution()
    fake.outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await _type_request(app, pilot, "Fix errors")
        await pilot.click("#question-skip")
        await pilot.click("#question-skip")
        await pilot.click("#question-next")
        await pilot.pause()
        assert fake.continuations == []
        assert "Run saved" in _log(app)
        await _type_request(app, pilot, "/resume")
        await pilot.press("enter")
        await pilot.pause()
        app.query_one(QuestionPanel).answer.load_text("Keep for later")
        await pilot.click("#question-later")
        await pilot.pause()
        assert "discarded when you exit" in _log(app)
        await _type_request(app, pilot, "/resume")
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(QuestionPanel).answer.text == "Keep for later"
        assert fake.continuations == [("internal", ()), ("internal", ())]
        await pilot.press("ctrl+q")
        assert "discard draft answers" in str(app.hints.content)


async def test_transcript_keeps_tasks_and_logs_in_submission_order() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    long_line = "A long task line with enough words to wrap in a narrow terminal."
    first = f"First task\n  Keep [markup] literal.\n{long_line}"
    async with app.run_test(size=(48, 18)) as pilot:
        fake.run_logs = (LogEvent("first progress", stage="planner"),)
        await _type_request(app, pilot, first)
        assert app.composer.prompt.text == ""
        await app.workers.wait_for_complete()

        fake.run_logs = (LogEvent("second progress", stage="coder"),)
        fake.outcome = Outcome("Failed", detail="Could not complete the second task.")
        await _type_request(app, pilot, "Second task")
        assert app.composer.prompt.text == ""
        await app.workers.wait_for_complete()

        transcript = _log(app)
        assert fake.requests == [first, "Second task"]
        first_row = next(
            i for i, line in enumerate(app.log_view.lines) if "→ First task" in line.text
        )
        task_line, continuation = app.log_view.lines[first_row : first_row + 2]
        assert (
            continuation.text.index("Keep [markup] literal.")
            == task_line.text.index("First task") + 2
        )
        assert task_line.cell_length == app.log_view.scrollable_content_region.width
        assert all(segment.style and segment.style.bgcolor for segment in task_line)
        assert all(segment.style and segment.style.bgcolor for segment in continuation)
        assert long_line not in transcript
        assert long_line in " ".join(transcript.split())
        assert (
            transcript.index("First task")
            < transcript.index("first progress")
            < transcript.index("Succeeded")
            < transcript.index("→ Second task")
            < transcript.index("second progress")
            < transcript.index("Could not complete the second task.")
        )


async def test_transcript_follows_only_at_bottom_and_keeps_cancelled_tasks() -> None:
    fake = FakeExecution()
    fake.block = True
    fake.release_cleanup.set()
    app = OswaldApp(fake)
    async with app.run_test(size=(56, 20)) as pilot:
        await _type_request(
            app, pilot, "Watch the live transcript.\n" + "Wrap this text after resize. " * 5
        )
        assert fake.sink is not None
        log = app.log_view
        for index in range(60):
            fake.sink(LogEvent(f"message {index:03d}"))
        await pilot.pause()
        assert log.is_vertical_scroll_end

        await pilot.press("ctrl+l", "pageup")
        await pilot.pause()
        assert not log.is_vertical_scroll_end
        before = log.scroll_y
        top_line = log.lines[log.scroll_offset.y].text
        for index in range(5):
            fake.sink(LogEvent(f"while reading {index}"))
        await pilot.pause()
        assert log.scroll_y == before

        first_message_row = next(
            i for i, line in enumerate(log.lines) if line.text == "message 000"
        )
        await pilot.resize_terminal(36, 19)
        await pilot.pause()
        assert log.lines[first_message_row].text != "message 000"
        assert log.lines[log.scroll_offset.y].text == top_line
        assert not log.is_vertical_scroll_end
        await pilot.press("pagedown", "pagedown")
        await pilot.pause()
        assert log.is_vertical_scroll_end

        await pilot.press("down")  # Scrolling down at the bottom keeps following enabled.
        for index in range(501):
            fake.sink(LogEvent(f"new {index:03d}"))
        await pilot.pause()
        assert log.is_vertical_scroll_end
        assert "message 000" in _log(app)
        await pilot.resize_terminal(56, 20)
        assert log.is_vertical_scroll_end

        log.post_message(events.MouseScrollUp(log, 1, 1, 0, 0, 0, False, False, False))
        await pilot.pause()
        assert not log.is_vertical_scroll_end
        before = log.scroll_y
        await pilot.press("ctrl+c")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert log.scroll_y == before
        assert app.composer.prompt.has_focus
        assert "→ Watch the live transcript." in _log(app)
        assert _log(app).endswith("Cancelled")


def _review_outcome() -> Outcome:
    files = tuple(
        ReviewFile(
            f"{name}.py",
            f"{name}.py",
            "Modified",
            f"@@ -1,+1 @@\n-old {name}\n+[bold]new {name}\x1b\n"
            + (" context\n" * 3000 + "+last line\n" if name == "d" else ""),
        )
        for name in "abcd"
    )
    return Outcome(
        "Succeeded", "run.json", "final.patch", review=PatchReview("run", "/repo", files)
    )


async def test_patch_review_keyboard_revisits_decisions_and_survives_reopening() -> None:
    fake = FakeExecution()
    fake.outcome = _review_outcome()
    app = OswaldApp(fake)
    async with app.run_test(size=(48, 17)) as pilot:
        await _type_request(app, pilot, "Generate changes")
        assert isinstance(app.screen, ReviewScreen)
        screen = app.screen
        assert screen.apply_button.disabled
        assert "4 Pending" in str(screen.counts.content)

        await pilot.press("end", "r")
        await pilot.pause()
        assert "d.py" in str(screen.title_line.content)
        assert screen.diff.text.endswith("+last line\n")
        assert "[bold]new d" in screen.diff.text
        assert "\x1b" not in screen.diff.text
        await pilot.press("ctrl+l", "pagedown")
        assert screen.diff.has_focus
        assert screen.diff.scroll_y > 0
        await pilot.press("ctrl+h", "up")
        assert screen.files.has_focus
        assert "c.py" in str(screen.title_line.content)
        await pilot.press("ctrl+l", "backspace", "down")
        assert screen.files.has_focus
        assert "d.py" in str(screen.title_line.content)
        await pilot.press("home", "a", "down", "r", "down")
        assert "c.py" in str(screen.title_line.content)
        assert "1 Accepted · 2 Rejected · 1 Pending" in str(screen.counts.content)
        assert screen.apply_button.disabled
        assert not fake.review_calls

        await pilot.press("escape")
        await pilot.click(".patch-action")
        await pilot.pause()
        assert isinstance(app.screen, ReviewScreen)
        screen = app.screen
        assert "c.py" in str(screen.title_line.content)
        assert "1 Accepted · 2 Rejected · 1 Pending" in str(screen.counts.content)
        await pilot.press("a", "home", "u")
        assert screen.apply_button.disabled
        await pilot.press("a")
        assert not screen.apply_button.disabled
        assert str(screen.apply_button.label) == "Apply accepted (2)"
        assert not fake.review_calls

        fake.review_release.clear()
        await pilot.click("#review-apply")
        assert screen.apply_button.disabled
        await pilot.press("escape", "ctrl+q", "ctrl+c")
        await pilot.click("#review-apply")
        assert app.screen is screen
        assert fake.review_calls == [("run", (True, False, True, False))]
        fake.review_release.set()
        await pilot.pause()
        assert "Applied changes · 2 accepted · 2 rejected" in " ".join(_log(app).split())
        await pilot.click(".patch-action")
        assert len(fake.review_calls) == 1
        assert not isinstance(app.screen, ReviewScreen)


async def test_patch_review_can_finish_with_every_file_rejected() -> None:
    fake = FakeExecution()
    fake.outcome = _review_outcome()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await _type_request(app, pilot, "Generate changes")
        await pilot.press("r", "down", "r", "down", "r", "down", "r")
        assert isinstance(app.screen, ReviewScreen)
        assert str(app.screen.apply_button.label) == "Finish review"
        await pilot.click("#review-apply")
        assert fake.review_calls == [("run", (False,) * 4)]
        assert not isinstance(app.screen, ReviewScreen)
        assert "Review complete · 0 accepted · 4 rejected" in _log(app)


@pytest.mark.parametrize("state", ["Succeeded", "Failed"])
async def test_patch_review_action_requires_a_reviewable_success(state: RunState) -> None:
    fake = FakeExecution()
    review = _review_outcome().review if state == "Failed" else None
    fake.outcome = Outcome(state, "run.json", "final.patch", review=review)
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await _type_request(app, pilot, "Generate changes")
        assert not app.query(".patch-action")
        assert "Patch  final.patch" in _log(app)


def _saved_plan() -> PlanReview:
    return PlanReview(
        "internal",
        "2:" + "a" * 64,
        "/out/spec.json",
        "/repo",
        "b" * 40,
        "Add a health check [bold]",
        (PlanStep(1, "check", "Check existing routes", None, "Use the test fixture"),),
        ("src/" + "very-long-file-name-" * 7 + ".py",),
        ("python · testing-package",),
        ("Returns OK",),
        "# Spec\n" + ("Long line " + "abcd" * 24 + "\n") * 35 + "END OF SPEC\x1b",
    )


@pytest.mark.parametrize("size", [(60, 20), (80, 24)])
async def test_review_plan_keyboard_defer_reopen_and_approve(size: tuple[int, int]) -> None:
    fake = FakeExecution()
    plan = _saved_plan()
    fake.outcome = fake.resume_outcome = Outcome("Awaiting plan approval", plan=plan)
    fake.saved_runs = (
        SavedRun(
            plan.run_id,
            "Health check",
            datetime.now(UTC),
            "Awaiting plan approval",
            "planner",
            "test-repo",
            True,
        ),
    )
    app = OswaldApp(fake)
    async with app.run_test(size=size) as pilot:
        await _type_request(app, pilot, "Add check")
        assert isinstance(app.screen, PlanReviewScreen)
        screen = app.screen
        assert screen.body.has_focus
        content = str(screen.query_one("#plan-document", Static).content)
        assert "[bold]" in content and "Read-only check" in content and "END OF SPEC�" in content
        for button in screen.query("#plan-actions Button"):
            assert button.region.width > 0 and button.region.right <= size[0]
        await pilot.press("enter", "end")
        assert not fake.approvals
        assert screen.body.scroll_target_y > 0
        await pilot.press("home")
        assert screen.body.scroll_target_y == 0
        await pilot.press("escape")
        assert app.composer.prompt.has_focus
        assert "/resume" in _log(app)
        await _type_request(app, pilot, "/resume")
        assert isinstance(app.screen, RunPicker)
        await pilot.press("enter")
        assert isinstance(app.screen, PlanReviewScreen)
        await pilot.press("tab")
        assert app.screen.query_one("#plan-approve", Button).has_focus
        await pilot.press("enter")
        assert fake.approvals == [(plan.run_id, plan.approval_token)]
        assert isinstance(app.screen, ReviewScreen)


async def test_plan_cancellation_requires_confirmation_and_stays_open_on_failure() -> None:
    fake = FakeExecution()
    plan = _saved_plan()
    fake.outcome = Outcome("Awaiting plan approval", plan=plan)
    fake.plan_error = "Task is busy. Reopen it with /resume."
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "Add check")
        assert isinstance(app.screen, PlanReviewScreen)
        screen = app.screen
        await pilot.click("#plan-cancel")
        assert screen.query_one("#plan-keep", Button).has_focus
        await pilot.press("enter")
        assert not fake.plan_cancellations
        await pilot.click("#plan-cancel")
        await pilot.click("#plan-confirm")
        await pilot.pause(0.25)
        await app.workers.wait_for_complete()
        assert "Task is busy" in str(screen.error.content)
        assert screen.error.display and app.screen is screen

        fake.plan_error = ""
        fake.cancel_release.clear()
        await pilot.click("#plan-cancel")
        await pilot.click("#plan-confirm")
        assert screen.busy
        await pilot.press("enter", "escape")
        assert len(fake.plan_cancellations) == 2
        fake.cancel_release.set()
        await pilot.pause()
        assert app.composer.prompt.has_focus
        assert "Cancelled" in _log(app)
        assert not fake.approvals
        fake.outcome = Outcome("Succeeded")
        await pilot.press("n", "e", "w", "enter")
        assert fake.requests == ["Add check", "new"]


async def test_clarification_opens_plan_review_and_stale_approval_is_actionable() -> None:
    fake = FakeExecution()
    plan = _saved_plan()
    fake.outcome = Outcome(
        "Awaiting clarification", clarification=Clarification(plan.run_id, ("Which route?",))
    )
    fake.resume_outcome = Outcome("Awaiting plan approval", plan=plan)
    fake.plan_error = "The saved plan changed. Reopen it with /resume."
    app = OswaldApp(fake)
    async with app.run_test(size=(80, 24)) as pilot:
        await _type_request(app, pilot, "Add check")
        assert app.query_one(QuestionPanel)
        await pilot.press("a")
        await pilot.click("#question-next")
        await pilot.click("#question-next")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert isinstance(app.screen, PlanReviewScreen)
        await pilot.pause()
        assert await pilot.click("#plan-approve")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "The saved plan changed" in _log(app) and "/resume" in _log(app)
        assert app.composer.prompt.has_focus


async def test_plan_edit_keyboard_saves_and_approves_new_version() -> None:
    fake = FakeExecution()
    plan = _saved_plan()
    fake.outcome = Outcome("Awaiting plan approval", plan=plan)
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "Add check")
        assert isinstance(app.screen, PlanReviewScreen)
        screen = app.screen
        await pilot.press("e")
        assert screen.specification.has_focus
        screen.specification.load_text("Revised specification")
        await pilot.press("ctrl+e")
        assert screen.fields.has_focus
        screen.fields.load_text('{"target_files": ["health.py"]}')
        fake.plan_error = "Update the task target to match the file list"
        await pilot.press("ctrl+s")
        assert screen.fields.has_focus and screen.error.display
        assert not fake.approvals
        fake.plan_error = ""
        await pilot.press("ctrl+s")
        assert screen.body.has_focus
        assert "Revised specification" in str(screen.document.content)
        assert fake.plan_edits[-1] == (
            plan.approval_token,
            "Revised specification",
            '{"target_files": ["health.py"]}',
        )
        await pilot.press("tab", "right")
        assert screen.query_one("#plan-later", Button).has_focus
        await pilot.press("left", "enter")
        assert fake.approvals == [(plan.run_id, f"edited:{plan.approval_token}")]


async def test_discarding_plan_edits_requires_confirmation() -> None:
    fake = FakeExecution()
    plan = _saved_plan()
    fake.outcome = Outcome("Awaiting plan approval", plan=plan)
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "Add check")
        assert isinstance(app.screen, PlanReviewScreen)
        screen = app.screen
        await pilot.press("e")
        screen.specification.load_text("Unsaved")
        await pilot.press("escape")
        assert screen.editing and "discards" in str(screen.hint.content)
        await pilot.press("escape")
        assert screen.body.has_focus and not fake.plan_edits
        assert "Unsaved" not in str(screen.document.content)


async def test_review_unexpected_error_recovers_and_allows_dismiss() -> None:
    class FailingReviewExecution(FakeExecution):
        async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
            raise RuntimeError("disk offline")

    fake = FailingReviewExecution()
    fake.outcome = _review_outcome()
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "Fix bug")
        assert isinstance(app.screen, ReviewScreen)
        await pilot.press("shift+a")
        await pilot.click("#review-apply")
        await pilot.pause()
        assert isinstance(app.screen, ReviewScreen)
        assert not app.screen.busy
        assert "RuntimeError" in str(app.screen.error.content)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ReviewScreen)


async def test_review_hunk_navigation_and_bulk_decisions() -> None:
    fake = FakeExecution()
    multi_hunk = ReviewFile(
        "app.py",
        "app.py",
        "Modified",
        "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-old\n+new\n@@ -10,2 +10,2 @@\n-x\n+y\n",
    )
    second = ReviewFile("other.py", "other.py", "Modified", "@@ -1 +1 @@\n-a\n+b\n")
    fake.outcome = Outcome(
        "Succeeded",
        "run.json",
        "final.patch",
        review=PatchReview("run", "/repo", (multi_hunk, second)),
    )
    app = OswaldApp(fake)
    async with app.run_test(size=(70, 20)) as pilot:
        await _type_request(app, pilot, "Check diff")
        assert isinstance(app.screen, ReviewScreen)
        screen = app.screen
        await pilot.pause()
        header_spans = screen.diff.get_line(0).spans
        assert any(span.style == "bold" for span in header_spans)

        await pilot.press("n")
        assert screen.diff.cursor_location[0] == 2
        await pilot.press("n")
        assert screen.diff.cursor_location[0] == 5
        await pilot.press("p")
        assert screen.diff.cursor_location[0] == 2

        await pilot.press("r")
        assert screen.session.decisions == [False, None]
        await pilot.press("shift+a")
        assert screen.session.decisions == [False, True]


async def test_plan_actions_fit_narrow_terminal_and_unexpected_errors_surface() -> None:
    class FailingPlanExecution(FakeExecution):
        async def save_plan(
            self, plan: PlanReview, *, specification: str, fields_json: str
        ) -> PlanReview:
            raise OSError("read-only")

        async def cancel_plan(self, run_id: str, approval_token: str) -> Outcome:
            raise OSError("read-only")

    fake = FailingPlanExecution()
    fake.outcome = Outcome("Awaiting plan approval", plan=_saved_plan())
    app = OswaldApp(fake)
    async with app.run_test(size=(48, 17)) as pilot:
        await _type_request(app, pilot, "Add check")
        assert isinstance(app.screen, PlanReviewScreen)
        screen = app.screen
        actions = screen.query_one("#plan-actions")
        for button in actions.query(Button):
            assert button.region.right <= actions.region.right

        await pilot.press("e")
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert not screen.busy and screen.error.display
        assert "OSError" in str(screen.error.content)
        await pilot.press("escape")
        await pilot.click("#plan-cancel")
        await pilot.click("#plan-confirm")
        await pilot.pause()
        assert not screen.busy and screen.error.display
        assert "OSError" in str(screen.error.content)


async def test_empty_clarification_questions_and_shortcuts() -> None:
    fake = FakeExecution()
    fake.outcome = Outcome("Awaiting clarification", clarification=Clarification("r1", ()))
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "Empty questions")
        panel = app.query_one(QuestionPanel)
        assert "No questions" in str(panel.question.content)
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query(QuestionPanel)

    fake.outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "With draft")
        await pilot.press("a", "ctrl+q")
        assert app._confirm_discard
        await pilot.press("escape")
        await pilot.pause()
        assert not app._confirm_discard
        await _type_request(app, pilot, "/resume")
        await pilot.pause()
        assert isinstance(app.screen, RunPicker)
        await pilot.press("ctrl+q")
        assert app.is_running and app._confirm_discard


async def test_clear_command_and_run_picker_empty_hints() -> None:
    fake = FakeExecution()
    fake.saved_runs = ()
    app = OswaldApp(fake)
    async with app.run_test(size=(60, 20)) as pilot:
        await _type_request(app, pilot, "  /he")
        assert "/help" in app.composer.prompt.text
        await pilot.press("enter")
        await pilot.pause()
        assert "Enter submits a task." in _log(app)

        await _type_request(app, pilot, "/clear")
        assert _log(app) == ""

        await _type_request(app, pilot, "/resume")
        await pilot.pause()
        assert isinstance(app.screen, RunPicker)
        assert "No saved runs found" in str(app.screen.detail.content)


async def test_missing_provider_blocks_submit_and_preserves_draft() -> None:
    fake = FakeExecution()
    fake.providers_ready = False
    fake.model_entries = []
    fake.agent_assignments = {
        "planner": (None, ""),
        "coder": (None, ""),
        "tester": (None, ""),
        "reviewer": (None, ""),
    }
    app = OswaldApp(fake)
    async with app.run_test(size=(70, 20)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "no model !" in str(app.status_line.content)
        await _type_request(app, pilot, "Implement feature X")
        assert fake.requests == []
        assert app.composer.prompt.text == "Implement feature X"
        assert "No LLM provider is set" in _log(app)


async def test_model_panel_bottom_popup_multiple_keys_urls_and_per_agent_routing() -> None:
    fake = FakeExecution()
    fake.model_entries = []
    fake.agent_assignments = {
        "planner": (None, ""),
        "coder": (None, ""),
        "tester": (None, ""),
        "reviewer": (None, ""),
    }
    fake.providers_ready = False
    app = OswaldApp(fake)
    async with app.run_test(size=(72, 24)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        app.composer.prompt.load_text("Draft task in progress")
        await pilot.press("ctrl+m")
        await pilot.pause()

        panel = app.query_one(ModelPanel)
        assert not app.composer.display
        assert app.log_view.display
        # Empty state shows no placeholder provider rows
        assert panel.empty_label.display
        assert not panel.options.display

        # Switch target with keyboard (1..5 / left / right) and press 'a' to add
        await pilot.press("right", "right")
        assert panel.target == "coder"
        await pilot.press("a")
        await pilot.pause()
        assert panel.key_input.password is True

        panel.model_input.value = "openai/gpt-4o"
        panel.label_input.value = "Work OpenAI"
        panel.key_input.value = "sk-secret-openai-9999"
        panel.url_input.value = "https://proxy.example.com/v1"
        await pilot.click("#entry-save")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert not panel.empty_label.display
        assert panel.options.display
        assert panel.options.option_count == 1
        assert fake.agent_assignments["coder"] == ("entry-1", "openai/gpt-4o")
        assert "sk-secret-openai-9999" not in _log(app)
        rendered = str(panel.options.get_option_at_index(0).prompt)
        assert "****9999" in rendered
        assert "\ufffd" not in rendered

        # Validation rejects invalid URL without closing form
        await pilot.press("5", "a")
        await pilot.pause()
        assert panel.target == "reviewer"
        panel.model_input.value = "ollama/qwen3.5:9b"
        panel.url_input.value = "ftp://bad-url"
        await pilot.click("#entry-save")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert panel.form_container.display
        assert "http://" in str(panel.feedback.content)

        # Fix URL, save local model via Enter on last input
        panel.url_input.value = "http://localhost:11434/v1"
        panel.url_input.focus()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert fake.agent_assignments["reviewer"] == ("entry-2", "ollama/qwen3.5:9b")
        assert panel.options.option_count == 2

        # Assign highlighted entry to Planner using keyboard (2, enter)
        await pilot.press("2", "down", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert fake.agent_assignments["planner"] == ("entry-2", "ollama/qwen3.5:9b")
        assert fake.persisted_count == 0

        # Exiting /model automatically persists unsaved changes and preserves draft
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert fake.persisted_count == 1
        assert not app.query(ModelPanel)
        assert app.composer.display
        assert app.composer.prompt.text == "Draft task in progress"
        assert "2 models" in str(app.status_line.content)
        assert "sk-secret-openai-9999" not in str(app.status_line.content)


async def test_slash_model_and_api_commands_and_narrow_layout() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test(size=(48, 17)) as pilot:
        await app.workers.wait_for_complete()
        await _type_request(app, pilot, "/api")
        panel = app.query_one(ModelPanel)
        assert panel.form_container.display
        await pilot.press("escape")
        await pilot.pause()
        assert panel.browse_box.display
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not app.query(ModelPanel)

        await _type_request(app, pilot, "/model")
        panel = app.query_one(ModelPanel)
        assert panel.browse_box.display
        actions = panel.query_one("#model-actions")
        for button in actions.query(Button):
            assert button.region.right <= actions.region.right

        # Edit existing entry via 'e', then delete via 'd'
        await pilot.press("e")
        await pilot.pause()
        assert panel.form_container.display
        panel.label_input.value = "Updated Gemini"
        await pilot.click("#entry-save")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Updated Gemini" in str(panel.options.get_option_at_index(0).prompt)

        await pilot.press("d")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert panel.empty_label.display
        await pilot.click("#model-done")
        await pilot.pause()
        assert not app.query(ModelPanel)
        assert fake.persisted_count == 1

        # Focusing Done and pressing Enter also closes immediately
        await _type_request(app, pilot, "/model")
        app.query_one(ModelPanel).done_btn.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert not app.query(ModelPanel)


async def test_welcome_completion_and_log_focus_follow_the_draft() -> None:
    app = OswaldApp(FakeExecution())
    async with app.run_test(size=(86, 23)) as pilot:
        await app.workers.wait_for_complete()
        assert app.welcome.display
        assert "test-repo" in str(app.heading.content)
        assert "prototype" in str(app.heading.content)
        await pilot.press("slash")
        assert not app.welcome.display
        assert "Tab Select" in str(app.hints.content)
        await pilot.press("escape", "backspace")
        assert app.welcome.display
        await _type_request(app, pilot, "/help")
        assert not app.welcome.display
        await pilot.press("ctrl+l")
        assert app.log_view.has_focus
        assert "End Latest" in str(app.hints.content)
        await pilot.press("ctrl+l")
        assert app.composer.prompt.has_focus
        await _type_request(app, pilot, "/clear")
        assert app.welcome.display
        await pilot.resize_terminal(36, 12)
        await pilot.pause()
        assert not app.welcome.display
        assert app.hints.region.height == 1


async def test_narrow_run_prioritizes_progress_over_long_workspace_names() -> None:
    fake = FakeExecution()
    fake.block = True
    fake.release_cleanup.set()
    app = OswaldApp(fake)
    async with app.run_test(size=(90, 24)) as pilot:
        await _type_request(app, pilot, "Fix timeouts")
        assert fake.sink is not None
        fake.sink(Project("project" * 12, "branch" * 20))
        fake.sink(AttemptProgress("coder", 2, 12480, 2146))
        fake.sink(LogEvent("first line\nsecond line", stage="coder"))
        await pilot.resize_terminal(42, 13)
        await pilot.pause()
        assert app.heading.region.height == 1
        assert app.log_view.region.height == 10
        assert "first line\nsecond line" in _log(app)
        assert "Coder | ↑ 12,480 | ↓ 2,146" in app.status_line.render_line(0).text
        assert "Exit" in app.hints.render_line(0).text
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.composer.prompt.has_focus


@pytest.mark.parametrize("size", [(36, 12), (42, 13), (80, 24)])
async def test_model_controls_fit_and_hints_track_editing(size: tuple[int, int]) -> None:
    app = OswaldApp(FakeExecution())
    async with app.run_test(size=size) as pilot:
        await pilot.press("ctrl+m")
        panel = app.query_one(ModelPanel)
        for button in panel.agent_buttons.values():
            assert button.region.right <= size[0]
        await pilot.press("a")
        assert "Tab Next" in str(app.hints.content)
        assert panel.entry_save_btn.region.bottom <= app.hints.region.y
        await pilot.press("escape")
        assert "Agent" in str(app.hints.content)
        await pilot.press("escape")
        assert app.composer.prompt.has_focus


async def test_command_enter_in_same_terminal_burst_uses_latest_text() -> None:
    app = OswaldApp(FakeExecution())
    async with app.run_test() as pilot:
        await pilot.press("slash")
        for char in "help":
            app.post_message(events.Key(char, char))
        app.post_message(events.Key("enter", "\r"))
        await pilot.pause()
        assert "Enter submits a task." in _log(app)
        assert app.composer.prompt.text == ""
