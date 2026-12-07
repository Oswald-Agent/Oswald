"""Drive the Textual app with a deterministic substitute for local execution."""

import asyncio
from datetime import UTC, datetime

import pytest
from textual.pilot import Pilot
from textual.widgets import Input, Static, TextArea

from oswald.cli.tui.app import OswaldApp
from oswald.cli.tui.clarification import QuestionPanel
from oswald.cli.tui.resume import RunPicker
from oswald.cli.tui.review import ReviewScreen
from oswald.core.services.interactive import (
    Answer,
    AttemptProgress,
    Clarification,
    LogEvent,
    Outcome,
    PatchReview,
    ProgressSink,
    Project,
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
        self.started = asyncio.Event()
        self.cancelling = asyncio.Event()
        self.cleaned = asyncio.Event()
        self.release_cleanup = asyncio.Event()
        self.block = False
        self.review_calls: list[tuple[str, tuple[bool, ...]]] = []
        self.review_release = asyncio.Event()
        self.review_release.set()
        self.sink: ProgressSink | None = None
        self.outcome = Outcome("Succeeded", "report.json", "final.patch")
        self.resume_outcome = Outcome("Awaiting clarification", clarification=QUESTIONS)
        self.saved_runs = (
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
        if self.block:
            try:
                await asyncio.Future[None]()
            finally:
                self.cancelling.set()
                await self.release_cleanup.wait()
                self.cleaned.set()
        return self.outcome

    async def resume(
        self, run_id: str, progress: ProgressSink, *, answers: tuple[Answer, ...] = ()
    ) -> Outcome:
        self.continuations.append((run_id, answers))
        return self.resume_outcome

    async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
        self.review_calls.append((run_id, decisions))
        await self.review_release.wait()


async def _type_request(app: OswaldApp, pilot: Pilot[None], request: str) -> None:
    app.composer.prompt.value = request
    app.composer.prompt.cursor_position = len(request)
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


async def test_composer_suggestions_do_not_submit_and_replace_one_mention() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await pilot.pause()
        composer = app.composer
        composer.prompt.value = 'Check @src/m and @"docs/é no" for gaps'
        composer.prompt.cursor_position = len("Check @src/m")
        await pilot.pause()
        assert composer.suggestions.option_count == 1
        await pilot.press("tab")
        assert composer.prompt.value == 'Check @src/main.py and @"docs/é no" for gaps'
        composer.prompt.cursor_position = len('Check @src/main.py and @"docs/é no')
        await pilot.pause()
        await pilot.press("enter")
        assert composer.prompt.value == 'Check @src/main.py and @"docs/é notes.md" for gaps'
        assert fake.requests == []
        composer.prompt.cursor_position = len(composer.prompt.value)
        await pilot.press("enter")
        await pilot.pause()
        assert fake.requests == ['Check @src/main.py and @"docs/é notes.md" for gaps']
        assert "Patch  final.patch" in _log(app)
        assert "Report  report.json" in _log(app)


async def test_slash_picker_keyboard_and_search() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await pilot.press("slash")
        assert app.composer.suggestions.option_count == 3
        await pilot.press("down", "enter")
        assert app.composer.prompt.value == "/help"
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
        app.query_one(TextArea).load_text("Report failures.\nKeep the original error.")
        await pilot.click("#question-next")
        assert "Question 2 of 2" in str(panel.heading.content)
        await pilot.click("#question-back")
        assert app.query_one(TextArea).text == "Report failures.\nKeep the original error."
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
        app.query_one(TextArea).load_text("Keep for later")
        await pilot.click("#question-later")
        await pilot.pause()
        assert "discarded when you exit" in _log(app)
        await _type_request(app, pilot, "/resume")
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(TextArea).text == "Keep for later"
        assert fake.continuations == [("internal", ()), ("internal", ())]
        await pilot.press("ctrl+q")
        assert "discard draft answers" in str(app.hints.content)


async def test_log_retention_and_reading_history() -> None:
    fake = FakeExecution()
    app = OswaldApp(fake)
    async with app.run_test(size=(45, 15)) as pilot:
        for index in range(60):
            app.log_view.append(LogEvent(f"message {index:03d}"))
        await pilot.pause()
        assert app.log_view.is_vertical_scroll_end
        await pilot.press("ctrl+l", "pageup")
        await pilot.pause()
        assert not app.log_view.is_vertical_scroll_end
        before = app.log_view.scroll_y
        app.log_view.append(LogEvent("still reading"))
        await pilot.pause()
        assert app.log_view.scroll_y == before
        for index in range(501):
            app.log_view.append(LogEvent(f"new {index:03d}"))
        assert len(app.log_view.lines) == 500
        assert "message 000" not in _log(app)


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
        await pilot.press("shift+tab", "enter")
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
        await pilot.press("enter", "pagedown")
        assert screen.diff.scroll_y > 0
        await pilot.press("shift+tab", "home", "a", "down", "r", "down")
        assert "c.py" in str(screen.title_line.content)
        assert "1 Accepted · 2 Rejected · 1 Pending" in str(screen.counts.content)
        assert screen.apply_button.disabled
        assert not fake.review_calls

        await pilot.press("escape")
        await pilot.click(".patch-action")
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
        assert "Applied unstaged changes · 2 accepted · 2 rejected" in " ".join(_log(app).split())
        await pilot.click(".patch-action")
        assert len(fake.review_calls) == 1
        assert not isinstance(app.screen, ReviewScreen)


async def test_patch_review_can_finish_with_every_file_rejected() -> None:
    fake = FakeExecution()
    fake.outcome = _review_outcome()
    app = OswaldApp(fake)
    async with app.run_test() as pilot:
        await _type_request(app, pilot, "Generate changes")
        await pilot.click(".patch-action")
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
