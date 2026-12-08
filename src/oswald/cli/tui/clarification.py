"""In-session question navigation and explicit review of free-text answers."""

from dataclasses import dataclass, field
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Grid, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Label, Static

from oswald.cli.tui.display import plain
from oswald.cli.tui.editor import EditorDraft, WrappedEditor
from oswald.core.services.interactive import Answer, Clarification


@dataclass(slots=True)
class Draft:
    clarification: Clarification
    answers: dict[int, EditorDraft] = field(default_factory=dict)


class QuestionPanel(Vertical):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "later", show=False),
        Binding("ctrl+enter", "advance", show=False, priority=True),
    ]

    class Later(Message):
        pass

    class Submitted(Message):
        def __init__(self, run_id: str, answers: tuple[Answer, ...]) -> None:
            super().__init__()
            self.run_id = run_id
            self.answers = answers

    def __init__(self, draft: Draft) -> None:
        super().__init__(id="questions")
        self.draft = draft
        self.index = 0
        self.review = False
        self.heading = Label(id="question-heading", markup=False)
        self.question = Static(id="question-text", markup=False)
        self.answer = WrappedEditor(id="answer", placeholder="Type your answer")
        self.back = Button("Back", id="question-back")
        self.next = Button("Next", id="question-next")
        self.skip = Button("Skip", id="question-skip")
        self.later = Button("Answer later", id="question-later")
        for button in (self.back, self.next, self.skip, self.later):
            button.active_effect_duration = 0

    def compose(self) -> ComposeResult:
        yield self.heading
        with VerticalScroll(id="question-scroll"):
            yield self.question
        yield self.answer
        with Grid(id="question-actions"):
            yield self.back
            yield self.next
            yield self.skip
            yield self.later

    def on_mount(self) -> None:
        self._show_question()

    def save_draft(self) -> None:
        if not self.review:
            answer = self.answer.snapshot()
            if answer.text.strip():
                self.draft.answers[self.index] = answer
            else:
                self.draft.answers.pop(self.index, None)

    def _show_question(self) -> None:
        questions = self.draft.clarification.questions
        if not questions:
            self.review = True
            self.heading.update("Clarification required")
            self.question.update("No questions to answer.")
            self.answer.display = False
            self.skip.display = False
            self.back.disabled = True
            self.next.label = "Keep stopped"
            self.next.focus()
            return
        self.review = False
        self.heading.update(
            f"Clarification required · Question {self.index + 1} of {len(questions)}"
        )
        self.question.update(plain(questions[self.index], multiline=True))
        self.answer.restore(self.draft.answers.get(self.index, EditorDraft()))
        self.answer.display = True
        self.skip.display = True
        self.next.label = "Review answers" if self.index == len(questions) - 1 else "Next"
        self.back.disabled = self.index == 0
        self.query_one(VerticalScroll).scroll_home(animate=False)
        self.answer.focus()

    def _answers(self) -> tuple[Answer, ...]:
        return tuple(
            Answer(question, answer.text if (answer := self.draft.answers.get(index)) else None)
            for index, question in enumerate(self.draft.clarification.questions)
        )

    def _show_review(self) -> None:
        self.review = True
        self.heading.update("Review answers")
        summary = Text()
        for index, answer in enumerate(self._answers(), start=1):
            summary.append(f"{index}. {plain(answer.question, multiline=True)}\n", style="bold")
            summary.append(plain(answer.text, multiline=True) if answer.text else "Unanswered")
            summary.append("\n\n")
        self.question.update(summary)
        self.answer.display = False
        self.skip.display = False
        self.back.disabled = False
        self.next.label = "Submit answers" if self.draft.answers else "Keep stopped"
        self.next.focus()
        self.query_one(VerticalScroll).scroll_home(animate=False)

    def action_later(self) -> None:
        self.later.press()

    def action_advance(self) -> None:
        self.next.press()

    @on(Button.Pressed)
    def _navigate(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button is self.later:
            self.save_draft()
            self.post_message(self.Later())
        elif event.button is self.back:
            if not self.review:
                self.save_draft()
                self.index -= 1
            self._show_question()
        elif self.review:
            answers = self._answers()
            if any(answer.text for answer in answers):
                self.post_message(self.Submitted(self.draft.clarification.run_id, answers))
            else:
                self.post_message(self.Later())
        else:
            self.save_draft()
            if event.button is self.skip:
                self.draft.answers.pop(self.index, None)
            if self.index == len(self.draft.clarification.questions) - 1:
                self._show_review()
            else:
                self.index += 1
                self._show_question()
