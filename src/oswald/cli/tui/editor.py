"""Wrapped task and answer input with compact previews of large pastes."""

from dataclasses import dataclass
from typing import cast

from textual import events, on
from textual.geometry import Size
from textual.widgets import TextArea
from textual.widgets.text_area import Document, Edit, EditResult, Location


@dataclass(frozen=True, slots=True)
class _Paste:
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class EditorDraft:
    preview: str = ""
    pastes: tuple[_Paste, ...] = ()

    @property
    def text(self) -> str:
        start = len(self.preview) - len(self.preview.lstrip())
        return self.text_range(start, len(self.preview.rstrip()))

    def text_range(self, start: int, end: int) -> str:
        if start >= end:
            return ""
        parts: list[str] = []
        for paste in self.pastes:
            if paste.end <= start:
                continue
            if paste.start >= end:
                break
            parts.extend((self.preview[start : paste.start], paste.text))
            start = paste.end
        parts.append(self.preview[start:end])
        return "".join(parts)


@dataclass
class _PasteEdit(Edit):
    start: int
    end: int
    pastes_before: tuple[_Paste, ...]
    pasted_text: str | None

    def do(self, text_area: TextArea, record_selection: bool = True) -> EditResult:
        editor = cast("WrappedEditor", text_area)
        result = super().do(text_area, record_selection)
        new_end = editor.document_index(result.end_location)
        shift = new_end - self.end
        pastes = [paste for paste in self.pastes_before if paste.end <= self.start]
        if self.pasted_text is not None:
            pastes.append(_Paste(self.start, new_end, self.pasted_text))
        pastes.extend(
            _Paste(paste.start + shift, paste.end + shift, paste.text)
            for paste in self.pastes_before
            if paste.start >= self.end
        )
        editor._pastes = tuple(pastes)
        return result

    def undo(self, text_area: TextArea) -> EditResult:
        result = super().undo(text_area)
        cast("WrappedEditor", text_area)._pastes = self.pastes_before
        return result


class WrappedEditor(TextArea):
    def __init__(self, *, id: str, placeholder: str) -> None:
        super().__init__(id=id, placeholder=placeholder)
        self._pastes: tuple[_Paste, ...] = ()

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return min(6, super().get_content_height(container, viewport, width))

    @on(TextArea.Changed)
    @on(events.Resize)
    def _keep_cursor_in_view(self, event: TextArea.Changed | events.Resize) -> None:
        if self.has_focus:
            if isinstance(event, events.Resize):
                self.scroll_cursor_visible(animate=False)
            # The editor moves the cursor before the new scroll range is available.
            self.call_after_refresh(self.scroll_cursor_visible)

    def document_index(self, location: Location) -> int:
        document = cast(Document, self.document)
        return document.get_index_from_location(min(location, document.end))

    def location_at(self, index: int) -> Location:
        return cast(Document, self.document).get_location_from_index(index)

    def snapshot(self) -> EditorDraft:
        return EditorDraft(self.text, self._pastes)

    def restore(self, draft: EditorDraft) -> None:
        self.load_text(draft.preview)
        self._pastes = draft.pastes

    def load_text(self, text: str) -> None:
        self._pastes = ()
        super().load_text(text)

    @property
    def selected_text(self) -> str:
        start, end = sorted(self.selection)
        return self.snapshot().text_range(self.document_index(start), self.document_index(end))

    def action_cut(self) -> None:
        if not self._pastes:
            super().action_cut()
        elif not self.read_only:
            start, end = sorted(self.selection)
            if start == end:
                row, _ = start
                start, end = (row, 0), (row + 1, 0)
            text = self.snapshot().text_range(self.document_index(start), self.document_index(end))
            self.delete(start, end, maintain_selection_offset=False)
            self.app.copy_to_clipboard(text)

    def edit(self, edit: Edit) -> EditResult:
        if not self._pastes:
            return super().edit(edit)
        return self._edit_with_pastes(edit)

    def _edit_with_pastes(self, edit: Edit, pasted_text: str | None = None) -> EditResult:
        start = self.document_index(edit.top)
        end = self.document_index(edit.bottom)
        for paste in self._pastes:
            if paste.start < end and start < paste.end:
                # Keep a preview intact when typing inside it and remove it as a unit.
                start = paste.end if start == end else min(start, paste.start)
                end = max(end, paste.end)
        return super().edit(
            _PasteEdit(
                edit.text,
                self.location_at(start),
                self.location_at(end),
                edit.maintain_selection_offset,
                start,
                end,
                self._pastes,
                pasted_text,
            )
        )

    def _paste(self, text: str) -> None:
        if self.read_only or self.disabled or not text:
            return
        if len(text) <= 400 and len(text.splitlines()) <= 5:
            self.replace(text, *self.selection, maintain_selection_offset=False)
        else:
            marker = f"[pasted text {len(text)} chars]"
            self._edit_with_pastes(Edit(marker, *self.selection, False), text)

    async def _on_paste(self, event: events.Paste) -> None:
        event.stop()
        event.prevent_default()
        self._paste(event.text)

    def action_paste(self) -> None:
        self._paste(self.app.clipboard)
