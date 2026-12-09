"""Review and fix a dataset: the rows, their likely problems, and a form to fix each.

Meant for the people who know the subject, not machine learning: every problem is
explained in plain words, fixes are a click, and the original file is never changed.
Saving makes a new file (with a record of what changed) that training then uses.
"""

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.datasets.editing import DatasetEditor, Issue, Row
from tunehive.core.text import normalize_text
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, FlowLayout, InfoCard, label

PREVIEW_CHARS = 140
FILTERS = ("all", "problems", "needs_fix", "reviewed", "changed", "added", "deleted")


class DataEditorPage(QWidget):
    back_requested = Signal()
    save_requested = Signal(object)
    """The target ``Path`` for the fixed dataset."""
    feedback_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.editor: DatasetEditor | None = None
        self.issues: dict[int, list[Issue]] = {}
        self.visible_ids: list[int] = []
        self.current: int | None = None
        self.dirty = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(self.tr("Review and fix the dataset"), "PageTitle"))
        self.subtitle = label("", "PageSubtitle", word_wrap=True)
        titles.addWidget(self.subtitle)
        header.addLayout(titles, 1)
        self.back = QPushButton(self.tr("Back"))
        self.save = QPushButton(self.tr("Save as a new file…"))
        self.save.setObjectName("Primary")
        header.addWidget(self.back, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.save, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.rows_card = InfoCard(self.tr("Rows"))
        self.problems_card = InfoCard(self.tr("Possible problems"))
        self.changes_card = InfoCard(self.tr("Your changes"))
        for card in (self.rows_card, self.problems_card, self.changes_card):
            card.detail.setWordWrap(True)
            cards.addWidget(card)
        layout.addLayout(cards)

        tools = QHBoxLayout()
        self.filter = QComboBox()
        names = {
            "all": self.tr("All rows"),
            "problems": self.tr("Possible problems"),
            "needs_fix": self.tr("Marked to fix"),
            "reviewed": self.tr("Reviewed"),
            "changed": self.tr("Changed"),
            "added": self.tr("Added"),
            "deleted": self.tr("Deleted"),
        }
        for key in FILTERS:
            self.filter.addItem(names[key], key)
        self.search = QLineEdit()
        self.search.setPlaceholderText(self.tr("Search the questions and answers"))
        self.remove_duplicates = QPushButton(self.tr("Remove repeated questions"))
        self.remove_empty = QPushButton(self.tr("Remove empty rows"))
        self.add_row = QPushButton(self.tr("Add a row"))
        self.from_feedback = QPushButton(self.tr("Add answers rated 👎 in Chat"))
        tools.addWidget(self.filter)
        tools.addWidget(self.search, 1)
        layout.addLayout(tools)
        # The actions get their own row, which wraps: side by side with the search they
        # made every page of the window (and so the window) at least ~1400 wide.
        actions = FlowLayout()
        for button in (self.remove_duplicates, self.remove_empty, self.add_row, self.from_feedback):
            actions.addWidget(button)
        layout.addLayout(actions)

        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        layout.addWidget(self.status)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [self.tr("#"), self.tr("Notes"), self.tr("Question"), self.tr("Answer")]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header_view.setStretchLastSection(True)
        self.table.setColumnWidth(0, 48)
        self.table.setColumnWidth(1, 170)
        self.table.setColumnWidth(2, 240)
        splitter.addWidget(self.table)

        self.form = Card()
        self.form_title = label("", "CardTitle")
        self.form.body.addWidget(self.form_title)
        self.hint = label("", "Secondary", word_wrap=True)
        self.form.body.addWidget(self.hint)
        self.fields_holder = QWidget()
        self.fields = QVBoxLayout(self.fields_holder)
        self.fields.setContentsMargins(0, 0, 0, 0)
        self.fields.setSpacing(6)
        # A long conversation, or a short window (display scaling), scrolls the fields
        # instead of squeezing them under their labels.
        fields_scroll = QScrollArea()
        fields_scroll.setWidgetResizable(True)
        fields_scroll.setFrameShape(QFrame.Shape.NoFrame)
        fields_scroll.setWidget(self.fields_holder)
        fields_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.form.body.addWidget(fields_scroll, 1)
        flags = QHBoxLayout()
        self.reviewed = QCheckBox(self.tr("Reviewed"))
        self.needs_fix = QCheckBox(self.tr("Needs a fix"))
        flags.addWidget(self.reviewed)
        flags.addWidget(self.needs_fix)
        flags.addStretch(1)
        self.form.body.addLayout(flags)
        buttons = QHBoxLayout()
        self.delete = QPushButton(self.tr("Delete row"))
        self.delete.setObjectName("Danger")
        self.restore = QPushButton(self.tr("Restore row"))
        self.apply = QPushButton(self.tr("Apply"))
        self.apply.setObjectName("Primary")
        buttons.addWidget(self.delete)
        buttons.addWidget(self.restore)
        buttons.addStretch(1)
        buttons.addWidget(self.apply)
        self.form.body.addLayout(buttons)
        splitter.addWidget(self.form)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)
        self.editors: list[tuple[str, QPlainTextEdit]] = []

        self.back.clicked.connect(self.back_requested)
        self.save.clicked.connect(self._ask_target)
        self.filter.currentIndexChanged.connect(self.refresh_table)
        self.search.textChanged.connect(self.refresh_table)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.apply.clicked.connect(self._apply)
        self.delete.clicked.connect(self._delete)
        self.restore.clicked.connect(self._restore)
        self.reviewed.toggled.connect(lambda on: self._label("reviewed", on))
        self.needs_fix.toggled.connect(lambda on: self._label("needs_fix", on))
        self.remove_duplicates.clicked.connect(self._remove_duplicates)
        self.remove_empty.clicked.connect(self._remove_empty)
        self.add_row.clicked.connect(self._add_row)
        self.from_feedback.clicked.connect(self.feedback_requested)

    # --- data -----------------------------------------------------------------------------

    def set_editor(self, editor: DatasetEditor, feedback_available: bool) -> None:
        self.editor = editor
        self.dirty = False
        self.current = None
        self.from_feedback.setVisible(feedback_available)
        self.subtitle.setText(
            self.tr(
                "%1 · Fix answers, remove rows that would teach the wrong thing, and save the "
                "result as a new file. The original file is never changed."
            ).replace("%1", editor.path.name)
        )
        self.show_status("", error=False)
        self.filter.setCurrentIndex(1 if editor.issues() else 0)
        self.refresh_table()

    def changed(self) -> None:
        """The editor's rows changed: recount problems and redraw."""
        self.dirty = True
        self.refresh_table()

    def show_status(self, message: str, error: bool) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def refresh_table(self) -> None:
        editor = self.editor
        if editor is None:
            return
        self.issues = editor.issues()
        summary = editor.summary()
        self.rows_card.set(text.integer(summary["rows"]))
        self.problems_card.set(
            text.integer(len(self.issues)), self._problem_breakdown() if self.issues else ""
        )
        self.changes_card.set(
            text.integer(summary["changed"] + summary["added"] + summary["removed"]),
            self.tr("%1 changed, %2 added, %3 removed")
            .replace("%1", text.integer(summary["changed"]))
            .replace("%2", text.integer(summary["added"]))
            .replace("%3", text.integer(summary["removed"])),
        )
        wanted = str(self.filter.currentData())
        query = normalize_text(self.search.text())
        rows = [r for r in editor.rows if self._matches(r, wanted, query)]
        self.visible_ids = [r.row_id for r in rows]
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            number = QTableWidgetItem(str(row.row_id + 1) if row.origin == "file" else "+")
            question = QTableWidgetItem(_preview(editor.question(row)))
            answer = QTableWidgetItem(_preview(editor.answer(row)))
            notes = QTableWidgetItem(self._notes(row))
            notes.setForeground(QColor(COLORS["warning"]))
            for column, item in enumerate((number, notes, question, answer)):
                if row.deleted:
                    item.setForeground(Qt.GlobalColor.gray)
                self.table.setItem(index, column, item)
        self.table.blockSignals(False)
        if rows:
            # Select explicitly and show that row: selecting the same table row again
            # emits no signal, so the form could otherwise keep showing a hidden row.
            index = self.visible_ids.index(self.current) if self.current in self.visible_ids else 0
            self.current = self.visible_ids[index]
            self.table.blockSignals(True)
            self.table.selectRow(index)
            self.table.blockSignals(False)
            self._show_form(editor.get(self.current))
        else:
            self.current = None
            self._show_form(None)

    # --- the form -------------------------------------------------------------------------

    def _on_select(self) -> None:
        selected = self.table.selectionModel().selectedRows()
        if not selected or self.editor is None:
            return
        self.current = self.visible_ids[selected[0].row()]
        self._show_form(self.editor.get(self.current))

    def _show_form(self, row: Row | None) -> None:
        while self.fields.count():
            item = self.fields.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self.editors = []
        enabled = row is not None
        for widget in (self.apply, self.delete, self.restore, self.reviewed, self.needs_fix):
            widget.setEnabled(enabled)
        if row is None or self.editor is None:
            self.form_title.setText(self.tr("No row selected"))
            self.hint.setText("")
            return
        title = (
            self.tr("Row %1").replace("%1", str(row.row_id + 1))
            if row.origin == "file"
            else self.tr("New row")
        )
        self.form_title.setText(title)
        hints = [self._issue_text(i) for i in self.issues.get(row.row_id, [])]
        if row.note:
            hints.insert(0, row.note)
        self.hint.setText("\n".join(hints))
        self.hint.setStyleSheet(f"color: {COLORS['warning']};" if hints else "")
        if self.editor.format == "instruction":
            for key, caption in (
                ("instruction", self.tr("Question or instruction")),
                ("input", self.tr("Context (optional)")),
                ("output", self.tr("Answer the assistant should give")),
            ):
                self._add_field(key, caption, str(row.data.get(key, "")))
        else:
            roles = {
                "system": self.tr("Instructions for the assistant"),
                "user": self.tr("User"),
                "assistant": self.tr("Assistant"),
            }
            for index, message in enumerate(row.data.get("messages", [])):
                self._add_field(
                    str(index), roles.get(message["role"], message["role"]), message["content"]
                )
        self.delete.setVisible(not row.deleted)
        self.restore.setVisible(row.deleted)
        for box, name in ((self.reviewed, "reviewed"), (self.needs_fix, "needs_fix")):
            box.blockSignals(True)
            box.setChecked(name in row.labels)
            box.blockSignals(False)

    def _add_field(self, key: str, caption: str, value: str) -> None:
        self.fields.addWidget(label(caption, "CardLabel"))
        edit = QPlainTextEdit(value)
        edit.setTabChangesFocus(True)
        edit.setMinimumHeight(72)
        self.fields.addWidget(edit, 1)
        self.editors.append((key, edit))

    def _apply(self) -> None:
        editor, row_id = self.editor, self.current
        if editor is None or row_id is None:
            return
        row = editor.get(row_id)
        values = {key: edit.toPlainText().strip() for key, edit in self.editors}
        data: dict[str, Any]
        if editor.format == "instruction":
            data = values
        else:
            messages = row.data.get("messages", [])
            data = {
                "messages": [
                    {"role": m["role"], "content": values.get(str(i), m["content"])}
                    for i, m in enumerate(messages)
                ]
            }
        editor.update(row_id, data)
        if "needs_fix" in row.labels:
            editor.set_label(row_id, "needs_fix", False)
        self.show_status(self.tr("Row updated."), error=False)
        self.changed()

    def _delete(self) -> None:
        if self.editor is not None and self.current is not None:
            self.editor.delete(self.current)
            self.changed()

    def _restore(self) -> None:
        if self.editor is not None and self.current is not None:
            self.editor.restore(self.current)
            self.changed()

    def _label(self, name: str, on: bool) -> None:
        if self.editor is not None and self.current is not None:
            self.editor.set_label(self.current, name, on)  # type: ignore[arg-type]
            self.changed()

    def _remove_duplicates(self) -> None:
        if self.editor is None:
            return
        removed = self.editor.remove_duplicates()
        self.show_status(
            self.tr("%1 repeated questions removed; the first of each was kept.").replace(
                "%1", text.integer(removed)
            ),
            error=False,
        )
        self.changed()

    def _remove_empty(self) -> None:
        if self.editor is None:
            return
        removed = self.editor.remove_empty()
        self.show_status(
            self.tr("%1 rows with an empty question or answer removed.").replace(
                "%1", text.integer(removed)
            ),
            error=False,
        )
        self.changed()

    def _add_row(self) -> None:
        if self.editor is None:
            return
        row = self.editor.add()
        self.current = row.row_id
        self.filter.setCurrentIndex(0)
        self.search.clear()
        self.changed()

    def add_feedback_rows(self, rows: list[tuple[str, str, str]]) -> int:
        """(question, answer, note) rows rated 👎 in Chat; skips questions already there."""
        editor = self.editor
        if editor is None:
            return 0
        present = {normalize_text(editor.question(r)) for r in editor.live_rows()}
        added = 0
        for question, answer, note in rows:
            if normalize_text(question) in present:
                continue
            editor.add_question(question, answer, note)
            present.add(normalize_text(question))
            added += 1
        if added:
            self.filter.setCurrentIndex(FILTERS.index("needs_fix"))
        self.changed()
        return added

    def _ask_target(self) -> None:
        if self.editor is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Save the fixed dataset"),
            str(self.editor.suggested_target()),
            self.tr("JSON Lines (*.jsonl)"),
        )
        if path:
            from pathlib import Path

            self.save_requested.emit(Path(path))

    # --- helpers --------------------------------------------------------------------------

    def _matches(self, row: Row, wanted: str, query: str) -> bool:
        editor = self.editor
        assert editor is not None
        if wanted == "deleted":
            match = row.deleted
        elif row.deleted:
            return False
        elif wanted == "problems":
            match = row.row_id in self.issues
        elif wanted == "needs_fix":
            match = "needs_fix" in row.labels
        elif wanted == "reviewed":
            match = "reviewed" in row.labels
        elif wanted == "changed":
            match = editor.is_changed(row)
        elif wanted == "added":
            match = row.origin != "file"
        else:
            match = True
        if match and query:
            haystack = normalize_text(f"{editor.question(row)} {editor.answer(row)}")
            match = query in haystack
        return match

    def _notes(self, row: Row) -> str:
        notes = [self._issue_name(i) for i in self.issues.get(row.row_id, [])]
        if "needs_fix" in row.labels:
            notes.append(self.tr("to fix"))
        if "reviewed" in row.labels:
            notes.append(self.tr("reviewed"))
        if "from_feedback" in row.labels:
            notes.append(self.tr("from Chat"))
        if self.editor is not None and self.editor.is_changed(row):
            notes.append(self.tr("changed"))
        if row.deleted:
            notes.append(self.tr("deleted"))
        return ", ".join(notes)

    def _problem_breakdown(self) -> str:
        counts: dict[str, int] = {}
        for problems in self.issues.values():
            for issue in problems:
                counts[issue] = counts.get(issue, 0) + 1
        return ", ".join(
            f"{self._issue_name(issue)} {text.integer(count)}"  # type: ignore[arg-type]
            for issue, count in counts.items()
        )

    def _issue_name(self, issue: Issue) -> str:
        names = {
            "empty": self.tr("empty"),
            "duplicate": self.tr("repeated question"),
            "too_long": self.tr("very long"),
            "short_answer": self.tr("very short answer"),
            "repeats_question": self.tr("answer repeats the question"),
        }
        return names[issue]

    def _issue_text(self, issue: Issue) -> str:
        texts = {
            "empty": self.tr(
                "The question or the answer is empty: the model learns nothing from it."
            ),
            "duplicate": self.tr(
                "The same question appears more than once. If the answers differ, the model "
                "learns both; keep the right one."
            ),
            "too_long": self.tr(
                "This example is very long; training may cut off the end of its answer."
            ),
            "short_answer": self.tr(
                "The answer is only a few characters. Is that really the whole answer?"
            ),
            "repeats_question": self.tr(
                "The answer only repeats the question: the model would learn to echo."
            ),
        }
        return texts[issue]


def _preview(value: str) -> str:
    flat = " ".join(value.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[: PREVIEW_CHARS - 1] + "…"
