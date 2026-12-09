"""The questions step: pairs a local model writes from the documents, for a person to review.

A generation runs as a job like training. Its pairs come with their source and with
what the automatic checks said; the reviewer approves, rejects or rewrites them. Only
approved pairs are saved as a training dataset and an eval set.
"""

from dataclasses import dataclass, field

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidgetItem,
    QWidget,
)

from tunehive.core.advice.data import question_generation_advice
from tunehive.core.synthetic.questions import Candidate
from tunehive.core.synthetic.run import GenerationRecord
from tunehive.studio import text
from tunehive.studio.advice import AdviceList
from tunehive.studio.pages import make_table, page_header, page_layout, section_layout
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, EmptyState, label

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TABLE_ROWS_SHOWN = 12


@dataclass
class QuestionsSnapshot:
    documents: int = 0
    generations: list[GenerationRecord] = field(default_factory=list)
    generation_id: str | None = None
    candidates: list[Candidate] = field(default_factory=list)


class QuestionsPage(QWidget):
    generate_requested = Signal(str, int)
    """A model (Hugging Face ID or folder) and how many pairs to keep."""
    cancel_requested = Signal()
    generation_selected = Signal(str)
    review_requested = Signal(object, str)
    """A list of pair IDs and ``approved``, ``rejected`` or ``pending``."""
    edit_requested = Signal(str, str, str)
    """A pair ID, the new question and the new answer."""
    export_requested = Signal()
    dataset_requested = Signal()
    """Show the Dataset tab, where the approved pairs were chosen."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.exporting = False
        self.snapshot = QuestionsSnapshot()
        self.busy = False
        self.generating = False
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Questions"),
            self.tr(
                "A local model writes question and answer pairs from the documents. Review "
                "them: only approved pairs become training data and evaluation questions."
            ),
        )
        layout.addLayout(header)

        self.empty = EmptyState(
            self.tr("Add documents first"),
            self.tr("Questions are written from the assistant's documents, in the Documents tab."),
        )
        layout.addWidget(self.empty)

        self.content = QWidget()
        body = section_layout(self.content)

        write_card = Card()
        write_card.body.addWidget(label(self.tr("Write questions"), "CardTitle"))
        write_card.body.addWidget(
            label(
                self.tr(
                    "The model runs on this computer and is downloaded once. A larger model "
                    "writes better questions; on a small GPU a 1.5B model is a good start."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        row = QHBoxLayout()
        row.addWidget(label(self.tr("Model")))
        self.model = QLineEdit(DEFAULT_MODEL)
        self.model.setPlaceholderText(DEFAULT_MODEL)
        row.addWidget(self.model, 1)
        row.addWidget(label(self.tr("Pairs")))
        self.count = QSpinBox()
        self.count.setRange(1, 5000)
        self.count.setValue(50)
        row.addWidget(self.count)
        self.generate = QPushButton(self.tr("Write questions"))
        self.generate.setObjectName("Primary")
        self.cancel = QPushButton(self.tr("Cancel"))
        row.addWidget(self.generate)
        row.addWidget(self.cancel)
        write_card.body.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        write_card.body.addWidget(self.progress)
        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        write_card.body.addWidget(self.status)
        body.addWidget(write_card)

        self.review_card = Card()
        review = self.review_card.body
        review.addWidget(label(self.tr("Review"), "CardTitle"))
        top = QHBoxLayout()
        self.generations = QComboBox()
        top.addWidget(self.generations, 1)
        self.show_kept_out = QCheckBox(self.tr("Also show what the checks kept out"))
        top.addWidget(self.show_kept_out)
        review.addLayout(top)
        self.counts = label("", "Secondary", word_wrap=True)
        review.addWidget(self.counts)
        self.advice = AdviceList()
        review.addWidget(self.advice)
        self.table = make_table(
            [
                self.tr("Status"),
                self.tr("For"),
                self.tr("Question"),
                self.tr("Answer"),
                self.tr("Source"),
            ],
            2,
        )
        self.table.setSelectionMode(self.table.SelectionMode.ExtendedSelection)
        self.table.setWordWrap(True)
        # Questions and answers share the width (wrapped); a long list scrolls in place.
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        review.addWidget(self.table)
        buttons = QHBoxLayout()
        self.approve = QPushButton(self.tr("Approve"))
        self.reject = QPushButton(self.tr("Reject"))
        self.reset = QPushButton(self.tr("Undo"))
        for button in (self.approve, self.reject, self.reset):
            buttons.addWidget(button)
        buttons.addStretch(1)
        review.addLayout(buttons)

        review.addWidget(label(self.tr("Question"), "CardLabel"))
        self.question = QLineEdit()
        review.addWidget(self.question)
        review.addWidget(label(self.tr("Answer"), "CardLabel"))
        self.answer = QPlainTextEdit()
        self.answer.setFixedHeight(72)
        review.addWidget(self.answer)
        self.original = label("", "Secondary", word_wrap=True)
        self.original.hide()
        review.addWidget(self.original)
        edit_row = QHBoxLayout()
        edit_row.addStretch(1)
        self.save_edit = QPushButton(self.tr("Save and approve"))
        edit_row.addWidget(self.save_edit)
        review.addLayout(edit_row)

        export_row = QHBoxLayout()
        self.export_note = label("", "Secondary", word_wrap=True)
        export_row.addWidget(self.export_note, 1)
        self.export = QPushButton(self.tr("Use approved pairs"))
        self.export.setObjectName("Primary")
        export_row.addWidget(self.export, 0, Qt.AlignmentFlag.AlignTop)
        review.addLayout(export_row)
        # The result shows here, next to the button: the page's status line is at the
        # top of the page, out of sight once the list is scrolled down to this button.
        result_row = QHBoxLayout()
        self.export_status = label("", "Secondary", word_wrap=True)
        self.export_status.hide()
        result_row.addWidget(self.export_status, 1)
        self.open_dataset = QPushButton(self.tr("Open the dataset"))
        self.open_dataset.hide()
        result_row.addWidget(self.open_dataset, 0, Qt.AlignmentFlag.AlignTop)
        review.addLayout(result_row)
        body.addWidget(self.review_card)
        layout.addWidget(self.content)
        layout.addStretch(1)

        self.generate.clicked.connect(self._generate)
        self.cancel.clicked.connect(self.cancel_requested)
        self.generations.activated.connect(self._generation_chosen)
        self.show_kept_out.toggled.connect(lambda _on: self._fill_table())
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.approve.clicked.connect(lambda: self._review("approved"))
        self.reject.clicked.connect(lambda: self._review("rejected"))
        self.reset.clicked.connect(lambda: self._review("pending"))
        self.save_edit.clicked.connect(self._save_edit)
        self.export.clicked.connect(self._export)
        self.open_dataset.clicked.connect(self.dataset_requested)
        self.set_snapshot(self.snapshot)

    # --- data -----------------------------------------------------------------------------

    def set_snapshot(self, snapshot: QuestionsSnapshot) -> None:
        selected = self.selected_ids()
        self.snapshot = snapshot
        self.empty.setVisible(snapshot.documents == 0 and not snapshot.generations)
        self.content.setVisible(not self.empty.isVisible())
        self.review_card.setVisible(bool(snapshot.generations))
        self.generations.clear()
        for record in snapshot.generations:
            kept = sum(record.kept.values())
            self.generations.addItem(
                self.tr("%1 · %2 · %3 pairs")
                .replace("%1", text.relative_time(record.created_at))
                .replace("%2", record.model.model_id)
                .replace("%3", text.integer(kept)),
                record.generation_id,
            )
        if snapshot.generation_id is not None:
            self.generations.setCurrentIndex(self.generations.findData(snapshot.generation_id))
        shown = next(
            (r for r in snapshot.generations if r.generation_id == snapshot.generation_id), None
        )
        self.advice.set_advice(question_generation_advice(shown) if shown is not None else [])
        self._fill_table(selected)

    def set_busy(self, busy: bool, generating: bool = False) -> None:
        self.busy = busy
        self.generating = generating
        if not generating:
            self.progress.hide()
        self._update_buttons()

    def show_progress(self, kept: int, wanted: int, asked: int, available: int) -> None:
        self.progress.setMaximum(max(wanted, 1))
        self.progress.setValue(min(kept, wanted))
        self.progress.show()
        self.show_status(
            self.tr("Writing questions… %1 of %2 pairs kept, %3 of %4 passages read")
            .replace("%1", text.integer(kept))
            .replace("%2", text.integer(wanted))
            .replace("%3", text.integer(asked))
            .replace("%4", text.integer(available)),
            error=False,
        )

    def show_status(self, message: str, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def show_export_result(self, message: str, *, error: bool = False) -> None:
        """What happened to "Use approved pairs", shown next to the button."""
        self.exporting = False
        color = COLORS["danger"] if error else COLORS["success"]
        self.export_status.setStyleSheet(f"color: {color};")
        self.export_status.setText(message)
        self.export_status.show()
        self.open_dataset.setVisible(not error)
        self._update_buttons()

    # --- the table ------------------------------------------------------------------------

    def shown(self) -> list[Candidate]:
        return [
            c
            for c in self.snapshot.candidates
            if c.rejected is None or c.review != "pending" or self.show_kept_out.isChecked()
        ]

    def selected_ids(self) -> list[str]:
        ids = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item is not None:
                ids.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return ids

    def _fill_table(self, select: list[str] | None = None) -> None:
        select = self.selected_ids() if select is None else select
        rows = self.shown()
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        sides = {"train": self.tr("Training"), "eval": self.tr("Evaluation")}
        for row, c in enumerate(rows):
            cells = [
                self._status_text(c),
                sides[c.split],
                c.question,
                c.answer,
                self.tr("%1, p. %2").replace("%1", c.document).replace("%2", str(c.page)),
            ]
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, c.id)
                if column == 0 and c.rejected is not None and c.review == "pending":
                    item.setForeground(QColor(COLORS["text_secondary"]))
                self.table.setItem(row, column, item)
        self.table.clearSelection()
        model = self.table.selectionModel()
        for row, c in enumerate(rows):
            if c.id in select:
                model.select(
                    self.table.model().index(row, 0),
                    model.SelectionFlag.Select | model.SelectionFlag.Rows,
                )
        self.table.blockSignals(False)
        self.table.resizeRowsToContents()
        visible = sum(self.table.rowHeight(r) for r in range(min(len(rows), TABLE_ROWS_SHOWN)))
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + visible + 4)
        self._update_counts()
        self._selection_changed()

    def _status_text(self, c: Candidate) -> str:
        if c.review == "approved":
            return self.tr("Approved")
        if c.review == "rejected":
            return self.tr("Rejected")
        if c.rejected is None:
            return self.tr("Waiting")
        return self.tr("Kept out: %1").replace("%1", self._reason(c.rejected))

    def _reason(self, reason: str) -> str:
        reasons = {
            "too_short": self.tr("too short"),
            "too_long": self.tr("too long"),
            "needs_context": self.tr("unclear without its passage"),
            "about_sources": self.tr("asks about sources or names"),
            "number_not_in_passage": self.tr("a number is not in the passage"),
            "not_in_passage": self.tr("the answer is not in the passage"),
            "duplicate": self.tr("asked already"),
            "same_as_eval": self.tr("also an evaluation question"),
        }
        return reasons.get(reason, reason)

    def _update_counts(self) -> None:
        candidates = self.snapshot.candidates
        approved = [c for c in candidates if c.review == "approved"]
        waiting = sum(c.review == "pending" and c.rejected is None for c in candidates)
        kept_out = sum(c.review == "pending" and c.rejected is not None for c in candidates)
        self.counts.setText(
            self.tr("%1 approved, %2 rejected, %3 waiting; the checks kept out %4.")
            .replace("%1", text.integer(len(approved)))
            .replace("%2", text.integer(sum(c.review == "rejected" for c in candidates)))
            .replace("%3", text.integer(waiting))
            .replace("%4", text.integer(kept_out))
        )
        train = sum(c.split == "train" for c in approved)
        self.export_note.setText(
            self.tr(
                "Approved pairs are saved as a training dataset (%1 pairs) and an eval set "
                "(%2 questions), and chosen for the next run."
            )
            .replace("%1", text.integer(train))
            .replace("%2", text.integer(len(approved) - train))
        )

    # --- actions --------------------------------------------------------------------------

    def _selection_changed(self) -> None:
        ids = self.selected_ids()
        one = next((c for c in self.snapshot.candidates if [c.id] == ids), None)
        self.question.setText(one.question if one else "")
        self.answer.setPlainText(one.answer if one else "")
        if one is not None and one.original_question is not None:
            self.original.setText(
                self.tr("The model wrote: %1 — %2")
                .replace("%1", one.original_question)
                .replace("%2", one.original_answer or "")
            )
            self.original.show()
        else:
            self.original.hide()
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_documents = self.snapshot.documents > 0
        self.generate.setEnabled(not self.busy and has_documents)
        self.model.setEnabled(not self.busy)
        self.count.setEnabled(not self.busy)
        self.cancel.setVisible(self.generating)
        ids = self.selected_ids()
        idle = not self.busy
        for button in (self.approve, self.reject, self.reset):
            button.setEnabled(idle and bool(ids))
        one = len(ids) == 1
        for widget in (self.question, self.answer, self.save_edit):
            widget.setEnabled(idle and one)
        approved = any(c.review == "approved" for c in self.snapshot.candidates)
        self.export.setEnabled(idle and approved and not self.exporting)
        self.export.setToolTip(
            ""
            if approved
            else self.tr("Approve pairs first: select them in the list and press Approve.")
        )

    def _export(self) -> None:
        self.exporting = True
        self.export_status.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.export_status.setText(self.tr("Saving the approved pairs…"))
        self.export_status.show()
        self.open_dataset.hide()
        self._update_buttons()
        self.export_requested.emit()

    def _generate(self) -> None:
        model = self.model.text().strip() or DEFAULT_MODEL
        self.generate_requested.emit(model, self.count.value())

    def _generation_chosen(self, index: int) -> None:
        generation_id = self.generations.itemData(index)
        if isinstance(generation_id, str):
            self.generation_selected.emit(generation_id)

    def _review(self, review: str) -> None:
        ids = self.selected_ids()
        if ids:
            self.review_requested.emit(ids, review)

    def _save_edit(self) -> None:
        ids = self.selected_ids()
        if len(ids) == 1:
            self.edit_requested.emit(ids[0], self.question.text(), self.answer.toPlainText())
