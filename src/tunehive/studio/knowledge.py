"""The documents step: the files an assistant answers from (RAG).

Documents are added, read and split into passages, and indexed with a small local
embedding model; a question can be tried to see which passages the assistant would
be given. Everything happens on this computer.
"""

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidgetItem,
    QWidget,
)

from tunehive.core.knowledge.base import Hit
from tunehive.core.knowledge.documents import FILE_PATTERNS
from tunehive.studio import text
from tunehive.studio.data import KnowledgeSnapshot
from tunehive.studio.pages import fit_height, make_table, page_header, page_layout, section_layout
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, EmptyState, InfoCard, label


class KnowledgePage(QWidget):
    add_requested = Signal(object)
    """A list of ``Path`` to add."""
    remove_requested = Signal(str)
    """A document's SHA-256."""
    index_requested = Signal()
    search_requested = Signal(str)
    privacy_requested = Signal()
    """Check the documents for personal data and choose what to mask."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.snapshot = KnowledgeSnapshot([], None, "none")
        self.busy = False
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Documents"),
            self.tr(
                "Manuals, procedures and notes the assistant answers from. They are read and "
                "indexed on this computer; answers name the document and page they used."
            ),
        )
        self.add = QPushButton(self.tr("Add documents…"))
        self.privacy = QPushButton(self.tr("Personal data…"))
        self.privacy.setToolTip(
            self.tr("Find e-mail addresses, phone numbers, names and more, and mask them")
        )
        self.index = QPushButton(self.tr("Index"))
        self.index.setObjectName("Primary")
        header.addWidget(self.add, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.privacy, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.index, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.empty = EmptyState(
            self.tr("No documents yet"),
            self.tr(
                "Add PDF, Word (.docx), text files or logs (.log, .jsonl). The assistant will "
                "answer from them and say where each answer comes from."
            ),
        )
        layout.addWidget(self.empty)

        self.content = QWidget()
        body = section_layout(self.content)
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.documents_card = InfoCard(self.tr("Documents"))
        self.passages_card = InfoCard(self.tr("Passages"))
        self.index_card = InfoCard(self.tr("Search index"))
        self.index_card.detail.setWordWrap(True)
        for card in (self.documents_card, self.passages_card, self.index_card):
            cards.addWidget(card)
        body.addLayout(cards)

        table_card = Card()
        table_card.body.addWidget(label(self.tr("Documents"), "CardTitle"))
        self.table = make_table(
            [
                self.tr("Document"),
                self.tr("Type"),
                self.tr("Pages"),
                self.tr("Passages"),
                self.tr("Added"),
            ],
            0,
        )
        self.table.itemSelectionChanged.connect(self._update_buttons)
        table_card.body.addWidget(self.table)
        row = QHBoxLayout()
        row.addStretch(1)
        self.remove = QPushButton(self.tr("Remove"))
        self.remove.setObjectName("Danger")
        row.addWidget(self.remove)
        table_card.body.addLayout(row)
        body.addWidget(table_card)

        search_card = Card()
        search_card.body.addWidget(label(self.tr("Try a question"), "CardTitle"))
        search_card.body.addWidget(
            label(
                self.tr("See which passages the assistant would be given for a question."),
                "Secondary",
                word_wrap=True,
            )
        )
        search_row = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setPlaceholderText(self.tr("For example: How often is the oil filter changed?"))
        self.search = QPushButton(self.tr("Search"))
        search_row.addWidget(self.query, 1)
        search_row.addWidget(self.search)
        search_card.body.addLayout(search_row)
        self.results = make_table(
            [
                self.tr("#"),
                self.tr("Document"),
                self.tr("Page or lines"),
                self.tr("Score"),
                self.tr("Passage"),
            ],
            4,
        )
        self.results.setWordWrap(True)
        self.results.hide()
        search_card.body.addWidget(self.results)
        body.addWidget(search_card)
        layout.addWidget(self.content)
        layout.addStretch(1)

        self.add.clicked.connect(self._ask_files)
        self.index.clicked.connect(self.index_requested)
        self.privacy.clicked.connect(self.privacy_requested)
        self.remove.clicked.connect(self._remove_selected)
        self.search.clicked.connect(self._search)
        self.query.returnPressed.connect(self._search)
        self.set_snapshot(self.snapshot)

    # --- data -----------------------------------------------------------------------------

    def set_snapshot(self, snapshot: KnowledgeSnapshot) -> None:
        self.snapshot = snapshot
        documents = snapshot.documents
        self.empty.setVisible(not documents)
        self.content.setVisible(bool(documents))
        self.documents_card.set(text.integer(len(documents)))
        passages = sum(d.chunks for d in documents)
        pages = sum(d.pages for d in documents)
        self.passages_card.set(
            text.integer(passages), self.tr("%1 pages").replace("%1", text.integer(pages))
        )
        states = {
            "none": (self.tr("Not built"), self.tr("Index the documents to use them.")),
            "outdated": (
                self.tr("Out of date"),
                self.tr("The documents or their masking changed: index them again."),
            ),
            "current": (self.tr("Up to date"), ""),
        }
        value, detail = states[snapshot.state]
        if snapshot.state == "current" and snapshot.index is not None:
            detail = self.tr("Knowledge version %1").replace(
                "%1", snapshot.index.knowledge_version_id.removeprefix("sha256:")[:12]
            )
        if snapshot.masking is not None:
            masked = self.tr("Personal data masked (%1)").replace("%1", snapshot.masking.name)
            detail = "\n".join(part for part in (detail, masked) if part)
        self.index_card.set(value, detail)
        self.table.setRowCount(len(documents))
        kinds = {"pdf": "PDF", "docx": "Word", "text": self.tr("Text"), "log": self.tr("Log")}
        for row, doc in enumerate(documents):
            kind = kinds.get(doc.kind, doc.kind)
            if doc.ocr is not None:
                scanned = len(doc.ocr.pages)
                kind = (
                    self.tr("Scanned PDF")
                    if scanned >= doc.pages
                    else self.tr("PDF, %1 scanned pages").replace("%1", text.integer(scanned))
                )
            cells = [
                doc.name,
                kind,
                text.integer(doc.pages),
                text.integer(doc.chunks),
                text.relative_time(doc.added_at),
            ]
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, doc.sha256)
                if doc.ocr is not None:
                    item.setToolTip(
                        self.tr("Scanned pages read with OCR (%1, languages %2)")
                        .replace("%1", doc.ocr.engine)
                        .replace("%2", doc.ocr.languages)
                    )
                self.table.setItem(row, column, item)
        fit_height(self.table)
        if snapshot.state != "current":
            self.results.hide()
        self._update_buttons()

    def set_busy(self, busy: bool, message: str = "") -> None:
        self.busy = busy
        if message:
            self.show_status(message, error=False)
        else:
            self.status.hide()
        if not busy:
            self.progress.hide()
        self._update_buttons()

    def show_progress(self, done: int, total: int) -> None:
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress.show()
        self.show_status(
            self.tr("Indexing… %1 of %2 passages")
            .replace("%1", text.integer(done))
            .replace("%2", text.integer(total)),
            error=False,
        )

    def show_reading_progress(self, name: str, done: int, total: int) -> None:
        """Scanned pages of ``name`` being read with OCR."""
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress.show()
        self.show_status(
            self.tr("Reading the scanned pages of %1 (OCR)… %2 of %3")
            .replace("%1", name)
            .replace("%2", text.integer(done))
            .replace("%3", text.integer(total)),
            error=False,
        )

    def show_status(self, message: str, error: bool) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def show_results(self, hits: Sequence[Hit]) -> None:
        self.results.setRowCount(len(hits))
        for row, hit in enumerate(hits):
            chunk = hit.chunk
            snippet = " ".join(chunk.text.split())
            snippet = snippet if len(snippet) <= 300 else snippet[:297] + "…"
            cells = [
                str(row + 1),
                chunk.document_name,
                self._location(chunk.page, chunk.lines),
                text.number(hit.score, 2),
                snippet,
            ]
            for column, value in enumerate(cells):
                self.results.setItem(row, column, QTableWidgetItem(value))
        self.results.resizeRowsToContents()
        height = self.results.horizontalHeader().sizeHint().height() + sum(
            self.results.rowHeight(r) for r in range(len(hits))
        )
        self.results.setFixedHeight(height + 4)
        self.results.setVisible(bool(hits))

    # --- helpers --------------------------------------------------------------------------

    def _location(self, page: int, lines: tuple[int, int] | None) -> str:
        """The page, or for a log the lines a passage comes from."""
        if lines is None:
            return text.integer(page)
        first, last = (text.integer(n) for n in lines)
        if first == last:
            return self.tr("line %1").replace("%1", first)
        return self.tr("lines %1-%2").replace("%1", first).replace("%2", last)

    def selected_document(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _update_buttons(self) -> None:
        has_documents = bool(self.snapshot.documents)
        self.add.setEnabled(not self.busy)
        self.privacy.setEnabled(not self.busy and has_documents)
        self.index.setEnabled(not self.busy and has_documents and self.snapshot.state != "current")
        self.remove.setEnabled(not self.busy and self.selected_document() is not None)
        ready = not self.busy and self.snapshot.state == "current"
        self.search.setEnabled(ready)
        self.query.setEnabled(ready)

    def _ask_files(self) -> None:
        patterns = " ".join(FILE_PATTERNS)
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr("Add documents"),
            "",
            self.tr("Documents (%1);;All files (*)").replace("%1", patterns),
        )
        if paths:
            self.add_requested.emit([Path(p) for p in paths])

    def _remove_selected(self) -> None:
        sha = self.selected_document()
        if sha is not None:
            self.remove_requested.emit(sha)

    def _search(self) -> None:
        query = self.query.text().strip()
        if query and self.search.isEnabled():
            self.search_requested.emit(query)
