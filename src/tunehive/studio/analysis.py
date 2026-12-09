"""A first look at a dataset file: what it holds, what is wrong with it, and its topics.

Shows :class:`~tunehive.core.datasets.analysis.DatasetAnalysis`; topic groups are
computed on request, in the background, with the local embedding model.
"""

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from tunehive.core.datasets.analysis import Cluster, DatasetAnalysis, cluster_texts
from tunehive.studio import text
from tunehive.studio.pages import fit_height, make_table, section_layout
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, InfoCard, fit_to_screen, label

Embedder = Callable[[Sequence[str]], list[list[float]]]
IMBALANCE_WARNING = 5.0
"""Warn when the most common label has this many times the rows of the rarest."""
EXAMPLE_CHARS = 140


def default_embedder() -> Embedder:
    from tunehive.core.evaluation.embeddings import TransformerEmbedder

    return TransformerEmbedder()


class AnalysisDialog(QDialog):
    def __init__(
        self,
        name: str,
        analysis: DatasetAnalysis,
        texts: Sequence[str],
        embedder_factory: Callable[[], Embedder] = default_embedder,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.analysis = analysis
        self.texts = list(texts)
        self.embedder_factory = embedder_factory
        self.setWindowTitle(self.tr("Analysis of %1").replace("%1", name))
        fit_to_screen(self, 900, 760)
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = section_layout(body)
        layout.setSpacing(12)
        scroll.setWidget(body)
        outer.addWidget(scroll)

        cards = QHBoxLayout()
        self.rows_card = InfoCard(self.tr("Rows"))
        self.kind_card = InfoCard(self.tr("Kind"))
        self.repeats_card = InfoCard(self.tr("Repeated"))
        self.empty_card = InfoCard(self.tr("Empty"))
        for card in (self.rows_card, self.kind_card, self.repeats_card, self.empty_card):
            cards.addWidget(card)
        layout.addLayout(cards)

        self.notes = label("", "Secondary", word_wrap=True)
        layout.addWidget(self.notes)

        self.labels_card = Card()
        self.labels_card.body.addWidget(label(self.tr("Labels"), "CardTitle"))
        self.labels_summary = label("", "Secondary", word_wrap=True)
        self.labels_card.body.addWidget(self.labels_summary)
        self.labels_table = make_table([self.tr("Label"), self.tr("Rows"), self.tr("Share")], 0)
        self.labels_card.body.addWidget(self.labels_table)
        layout.addWidget(self.labels_card)

        columns_card = Card()
        columns_card.body.addWidget(label(self.tr("Columns"), "CardTitle"))
        self.columns_table = make_table(
            [self.tr("Column"), self.tr("Filled"), self.tr("Type"), self.tr("Different values")],
            0,
        )
        columns_card.body.addWidget(self.columns_table)
        layout.addWidget(columns_card)

        topics_card = Card()
        header = QHBoxLayout()
        header.addWidget(label(self.tr("Topics"), "CardTitle"))
        header.addStretch(1)
        self.group = QPushButton(self.tr("Group by topic"))
        header.addWidget(self.group)
        topics_card.body.addLayout(header)
        self.topics_note = label(
            self.tr(
                "Groups similar texts with the local embedding model (downloaded once, about "
                "470 MB). Useful for unlabeled data: each group may need a label."
            ),
            "Secondary",
            word_wrap=True,
        )
        topics_card.body.addWidget(self.topics_note)
        self.topics_table = make_table(
            [self.tr("Texts"), self.tr("Telling words"), self.tr("Example")], 2
        )
        self.topics_table.setWordWrap(True)
        self.topics_table.hide()
        topics_card.body.addWidget(self.topics_table)
        layout.addWidget(topics_card)
        layout.addStretch(1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close = QPushButton(self.tr("Close"))
        close.clicked.connect(self.accept)
        close_row.addWidget(close)
        outer.addLayout(close_row)

        self.group.clicked.connect(self.group_by_topic)
        self._show()

    # --- the analysis ---------------------------------------------------------------------

    def _show(self) -> None:
        a = self.analysis
        kinds = {
            "instruction": self.tr("Instruction"),
            "chat": self.tr("Chat"),
            "labeled": self.tr("Texts with labels"),
            "unknown": self.tr("Texts"),
        }
        self.rows_card.set(text.integer(a.rows))
        detail = self.tr("Text column: %1").replace("%1", a.text_column) if a.text_column else ""
        self.kind_card.set(kinds[a.kind], detail)
        self.repeats_card.set(text.integer(a.duplicates))
        self.empty_card.set(text.integer(a.empty))
        self.notes.setText("\n".join(self._notes()))
        self._show_labels()
        self._show_columns()

    def _notes(self) -> list[str]:
        a = self.analysis
        notes = []
        if a.lengths is not None:
            notes.append(
                self.tr("Text length: %1 to %2 characters, half are under %3.")
                .replace("%1", text.integer(a.lengths.shortest))
                .replace("%2", text.integer(a.lengths.longest))
                .replace("%3", text.integer(a.lengths.median))
            )
            if a.lengths.over_limit:
                notes.append(
                    self.tr("%1 rows are longer than %2 characters and may be cut in training.")
                    .replace("%1", text.integer(a.lengths.over_limit))
                    .replace("%2", text.integer(a.lengths.limit))
                )
        if a.languages:
            names = {
                "tr": self.tr("Turkish"),
                "en": self.tr("English"),
                "other": self.tr("other"),
            }
            parts = [
                f"{names.get(lang, lang)} {text.integer(count)}"
                for lang, count in sorted(a.languages.items(), key=lambda i: -i[1])
            ]
            notes.append(self.tr("Languages (a rough guess): %1").replace("%1", ", ".join(parts)))
        if a.duplicates:
            notes.append(
                self.tr("%1 rows repeat an earlier row; training uses each text once.").replace(
                    "%1", text.integer(a.duplicates)
                )
            )
        return notes

    def _show_labels(self) -> None:
        stats = self.analysis.labels
        self.labels_card.setVisible(stats is not None)
        if stats is None:
            return
        summary = (
            self.tr("Column %1: %2 labeled, %3 without a label, %4 different labels.")
            .replace("%1", stats.column)
            .replace("%2", text.integer(stats.labeled))
            .replace("%3", text.integer(stats.unlabeled))
            .replace("%4", text.integer(stats.distinct))
        )
        if stats.imbalance is not None and stats.imbalance >= IMBALANCE_WARNING:
            summary += " " + self.tr(
                "The labels are uneven: the most common has %1 times the rows of the rarest."
            ).replace("%1", text.number(stats.imbalance, 1))
            self.labels_summary.setStyleSheet(f"color: {COLORS['warning']};")
        self.labels_summary.setText(summary)
        self.labels_table.setRowCount(len(stats.counts))
        total = max(stats.labeled, 1)
        for row, (name, count) in enumerate(stats.counts.items()):
            cells = [name, text.integer(count), text.percent(count / total)]
            for column, value in enumerate(cells):
                self.labels_table.setItem(row, column, QTableWidgetItem(value))
        fit_height(self.labels_table)

    def _show_columns(self) -> None:
        kinds = {
            "text": self.tr("Text"),
            "number": self.tr("Number"),
            "boolean": self.tr("Yes/no"),
            "list": self.tr("List"),
            "object": self.tr("Object"),
            "empty": self.tr("Empty"),
            "mixed": self.tr("Mixed"),
        }
        columns = self.analysis.columns
        self.columns_table.setRowCount(len(columns))
        for row, column in enumerate(columns):
            cells = [
                column.name,
                f"{text.integer(column.filled)} / {text.integer(self.analysis.rows)}",
                kinds[column.kind],
                text.integer(column.distinct),
            ]
            for index, value in enumerate(cells):
                self.columns_table.setItem(row, index, QTableWidgetItem(value))
        fit_height(self.columns_table)

    # --- topics ---------------------------------------------------------------------------

    def group_by_topic(self) -> None:
        self.group.setEnabled(False)
        self.topics_note.setText(self.tr("Grouping the texts by topic…"))
        texts, factory = self.texts, self.embedder_factory

        def done(clusters: list[Cluster]) -> None:
            if isValid(self.topics_table):
                self.show_topics(clusters)

        def failed(exc: Exception) -> None:
            if isValid(self.topics_note):
                self.group.setEnabled(True)
                self.topics_note.setText(text.exception_message(exc))

        run_in_background(lambda: cluster_texts(texts, factory()), done, failed)

    def show_topics(self, clusters: Sequence[Cluster]) -> None:
        self.group.setEnabled(True)
        self.topics_note.setText(
            self.tr("%1 groups. The words are the ones that set each group apart.").replace(
                "%1", text.integer(len(clusters))
            )
        )
        self.topics_table.setRowCount(len(clusters))
        for row, cluster in enumerate(clusters):
            example = " ".join(self.texts[cluster.examples[0]].split()) if cluster.examples else ""
            if len(example) > EXAMPLE_CHARS:
                example = example[: EXAMPLE_CHARS - 1] + "…"
            cells = [text.integer(cluster.size), ", ".join(cluster.terms), example]
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.topics_table.setItem(row, column, item)
        self.topics_table.resizeRowsToContents()
        fit_height(self.topics_table)
        self.topics_table.show()
