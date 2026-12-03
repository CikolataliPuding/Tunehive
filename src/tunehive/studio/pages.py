"""Studio's pages: welcome, assistant overview, and the workflow steps."""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.assistants.project import Assistant
from tunehive.studio import text
from tunehive.studio.data import DOCUMENTS_ONLY, AssistantSnapshot
from tunehive.studio.widgets import Badge, Card, EmptyState, InfoCard, label


def page_layout(page: QWidget) -> QVBoxLayout:
    """A scrolling page body with standard margins."""
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setObjectName("Canvas")
    scroll.setWidgetResizable(True)
    content = QWidget()
    content.setObjectName("Canvas")
    scroll.setWidget(content)
    outer.addWidget(scroll)
    layout = QVBoxLayout(content)
    layout.setContentsMargins(28, 24, 28, 24)
    layout.setSpacing(16)
    return layout


def make_table(headers: list[str], stretch: int) -> QTableWidget:
    """A read-only table; column ``stretch`` takes the spare width, others fit content."""
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setShowGrid(False)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    # Columns share the card's width; the table grows instead of scrolling.
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.verticalHeader().setDefaultSectionSize(36)
    table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
    return table


def section_layout(widget: QWidget) -> QVBoxLayout:
    """A plain vertical layout without margins, for sections inside a page."""
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(16)
    return layout


def page_header(title: str, subtitle: str) -> tuple[QHBoxLayout, QLabel]:
    """A page title row; returns the row (for buttons) and the subtitle label."""
    row = QHBoxLayout()
    titles = QVBoxLayout()
    titles.setSpacing(2)
    titles.addWidget(label(title, "PageTitle"))
    subtitle_label = label(subtitle, "PageSubtitle", word_wrap=True)
    titles.addWidget(subtitle_label)
    row.addLayout(titles, 1)
    return row, subtitle_label


def set_badge(table: QTableWidget, row: int, column: int, caption: str, status: str) -> None:
    """Put a colored status pill in a table cell."""
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(4, 2, 4, 2)
    layout.addWidget(Badge(caption, status))
    layout.addStretch(1)
    table.setCellWidget(row, column, holder)


def fit_badge_column(table: QTableWidget, column: int) -> None:
    """Cell widgets don't count for ResizeToContents: size a badge column by hand."""
    header = table.horizontalHeader()
    header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
    widths = [
        w.sizeHint().width()
        for row in range(table.rowCount())
        if (w := table.cellWidget(row, column)) is not None
    ]
    table.setColumnWidth(column, max([header.sectionSizeHint(column), *widths]) + 8)


def fit_height(table: QTableWidget) -> None:
    """Show every row: the page scrolls, not the table."""
    header = table.horizontalHeader().sizeHint().height()
    rows = table.rowCount() * table.verticalHeader().defaultSectionSize()
    table.setFixedHeight(header + rows + 2 * table.frameWidth() + 2)


class WelcomePage(QWidget):
    open_requested = Signal(Path)
    create_requested = Signal(Path, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = page_layout(self)
        layout.addStretch(1)
        card = Card()
        card.setMaximumWidth(520)
        card.body.setSpacing(10)
        card.body.addWidget(label(self.tr("Welcome to Tunehive Studio"), "PageTitle"))
        card.body.addWidget(
            label(
                self.tr(
                    "A project holds your assistants, their training runs and versions. "
                    "Open an existing project folder or create a new one."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        buttons = QHBoxLayout()
        self.open_button = QPushButton(self.tr("Open project…"))
        self.create_button = QPushButton(self.tr("Create project…"))
        self.create_button.setObjectName("Primary")
        buttons.addWidget(self.create_button)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        card.body.addLayout(buttons)
        self.error = label("", "ErrorText", word_wrap=True)
        self.error.hide()
        card.body.addWidget(self.error)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(card)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(2)

        self.open_button.clicked.connect(self._ask_open)
        self.create_button.clicked.connect(self._ask_create)

    def show_error(self, message: str) -> None:
        self.error.setText(message)
        self.error.setVisible(bool(message))

    def _ask_open(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.tr("Open project folder"))
        if folder:
            self.open_requested.emit(Path(folder))

    def _ask_create(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.tr("Choose a folder for the project"))
        if not folder:
            return
        name, ok = QInputDialog.getText(
            self, self.tr("Create project"), self.tr("Project name:"), text=Path(folder).name
        )
        if ok and name.strip():
            self.create_requested.emit(Path(folder), name.strip())


class OverviewPage(QWidget):
    new_run_requested = Signal()
    run_opened = Signal(str)
    version_opened = Signal(str)
    """A version's run ID: its evaluation is shown."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = page_layout(self)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title = label("", "PageTitle")
        self.subtitle = label("", "PageSubtitle")
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        header.addLayout(titles, 1)
        self.new_run = QPushButton(self.tr("New run"))
        self.new_run.setObjectName("Primary")
        self.new_run.clicked.connect(self.new_run_requested)
        header.addWidget(self.new_run, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.latest = InfoCard(self.tr("Latest version"))
        self.base_model = InfoCard(self.tr("Base model"))
        self.run_count = InfoCard(self.tr("Runs"))
        for card in (self.latest, self.base_model, self.run_count):
            cards.addWidget(card)
        layout.addLayout(cards)

        self.versions_card = Card()
        self.versions_card.body.addWidget(label(self.tr("Versions"), "CardTitle"))
        self.versions = make_table(
            [
                self.tr("Version"),
                self.tr("Created"),
                self.tr("Run"),
                self.tr("Val loss"),
                self.tr("Compared with"),
                self.tr("Improved"),
                self.tr("Regressed"),
                self.tr("Unchanged"),
            ],
            stretch=4,
        )
        self.versions_empty = EmptyState(
            self.tr("No versions yet"),
            self.tr(
                "Train a run and evaluate it, or evaluate a base model with the assistant's "
                "documents. Then turn the evaluation into a version."
            ),
        )
        self.versions.setToolTip(self.tr("Double-click a version to see its evaluation"))
        self._version_runs: list[str] = []
        self.versions.cellDoubleClicked.connect(
            lambda row, _column: self.version_opened.emit(self._version_runs[row])
        )
        self.versions_card.body.addWidget(self.versions)
        self.versions_card.body.addWidget(self.versions_empty)
        layout.addWidget(self.versions_card)

        self.runs_card = Card()
        self.runs_card.body.addWidget(label(self.tr("Runs"), "CardTitle"))
        self.runs = make_table(
            [
                self.tr("Run"),
                self.tr("Started"),
                self.tr("Status"),
                self.tr("Method"),
                self.tr("Base model"),
                self.tr("Steps"),
                self.tr("Final loss"),
            ],
            stretch=4,
        )
        self.runs_empty = EmptyState(
            self.tr("Start your first run"),
            self.tr("Pick a dataset and a base model to fine-tune this assistant."),
        )
        self.runs.setToolTip(self.tr("Double-click a run to open it"))
        self._run_ids: list[str] = []
        self.runs.cellDoubleClicked.connect(
            lambda row, _column: self.run_opened.emit(self._run_ids[row])
        )
        self.runs_card.body.addWidget(self.runs)
        self.runs_card.body.addWidget(self.runs_empty)
        layout.addWidget(self.runs_card)
        layout.addStretch(1)

    def set_snapshot(self, snapshot: AssistantSnapshot) -> None:
        assistant = snapshot.assistant
        self.title.setText(assistant.name)
        self.subtitle.setText(
            assistant.description
            or self.tr("Created %1").replace("%1", text.relative_time(assistant.created_at))
        )

        latest = snapshot.versions[0] if snapshot.versions else None
        if latest:
            val = latest.validation_metrics.get("val_loss")
            detail = (
                self.tr("val loss %1").replace("%1", text.number(val))
                if val is not None
                else self.tr("no validation")
            )
            self.latest.set(latest.version_id, detail)
            self.base_model.set(
                latest.base_model.model_id,
                latest.method.upper() if latest.method else self.tr("Documents only"),
            )
        else:
            self.latest.set(self.tr("None yet"))
            run = snapshot.runs[0] if snapshot.runs else None
            self.base_model.set(run.base_model if run else "—", run.method.upper() if run else "")
        finished = sum(1 for r in snapshot.runs if r.status == "finished")
        self.run_count.set(
            text.integer(len(snapshot.runs)),
            self.tr("%1 finished").replace("%1", text.integer(finished)),
        )

        self._version_runs = [version.run_id or DOCUMENTS_ONLY for version in snapshot.versions]
        self.versions.setRowCount(len(snapshot.versions))
        for row, version in enumerate(snapshot.versions):
            val = version.validation_metrics.get("val_loss")
            summary = version.eval_summary
            compared = (
                self.tr("previous version")
                if summary.compared_with == "previous"
                else self.tr("base model")
            )
            cells = [
                version.version_id,
                text.relative_time(version.created_at),
                text.short_run(version.run_id) if version.run_id else self.tr("Documents only"),
                text.number(val, 4) if val is not None else "—",
                compared,
                text.integer(summary.improved),
                text.integer(summary.regressed),
                text.integer(summary.unchanged),
            ]
            for column, value in enumerate(cells):
                self.versions.setItem(row, column, QTableWidgetItem(value))
        fit_height(self.versions)
        self.versions.setVisible(bool(snapshot.versions))
        self.versions_empty.setVisible(not snapshot.versions)

        self._run_ids = [run.run_id for run in snapshot.runs]
        self.runs.setRowCount(len(snapshot.runs))
        for row, run in enumerate(snapshot.runs):
            steps = (
                f"{text.integer(run.completed_steps or 0)} / {text.integer(run.total_steps)}"
                if run.total_steps
                else "—"
            )
            cells = [
                text.short_run(run.run_id),
                text.relative_time(run.started_at) if run.started_at else "—",
                "",
                run.method.upper(),
                run.base_model,
                steps,
                text.number(run.final_loss, 4) if run.final_loss is not None else "—",
            ]
            for column, value in enumerate(cells):
                self.runs.setItem(row, column, QTableWidgetItem(value))
            set_badge(self.runs, row, 2, text.run_status(run.status), run.status)
        fit_badge_column(self.runs, 2)
        fit_height(self.runs)
        self.runs.setVisible(bool(snapshot.runs))
        self.runs_empty.setVisible(not snapshot.runs)


class NewAssistantDialog(QDialog):
    """Asks for a name and description; ``create`` does the work and may raise."""

    def __init__(
        self, create: Callable[[str, str], Assistant], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._create = create
        self.created: Assistant | None = None
        self.setWindowTitle(self.tr("New assistant"))
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(label(self.tr("Name"), "CardLabel"))
        self.name = QLineEdit()
        self.name.setPlaceholderText(self.tr("Maintenance manual assistant"))
        layout.addWidget(self.name)
        layout.addWidget(label(self.tr("Description (optional)"), "CardLabel"))
        self.description = QPlainTextEdit()
        self.description.setPlaceholderText(
            self.tr("Answers technicians' questions about compressor maintenance.")
        )
        self.description.setFixedHeight(80)
        layout.addWidget(self.description)
        self.error = label("", "ErrorText", word_wrap=True)
        self.error.hide()
        layout.addWidget(self.error)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton(self.tr("Cancel"))
        self.create_button = QPushButton(self.tr("Create assistant"))
        self.create_button.setObjectName("Primary")
        self.create_button.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(self.create_button)
        layout.addLayout(buttons)

        cancel.clicked.connect(self.reject)
        self.create_button.clicked.connect(self._submit)
        self.name.textEdited.connect(lambda _: self.error.hide())

    def _submit(self) -> None:
        name = self.name.text().strip()
        if not name:
            self._show_error(self.tr("Enter a name for the assistant."))
            return
        try:
            self.created = self._create(name, self.description.toPlainText().strip())
        except Exception as exc:  # shown to the user; details are in the exception text
            self._show_error(str(exc))
            return
        self.accept()

    def _show_error(self, message: str) -> None:
        self.error.setText(message)
        self.error.show()
