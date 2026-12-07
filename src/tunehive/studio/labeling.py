"""The labels step: give texts labels, quickly, with local suggestions.

A labeling job starts from a dataset file that may be fully labeled, partly labeled or
not labeled at all. The label set can grow and change at any time. Texts are labeled
in a table (many at once) or one by one in quick mode, where number keys pick a label,
Enter accepts the suggestion, S skips and Backspace undoes. Approved labels become a
training dataset and an eval set.
"""

from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.labeling.store import FROM_FILE, Item, LabelingRecord
from tunehive.studio import text
from tunehive.studio.pages import make_table, page_header, page_layout, section_layout
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, EmptyState, label

QUICK_KEYS = 9
"""Labels 1 to 9 have a number key in quick mode."""
TABLE_ROWS_SHOWN = 14
CELL_CHARS = 160
ALL, UNLABELED, LABELED = "__all", "__unlabeled", "__labeled"


@dataclass
class LabelingSnapshot:
    records: list[LabelingRecord] = field(default_factory=list)
    record: LabelingRecord | None = None
    items: list[Item] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    next_ids: list[int] = field(default_factory=list)
    """Unlabeled items in the order to label them (least sure suggestions first)."""


class ColumnsDialog(QDialog):
    """Which column holds the texts, and which (if any) holds labels already."""

    def __init__(
        self,
        name: str,
        columns: list[str],
        text_column: str | None,
        label_column: str | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Label %1").replace("%1", name))
        form = QFormLayout(self)
        self.text = QComboBox()
        self.label = QComboBox()
        self.label.addItem(self.tr("None: nothing is labeled yet"), None)
        for column in columns:
            self.text.addItem(column, column)
            self.label.addItem(column, column)
        if text_column is not None:
            self.text.setCurrentIndex(self.text.findData(text_column))
        if label_column is not None:
            self.label.setCurrentIndex(self.label.findData(label_column))
        form.addRow(self.tr("Texts"), self.text)
        form.addRow(self.tr("Existing labels"), self.label)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def choice(self) -> tuple[str, str | None]:
        label_column = self.label.currentData()
        return str(self.text.currentData()), label_column if isinstance(label_column, str) else None


class LabelingPage(QWidget):
    file_chosen = Signal(object)
    """A dataset ``Path`` to start labeling (the window asks for its columns)."""
    labeling_selected = Signal(str)
    label_requested = Signal(object, object)
    """A list of item IDs and a label name, or None to remove their label."""
    labels_requested = Signal(object)
    """Several labels at once: a dict of label name → item IDs (one change, one save)."""
    add_label_requested = Signal(str)
    rename_label_requested = Signal(str, str)
    merge_label_requested = Signal(str, str)
    delete_label_requested = Signal(str)
    suggest_requested = Signal()
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.snapshot = LabelingSnapshot()
        self.busy = False
        self.skipped: set[int] = set()
        self.undo: list[tuple[int, str | None]] = []
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Labels"),
            self.tr(
                "Give texts labels: in a table, or one by one with number keys. Labels already "
                "in the file are kept, and new labels can be added at any time. A local model "
                "suggests labels from the ones you gave."
            ),
        )
        self.new = QPushButton(self.tr("Label a file…"))
        header.addWidget(self.new, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        self.empty = EmptyState(
            self.tr("Nothing to label yet"),
            self.tr(
                "Choose a JSONL, CSV or Parquet file with a text column. It may be labeled, "
                "partly labeled or not labeled at all."
            ),
        )
        layout.addWidget(self.empty)

        self.content = QWidget()
        body = section_layout(self.content)
        top = QHBoxLayout()
        self.labelings = QComboBox()
        top.addWidget(self.labelings, 1)
        self.suggest = QPushButton(self.tr("Suggest labels"))
        self.suggest.setToolTip(
            self.tr("Suggest a label for every unlabeled text from the labeled ones (local).")
        )
        self.export = QPushButton(self.tr("Use labels"))
        self.export.setObjectName("Primary")
        self.export.setToolTip(
            self.tr("Save the labeled texts as a training dataset and an eval set.")
        )
        top.addWidget(self.suggest)
        top.addWidget(self.export)
        body.addLayout(top)
        self.status = label("", "Secondary", word_wrap=True)
        body.addWidget(self.status)

        columns = QHBoxLayout()
        columns.setSpacing(12)
        columns.addWidget(self._label_set_card(), 0)
        work = QVBoxLayout()
        modes = QHBoxLayout()
        self.table_mode = QPushButton(self.tr("Table"))
        self.quick_mode = QPushButton(self.tr("Quick labeling"))
        for button in (self.table_mode, self.quick_mode):
            button.setCheckable(True)
            modes.addWidget(button)
        modes.addStretch(1)
        work.addLayout(modes)
        self.modes = QStackedWidget()
        self.modes.addWidget(self._table_view())
        self.modes.addWidget(self._quick_view())
        work.addWidget(self.modes)
        columns.addLayout(work, 1)
        body.addLayout(columns)
        layout.addWidget(self.content)
        layout.addStretch(1)

        self.new.clicked.connect(self._choose_file)
        self.labelings.activated.connect(self._labeling_chosen)
        self.suggest.clicked.connect(self.suggest_requested)
        self.export.clicked.connect(self.export_requested)
        self.table_mode.clicked.connect(lambda: self.show_mode(0))
        self.quick_mode.clicked.connect(lambda: self.show_mode(1))
        self.show_mode(0)
        self.set_snapshot(self.snapshot)

    # --- building ---------------------------------------------------------------------------

    def _label_set_card(self) -> Card:
        card = Card()
        card.setMinimumWidth(240)
        card.body.addWidget(label(self.tr("Label set"), "CardTitle"))
        self.label_list = QListWidget()
        self.label_list.setMinimumHeight(220)
        card.body.addWidget(self.label_list)
        buttons = QHBoxLayout()
        self.add_label = QPushButton(self.tr("Add"))
        self.rename_label = QPushButton(self.tr("Rename"))
        buttons.addWidget(self.add_label)
        buttons.addWidget(self.rename_label)
        card.body.addLayout(buttons)
        more = QHBoxLayout()
        self.merge_label = QPushButton(self.tr("Merge into…"))
        self.delete_label = QPushButton(self.tr("Delete"))
        self.delete_label.setObjectName("Danger")
        more.addWidget(self.merge_label)
        more.addWidget(self.delete_label)
        card.body.addLayout(more)
        self.add_label.clicked.connect(self._ask_new_label)
        self.rename_label.clicked.connect(self._ask_rename)
        self.merge_label.clicked.connect(self._ask_merge)
        self.delete_label.clicked.connect(self._delete_selected_label)
        self.label_list.itemSelectionChanged.connect(self._update_buttons)
        return card

    def _table_view(self) -> QWidget:
        view = QWidget()
        layout = section_layout(view)
        filters = QHBoxLayout()
        self.filter = QComboBox()
        filters.addWidget(label(self.tr("Show")))
        filters.addWidget(self.filter, 1)
        layout.addLayout(filters)
        self.table = make_table(
            [self.tr("#"), self.tr("Text"), self.tr("Label"), self.tr("Suggested"), self.tr("By")],
            1,
        )
        self.table.setSelectionMode(self.table.SelectionMode.ExtendedSelection)
        self.table.setWordWrap(True)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        self.apply_choice = QComboBox()
        self.apply = QPushButton(self.tr("Give this label"))
        self.accept_suggested = QPushButton(self.tr("Accept suggestions"))
        self.clear = QPushButton(self.tr("Remove label"))
        actions.addWidget(self.apply_choice, 1)
        for button in (self.apply, self.accept_suggested, self.clear):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.filter.activated.connect(lambda _index: self._fill_table())
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.apply.clicked.connect(self._apply_to_selection)
        self.accept_suggested.clicked.connect(self._accept_selected_suggestions)
        self.clear.clicked.connect(lambda: self._label_selection(None))
        return view

    def _quick_view(self) -> QWidget:
        view = QWidget()
        layout = section_layout(view)
        card = Card()
        self.quick_progress = label("", "Secondary")
        card.body.addWidget(self.quick_progress)
        self.quick_text = QPlainTextEdit()
        self.quick_text.setReadOnly(True)
        font = QFont(self.quick_text.font())
        font.setPointSizeF(font.pointSizeF() * 1.25)
        self.quick_text.setFont(font)
        self.quick_text.setMinimumHeight(160)
        card.body.addWidget(self.quick_text)
        self.quick_hint = label("", "Secondary", word_wrap=True)
        card.body.addWidget(self.quick_hint)
        self.quick_buttons = QHBoxLayout()
        self.quick_buttons.setSpacing(6)
        card.body.addLayout(self.quick_buttons)
        controls = QHBoxLayout()
        self.skip = QPushButton(self.tr("Skip (S)"))
        self.back = QPushButton(self.tr("Undo (Backspace)"))
        self.take_suggestion = QPushButton(self.tr("Accept suggestion (Enter)"))
        self.take_suggestion.setObjectName("Primary")
        controls.addWidget(self.back)
        controls.addStretch(1)
        controls.addWidget(self.skip)
        controls.addWidget(self.take_suggestion)
        card.body.addLayout(controls)
        layout.addWidget(card)
        self.skip.clicked.connect(self._skip)
        self.back.clicked.connect(self._undo_last)
        self.take_suggestion.clicked.connect(self._accept_current_suggestion)
        context = Qt.ShortcutContext.WidgetWithChildrenShortcut
        for key in range(1, QUICK_KEYS + 1):
            shortcut = QShortcut(QKeySequence(str(key)), view)
            shortcut.setContext(context)
            shortcut.activated.connect(lambda key=key: self._quick_label_number(key))
        for sequence, action in (
            ("Return", self._accept_current_suggestion),
            ("Enter", self._accept_current_suggestion),
            ("S", self._skip),
            ("Backspace", self._undo_last),
            ("Ctrl+Z", self._undo_last),
        ):
            shortcut = QShortcut(QKeySequence(sequence), view)
            shortcut.setContext(context)
            shortcut.activated.connect(action)
        self.quick_view = view
        self.quick_label_buttons: list[QPushButton] = []
        return view

    # --- data -------------------------------------------------------------------------------

    def set_snapshot(self, snapshot: LabelingSnapshot) -> None:
        if (
            self.snapshot.record is None
            or snapshot.record is None
            or (snapshot.record.labeling_id != self.snapshot.record.labeling_id)
        ):
            self.skipped.clear()
            self.undo.clear()
        self.snapshot = snapshot
        self.empty.setVisible(not snapshot.records)
        self.content.setVisible(bool(snapshot.records))
        self.labelings.clear()
        for record in snapshot.records:
            self.labelings.addItem(
                self.tr("%1 · %2")
                .replace("%1", record.name)
                .replace("%2", text.relative_time(record.created_at)),
                record.labeling_id,
            )
        if snapshot.record is not None:
            self.labelings.setCurrentIndex(self.labelings.findData(snapshot.record.labeling_id))
        self._fill_label_set()
        self._fill_filter()
        self._fill_table()
        self._fill_quick()
        self._update_status()
        self._update_buttons()

    def set_busy(self, busy: bool, message: str = "") -> None:
        self.busy = busy
        if message:
            self.show_status(message)
        self._update_buttons()

    def show_status(self, message: str, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)

    def show_mode(self, index: int) -> None:
        self.modes.setCurrentIndex(index)
        self.table_mode.setChecked(index == 0)
        self.quick_mode.setChecked(index == 1)
        if index == 1:
            self._fill_quick()
            self.quick_view.setFocus()

    def ask_columns(
        self, path: Path, columns: list[str], text_column: str | None, label_column: str | None
    ) -> tuple[str, str | None] | None:
        dialog = ColumnsDialog(path.name, columns, text_column, label_column, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.choice()

    def _names(self) -> list[str]:
        record = self.snapshot.record
        return record.label_names() if record is not None else []

    def _fill_label_set(self) -> None:
        selected = self._selected_label()
        self.label_list.clear()
        for number, name in enumerate(self._names(), start=1):
            count = self.snapshot.counts.get(name, 0)
            key = f"{number}. " if number <= QUICK_KEYS else ""
            item = QListWidgetItem(f"{key}{name}  ({text.integer(count)})")
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.label_list.addItem(item)
            if name == selected:
                item.setSelected(True)
        self.apply_choice.clear()
        for name in self._names():
            self.apply_choice.addItem(name, name)

    def _fill_filter(self) -> None:
        current = self.filter.currentData()
        self.filter.clear()
        self.filter.addItem(self.tr("All texts"), ALL)
        self.filter.addItem(self.tr("Without a label"), UNLABELED)
        self.filter.addItem(self.tr("With a label"), LABELED)
        for name in self._names():
            self.filter.addItem(self.tr("Label: %1").replace("%1", name), name)
        index = self.filter.findData(current)
        self.filter.setCurrentIndex(max(index, 0))

    def shown_items(self) -> list[Item]:
        choice = self.filter.currentData()
        items = self.snapshot.items
        if choice == UNLABELED:
            return [i for i in items if i.label is None]
        if choice == LABELED:
            return [i for i in items if i.label is not None]
        if isinstance(choice, str) and choice != ALL:
            return [i for i in items if i.label == choice]
        return list(items)

    def _fill_table(self) -> None:
        selected = set(self.selected_ids())
        rows = self.shown_items()
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for row, item in enumerate(rows):
            snippet = " ".join(item.text.split())
            if len(snippet) > CELL_CHARS:
                snippet = snippet[: CELL_CHARS - 1] + "…"
            suggestion = ""
            if item.label is None and item.suggestion is not None:
                suggestion = item.suggestion
                if item.confidence is not None:
                    suggestion += f" ({text.percent(item.confidence)})"
            cells = [
                str(item.id + 1),
                snippet,
                item.label or "",
                suggestion,
                self._labeled_by(item),
            ]
            for column, value in enumerate(cells):
                cell = QTableWidgetItem(value)
                cell.setData(Qt.ItemDataRole.UserRole, item.id)
                if column == 1:
                    cell.setToolTip(item.text[:2000])
                self.table.setItem(row, column, cell)
        model = self.table.selectionModel()
        for row, item in enumerate(rows):
            if item.id in selected:
                model.select(
                    self.table.model().index(row, 0),
                    model.SelectionFlag.Select | model.SelectionFlag.Rows,
                )
        self.table.blockSignals(False)
        header = self.table.horizontalHeader().sizeHint().height()
        shown = min(len(rows), TABLE_ROWS_SHOWN)
        self.table.setFixedHeight(
            header + shown * self.table.verticalHeader().defaultSectionSize() + 4
        )

    def _labeled_by(self, item: Item) -> str:
        if item.labeled_by is None:
            return ""
        if item.labeled_by == FROM_FILE:
            return self.tr("the file")
        return item.labeled_by

    def selected_ids(self) -> list[int]:
        ids = []
        for index in self.table.selectionModel().selectedRows():
            cell = self.table.item(index.row(), 0)
            if cell is not None:
                ids.append(int(cell.data(Qt.ItemDataRole.UserRole)))
        return ids

    def _update_status(self) -> None:
        record = self.snapshot.record
        if record is None:
            return
        total = len(self.snapshot.items)
        labeled = sum(1 for i in self.snapshot.items if i.label is not None)
        self.show_status(
            self.tr("%1 of %2 texts are labeled. Texts from %3, column %4.")
            .replace("%1", text.integer(labeled))
            .replace("%2", text.integer(total))
            .replace("%3", record.source_name)
            .replace("%4", record.text_column)
        )

    def _update_buttons(self) -> None:
        idle = not self.busy and self.snapshot.record is not None
        has_label = self._selected_label() is not None
        selection = bool(self.selected_ids())
        self.new.setEnabled(not self.busy)
        self.add_label.setEnabled(idle)
        for button in (self.rename_label, self.merge_label, self.delete_label):
            button.setEnabled(idle and has_label)
        self.merge_label.setEnabled(idle and has_label and len(self._names()) > 1)
        self.apply.setEnabled(idle and selection and bool(self._names()))
        self.clear.setEnabled(idle and selection)
        self.accept_suggested.setEnabled(idle and selection)
        self.suggest.setEnabled(idle and len(self._names()) > 1)
        self.export.setEnabled(idle and any(i.label for i in self.snapshot.items))
        for button in self.quick_label_buttons:
            button.setEnabled(idle)

    # --- quick mode -------------------------------------------------------------------------

    def current_item(self) -> Item | None:
        by_id = {item.id: item for item in self.snapshot.items}
        for item_id in self.snapshot.next_ids:
            if item_id not in self.skipped and by_id.get(item_id) is not None:
                return by_id[item_id]
        return None

    def _fill_quick(self) -> None:
        while self.quick_buttons.count():
            child = self.quick_buttons.takeAt(0)
            widget = child.widget() if child is not None else None
            if widget is not None:
                widget.deleteLater()
        self.quick_label_buttons = []
        for number, name in enumerate(self._names(), start=1):
            caption = f"{number}  {name}" if number <= QUICK_KEYS else name
            button = QPushButton(caption)
            button.clicked.connect(lambda _checked=False, name=name: self._quick_label(name))
            self.quick_buttons.addWidget(button)
            self.quick_label_buttons.append(button)
        self.quick_buttons.addStretch(1)
        item = self.current_item()
        total = len(self.snapshot.items)
        labeled = sum(1 for i in self.snapshot.items if i.label is not None)
        self.quick_progress.setText(
            self.tr("%1 of %2 labeled")
            .replace("%1", text.integer(labeled))
            .replace("%2", text.integer(total))
        )
        if item is None:
            self.quick_text.setPlainText("")
            self.quick_hint.setText(
                self.tr("Every text is labeled or skipped.")
                if total
                else self.tr("Choose a file to label.")
            )
            self.take_suggestion.setEnabled(False)
            self.skip.setEnabled(False)
            return
        self.quick_text.setPlainText(item.text)
        if item.suggestion is not None:
            sure = text.percent(item.confidence or 0.0)
            self.quick_hint.setText(
                self.tr("Suggested: %1 (sure: %2)")
                .replace("%1", item.suggestion)
                .replace("%2", sure)
            )
        else:
            self.quick_hint.setText(self.tr("Press a number to give its label."))
        self.take_suggestion.setEnabled(item.suggestion is not None and not self.busy)
        self.skip.setEnabled(True)
        self.back.setEnabled(bool(self.undo))

    def _quick_label_number(self, number: int) -> None:
        names = self._names()
        if self.modes.currentIndex() == 1 and 0 < number <= min(len(names), QUICK_KEYS):
            self._quick_label(names[number - 1])

    def _quick_label(self, name: str | None) -> None:
        item = self.current_item()
        if item is None or self.busy:
            return
        self.undo.append((item.id, item.label))
        self.label_requested.emit([item.id], name)

    def _accept_current_suggestion(self) -> None:
        item = self.current_item()
        if self.modes.currentIndex() == 1 and item is not None and item.suggestion is not None:
            self._quick_label(item.suggestion)

    def _skip(self) -> None:
        item = self.current_item()
        if self.modes.currentIndex() == 1 and item is not None:
            self.skipped.add(item.id)
            self._fill_quick()

    def _undo_last(self) -> None:
        if self.modes.currentIndex() == 1 and self.undo and not self.busy:
            item_id, before = self.undo.pop()
            self.skipped.discard(item_id)
            self.label_requested.emit([item_id], before)

    # --- table and label set actions --------------------------------------------------------

    def _label_selection(self, name: str | None) -> None:
        ids = self.selected_ids()
        if ids:
            self.label_requested.emit(ids, name)

    def _apply_to_selection(self) -> None:
        name = self.apply_choice.currentData()
        if isinstance(name, str):
            self._label_selection(name)

    def _accept_selected_suggestions(self) -> None:
        by_id = {item.id: item for item in self.snapshot.items}
        groups: dict[str, list[int]] = {}
        for item_id in self.selected_ids():
            item = by_id.get(item_id)
            if item is not None and item.label is None and item.suggestion is not None:
                groups.setdefault(item.suggestion, []).append(item_id)
        if groups:
            self.labels_requested.emit(groups)

    def _selected_label(self) -> str | None:
        items = self.label_list.selectedItems()
        return str(items[0].data(Qt.ItemDataRole.UserRole)) if items else None

    def _ask_new_label(self) -> None:
        name, ok = QInputDialog.getText(self, self.tr("New label"), self.tr("Label name"))
        if ok and name.strip():
            self.add_label_requested.emit(name)

    def _ask_rename(self) -> None:
        old = self._selected_label()
        if old is None:
            return
        new, ok = QInputDialog.getText(
            self, self.tr("Rename label"), self.tr("New name for %1").replace("%1", old), text=old
        )
        if ok and new.strip() and new.strip() != old:
            self.rename_label_requested.emit(old, new)

    def _ask_merge(self) -> None:
        source = self._selected_label()
        others = [name for name in self._names() if name != source]
        if source is None or not others:
            return
        target, ok = QInputDialog.getItem(
            self,
            self.tr("Merge labels"),
            self.tr("Move every text labeled %1 to:").replace("%1", source),
            others,
            0,
            False,
        )
        if ok and target:
            self.merge_label_requested.emit(source, target)

    def _delete_selected_label(self) -> None:
        name = self._selected_label()
        if name is not None:
            self.delete_label_requested.emit(name)

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Choose a file to label"),
            "",
            self.tr("Datasets (*.jsonl *.csv *.parquet);;All files (*)"),
        )
        if path:
            self.file_chosen.emit(Path(path))

    def _labeling_chosen(self, index: int) -> None:
        labeling_id = self.labelings.itemData(index)
        if isinstance(labeling_id, str):
            self.labeling_selected.emit(labeling_id)
