"""Comparing runs: their loss curves on one chart, and their settings and results side by
side with the differences marked."""

from collections.abc import Sequence

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.training.compare import CompareRow, Value, compare_runs
from tunehive.studio import text
from tunehive.studio.charts import LocaleAxis
from tunehive.studio.data import RunDetails
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import fit_to_screen, label

PRESELECTED = 2
"""The newest finished runs that start checked."""


def run_colors() -> list[str]:
    return [COLORS[name] for name in ("accent", "info", "success", "warning", "danger")]


def cell_text(value: Value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float):
        return text.number(value, 4 if abs(value) < 1 else 2)
    if isinstance(value, int):
        return text.integer(value)
    return value


class CompareDialog(QDialog):
    def __init__(self, runs: Sequence[RunDetails], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runs = [run for run in runs if run.record is not None]
        self.setWindowTitle(self.tr("Compare runs"))
        fit_to_screen(self, 1000, 720)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        top = QHBoxLayout()
        self.choice = QListWidget()
        self.choice.setMaximumWidth(260)
        for index, run in enumerate(self.runs):
            assert run.record is not None
            record = run.record
            loss = text.number(record.final_loss, 3) if record.final_loss is not None else "—"
            item = QListWidgetItem(
                f"{text.short_run(record.config.run_id)} · {record.base_model.model_id} · {loss}"
            )
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if index < PRESELECTED else Qt.CheckState.Unchecked
            )
            self.choice.addItem(item)
        top.addWidget(self.choice)
        self.chart = pg.PlotWidget(
            axisItems={"left": LocaleAxis("left"), "bottom": LocaleAxis("bottom")}
        )
        self.chart.setBackground(COLORS["card"])
        self.chart.setMenuEnabled(False)
        self.chart.hideButtons()
        self.chart.setMinimumHeight(220)
        self.chart.setLabel("bottom", self.tr("Step"), color=COLORS["text_muted"])
        self.chart.addLegend(offset=(-10, 10))
        top.addWidget(self.chart, 1)
        layout.addLayout(top)

        options = QHBoxLayout()
        self.only_differences = QCheckBox(self.tr("Only the settings that differ"))
        self.only_differences.setChecked(True)
        options.addWidget(self.only_differences)
        options.addStretch(1)
        self.note = label("", "Secondary", word_wrap=True)
        options.addWidget(self.note, 2)
        layout.addLayout(options)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table, 1)
        close = QPushButton(self.tr("Close"))
        close.setObjectName("Primary")
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(close)
        layout.addLayout(footer)

        close.clicked.connect(self.accept)
        self.choice.itemChanged.connect(lambda _item: self.refresh())
        self.only_differences.toggled.connect(lambda _on: self.refresh())
        if not self.runs:
            self.note.setText(self.tr("No finished runs to compare yet."))
        self.refresh()

    def chosen(self) -> list[RunDetails]:
        return [
            run
            for index, run in enumerate(self.runs)
            if self.choice.item(index).checkState() == Qt.CheckState.Checked
        ]

    def refresh(self) -> None:
        chosen = self.chosen()
        self._draw_chart(chosen)
        records = [run.record for run in chosen if run.record is not None]
        if not records:
            self.table.clear()
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        comparison = compare_runs(records, only_differences=self.only_differences.isChecked())
        rows: list[tuple[str, CompareRow | None]] = [(self.tr("Results"), None)]
        rows += [("", row) for row in comparison.results]
        rows += [(self.tr("Settings"), None)]
        rows += [("", row) for row in comparison.settings]
        self.table.clear()
        self.table.setColumnCount(1 + len(records))
        self.table.setHorizontalHeaderLabels(
            ["", *[text.short_run(run_id) for run_id in comparison.run_ids]]
        )
        self.table.setRowCount(len(rows))
        bold = QFont()
        bold.setBold(True)
        for index, (section, row) in enumerate(rows):
            if row is None:
                heading = QTableWidgetItem(section)
                heading.setFont(bold)
                self.table.setItem(index, 0, heading)
                continue
            name = QTableWidgetItem(row.name)
            self.table.setItem(index, 0, name)
            for column, value in enumerate(row.values, start=1):
                item = QTableWidgetItem(cell_text(value))
                if row.differs:
                    item.setForeground(QColor(COLORS["accent"]))
                    item.setFont(bold)
                self.table.setItem(index, column, item)
        self.table.resizeColumnsToContents()
        if comparison.same_dataset:
            self.note.setText("")
        else:
            self.note.setText(
                self.tr(
                    "These runs used different dataset versions: compare their validation "
                    "losses with care, or evaluate them on the same eval set."
                )
            )

    def _draw_chart(self, chosen: list[RunDetails]) -> None:
        self.chart.clear()
        colors = run_colors()
        for index, run in enumerate(chosen):
            color = colors[index % len(colors)]
            name = text.short_run(run.history.run_id)
            train = run.history.train_loss
            if train:
                self.chart.plot(
                    [s for s, _ in train],
                    [v for _, v in train],
                    pen=pg.mkPen(color, width=2),
                    name=name,
                )
            validation = run.history.validation_loss
            if validation:
                self.chart.plot(
                    [s for s, _ in validation],
                    [v for _, v in validation],
                    pen=pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine),
                    symbol="o",
                    symbolSize=5,
                    symbolBrush=QColor(color),
                    symbolPen=None,
                )
