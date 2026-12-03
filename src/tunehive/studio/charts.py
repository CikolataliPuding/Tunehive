"""Charts (pyqtgraph, MIT) and the GPU memory panel."""

import math
from collections.abc import Sequence

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QWidget

from tunehive.core.models.vram import MemoryEstimate
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, label

pg.setConfigOptions(antialias=True)  # colors are set per chart, from the active theme


class LocaleAxis(pg.AxisItem):  # type: ignore[misc]
    """Tick labels in the UI's number format ("0,5" in Turkish)."""

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:  # noqa: N802
        decimals = 0 if spacing >= 1 else min(3, max(1, -math.floor(math.log10(spacing))))
        return [text.number(v * scale, decimals) for v in values]


class LossChart(Card):
    """Train loss as a line, validation loss as a dashed line with points."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        header = QHBoxLayout()
        header.addWidget(label(self.tr("Loss"), "CardTitle"))
        header.addStretch(1)
        self.train_legend = label("", "Secondary")
        self.validation_legend = label("", "Secondary")
        header.addWidget(self.train_legend)
        header.addWidget(self.validation_legend)
        self.body.addLayout(header)

        self.plot = pg.PlotWidget(
            axisItems={"left": LocaleAxis("left"), "bottom": LocaleAxis("bottom")}
        )
        self.plot.setMinimumHeight(240)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.showGrid(x=False, y=True, alpha=0.15)
        self.plot.setMouseEnabled(x=False, y=False)
        font = QFont()
        font.setPointSize(8)
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).setTickFont(font)
        self.train = self.plot.plot()
        self.validation = self.plot.plot(symbol="o", symbolSize=6, symbolPen=None)
        self.body.addWidget(self.plot)
        self.apply_colors()

    def apply_colors(self) -> None:
        """Paint with the active theme (also after switching it while Studio runs)."""
        self.train_legend.setText(self._legend(COLORS["accent"], self.tr("Train")))
        self.validation_legend.setText(self._legend(COLORS["info"], self.tr("Validation")))
        self.plot.setBackground(COLORS["card"])
        for axis in ("left", "bottom"):
            item = self.plot.getAxis(axis)
            item.setPen(pg.mkPen(COLORS["border_strong"]))
            item.setTextPen(pg.mkPen(COLORS["text_muted"]))
        self.plot.setLabel("bottom", self.tr("Step"), color=COLORS["text_muted"])
        self.train.setPen(pg.mkPen(COLORS["accent"], width=2))
        self.validation.setPen(pg.mkPen(COLORS["info"], width=2, style=Qt.PenStyle.DashLine))
        self.validation.setSymbolBrush(QColor(COLORS["info"]))

    def set_data(
        self,
        train: Sequence[tuple[int, float]],
        validation: Sequence[tuple[int, float]],
        total_steps: int | None,
    ) -> None:
        self.train.setData([s for s, _ in train], [v for _, v in train])
        self.validation.setData([s for s, _ in validation], [v for _, v in validation])
        if total_steps:
            self.plot.setXRange(0, total_steps, padding=0.02)

    @staticmethod
    def _legend(color: str, name: str) -> str:
        return f'<span style="color:{color}">●</span> {name}'


class MemoryPanel(Card):
    """Estimated GPU memory for the current settings, against what the GPU has."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, padding=14)
        self.body.addWidget(label(self.tr("Estimated GPU memory"), "CardLabel"))
        self.value = label("—", "CardValue")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.verdict = label("", "Secondary", word_wrap=True)
        for widget in (self.value, self.bar, self.verdict):
            self.body.addWidget(widget)
        self._shown: tuple[MemoryEstimate | None, str | None] = (None, None)
        self.set_estimate(None, None)

    def apply_colors(self) -> None:
        self.set_estimate(*self._shown)

    def set_estimate(self, estimate: MemoryEstimate | None, waiting_for: str | None) -> None:
        self._shown = (estimate, waiting_for)
        if estimate is None:
            self.value.setText("—")
            self.bar.setValue(0)
            self.verdict.setText(waiting_for or "")
            return
        total = text.gigabytes(estimate.total_bytes)
        if estimate.available_bytes is None:
            self.value.setText(total)
            self.bar.setValue(0)
            self.verdict.setText(self.tr("No CUDA GPU, so this cannot be checked against a limit."))
            return
        self.value.setText(
            self.tr("%1 of %2")
            .replace("%1", total)
            .replace("%2", text.gigabytes(estimate.available_bytes))
        )
        share = estimate.total_bytes / estimate.available_bytes
        self.bar.setValue(min(1000, int(share * 1000)))
        verdicts = {
            "fits": (COLORS["success"], self.tr("Should fit.")),
            "tight": (COLORS["warning"], self.tr("Tight: it may run out of memory.")),
            "too_large": (
                COLORS["danger"],
                self.tr("Likely too large. Try a smaller batch, a shorter max length or QLoRA."),
            ),
        }
        color, message = verdicts.get(estimate.verdict, (COLORS["text_secondary"], ""))
        self.bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; }}")
        self.verdict.setText(f'<span style="color:{color}">{message}</span>')
