"""Looking at the tokens: how long the examples are, and one example as the model sees it.

The example is tokenized exactly as training does it. Question tokens, answer tokens
(what the model learns) and special tokens are colored differently, and the part that
``max_length`` cuts off is struck through. Dataset text is escaped before it is shown.
"""

import html
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.datasets.formatting import DatasetFormat
from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.datasets.tokens import TokenBrowser, TokenView
from tunehive.core.models.sources import ResolvedModel
from tunehive.studio import text
from tunehive.studio.charts import LocaleAxis
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import fit_to_screen, label

HISTOGRAM_BINS = 30


def length_histogram(
    totals: list[int], bins: int = HISTOGRAM_BINS
) -> tuple[list[float], list[int]]:
    """(left edges, counts) of example lengths, in equal-width bins."""
    if not totals:
        return [], []
    low, high = min(totals), max(totals)
    width = max(1.0, (high - low + 1) / bins)
    counts = [0] * bins
    for value in totals:
        counts[min(bins - 1, int((value - low) / width))] += 1
    return [low + i * width for i in range(bins)], counts


def tokens_html(view: TokenView, max_length: int) -> str:
    """The example as colored token boxes (escaped text, no links)."""
    cut = view.cut_at(max_length)
    parts: list[str] = []
    for position, piece in enumerate(view.pieces):
        shown = html.escape(piece.text).replace("\n", "⏎<br>").replace(" ", "&nbsp;")
        if piece.special:
            color, background = COLORS["info"], COLORS["info_soft"]
        else:
            # Alternating shades show where one token ends and the next begins.
            color = COLORS["accent"] if piece.role == "answer" else COLORS["text_secondary"]
            background = COLORS["hover"] if position % 2 else COLORS["card"]
        style = f"color:{color};background-color:{background};"
        if cut is not None and position >= cut:
            style += f"text-decoration:line-through;color:{COLORS['danger']};"
        weight = "font-weight:600;" if piece.special else ""
        parts.append(f'<span style="{style}{weight}" title="{piece.token_id}">{shown}</span>')
    return (
        '<div style="font-family:Consolas,monospace;font-size:10pt;">' + "".join(parts) + "</div>"
    )


class TokensDialog(QDialog):
    def __init__(
        self,
        path: Path,
        model: ResolvedModel,
        dataset_format: DatasetFormat,
        lengths: LengthStats | None,
        max_length: int,
        parent: QWidget | None = None,
        load: bool = True,
    ) -> None:
        super().__init__(parent)
        self.browser: TokenBrowser | None = None
        self.view: TokenView | None = None
        self.max_length = max_length
        self.setWindowTitle(self.tr("Tokens"))
        fit_to_screen(self, 780, 700)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        self.info = label(self.tr("Loading the tokenizer…"), "Secondary", word_wrap=True)
        layout.addWidget(self.info)

        layout.addWidget(label(self.tr("Example lengths"), "CardTitle"))
        self.histogram = pg.PlotWidget(
            axisItems={"left": LocaleAxis("left"), "bottom": LocaleAxis("bottom")}
        )
        self.histogram.setBackground(COLORS["card"])
        self.histogram.setMinimumHeight(120)
        self.histogram.setMaximumHeight(170)
        self.histogram.setMenuEnabled(False)
        self.histogram.hideButtons()
        self.histogram.setMouseEnabled(x=False, y=False)
        self.histogram.setLabel("bottom", self.tr("Tokens"), color=COLORS["text_muted"])
        layout.addWidget(self.histogram)
        self.lengths_note = label("", "Secondary", word_wrap=True)
        layout.addWidget(self.lengths_note)
        self.show_lengths(lengths)

        header = QHBoxLayout()
        header.addWidget(label(self.tr("Example"), "CardTitle"))
        self.index = QSpinBox()
        self.index.setMinimum(1)
        self.index.setEnabled(False)
        header.addWidget(self.index)
        header.addStretch(1)
        self.counts = label("", "Secondary")
        header.addWidget(self.counts)
        layout.addLayout(header)
        legend = QHBoxLayout()
        for color, title in (
            (COLORS["text_secondary"], self.tr("question")),
            (COLORS["accent"], self.tr("answer (learned)")),
            (COLORS["info"], self.tr("special token")),
            (COLORS["danger"], self.tr("cut off by the max length")),
        ):
            item = label("■ " + title, "Secondary")
            item.setStyleSheet(f"color: {color};")
            legend.addWidget(item)
        legend.addStretch(1)
        layout.addLayout(legend)
        self.tokens = QTextBrowser()
        self.tokens.setOpenLinks(False)
        self.tokens.setOpenExternalLinks(False)
        self.tokens.setStyleSheet(
            f"QTextBrowser {{ background: {COLORS['card']}; border: 1px solid {COLORS['border']}; "
            "border-radius: 6px; padding: 6px; }"
        )
        layout.addWidget(self.tokens, 1)
        close = QPushButton(self.tr("Close"))
        close.setObjectName("Primary")
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(close)
        layout.addLayout(footer)

        close.clicked.connect(self.accept)
        self.index.valueChanged.connect(self._show_index)
        if load:
            run_in_background(
                lambda: TokenBrowser(path, model, dataset_format), self.set_browser, self._failed
            )

    def show_lengths(self, lengths: LengthStats | None) -> None:
        self.histogram.clear()
        if lengths is None or not lengths.count:
            self.lengths_note.setText(self.tr("The examples are not measured yet."))
            return
        edges, counts = length_histogram(list(lengths.totals))
        width = edges[1] - edges[0] if len(edges) > 1 else 1.0
        bars = pg.BarGraphItem(
            x0=edges, height=counts, width=width * 0.9, brush=COLORS["accent"], pen=None
        )
        self.histogram.addItem(bars)
        line = pg.InfiniteLine(
            pos=self.max_length, angle=90, pen=pg.mkPen(COLORS["danger"], width=2)
        )
        self.histogram.addItem(line)
        self.lengths_note.setText(
            self.tr(
                "Median %1 tokens, 95% of the examples under %2, longest %3. The red line is "
                "the max length (%4)."
            )
            .replace("%1", text.integer(lengths.percentile(0.5)))
            .replace("%2", text.integer(lengths.percentile(0.95)))
            .replace("%3", text.integer(lengths.totals[-1]))
            .replace("%4", text.integer(self.max_length))
        )

    def set_browser(self, browser: TokenBrowser) -> None:
        self.browser = browser
        count = len(browser.examples)
        self.index.setMaximum(max(1, count))
        self.index.setEnabled(count > 0)
        self._show_index(self.index.value())

    def _show_index(self, number: int) -> None:
        if self.browser is None or not self.browser.examples:
            return
        view = self.browser.view(number - 1)
        self.view = view
        info = view.tokenizer
        details = [
            info.name,
            self.tr("%1 tokens in its vocabulary").replace("%1", text.integer(info.vocab_size)),
            self.tr("chat template") if info.has_chat_template else self.tr("no chat template"),
        ]
        if info.eos_token:
            details.append(self.tr("end of text: %1").replace("%1", info.eos_token))
        if info.pad_is_eos:
            details.append(self.tr("padding uses the end-of-text token"))
        self.info.setText(" · ".join(details))
        counts = (
            self.tr("%1 tokens: %2 question, %3 answer")
            .replace("%1", text.integer(view.total_tokens))
            .replace("%2", text.integer(view.prompt_tokens))
            .replace("%3", text.integer(view.total_tokens - view.prompt_tokens))
        )
        if view.cut_at(self.max_length) is not None:
            counts += " · " + self.tr("cut at %1").replace("%1", text.integer(self.max_length))
        self.counts.setText(counts)
        page = tokens_html(view, self.max_length)
        if not view.shown_all:
            page += "<p>" + html.escape(self.tr("(the rest of this long example is not shown)"))
        self.tokens.setHtml(page)

    def _failed(self, exc: Exception) -> None:
        self.info.setObjectName("ErrorText")
        self.info.setText(text.exception_message(exc))
