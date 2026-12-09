"""Try a finished run: ask your own questions, see the base model's and the trained
model's answers side by side. Answers stay on this computer, in the run's folder."""

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.trying import MAX_QUESTIONS, TryJob, TryProcess, TryResult
from tunehive.studio import text
from tunehive.studio.tasks import run_in_background
from tunehive.studio.widgets import Card, fit_to_screen, label


class TryDialog(QDialog):
    def __init__(self, run_dir: Path, run_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.run_dir = run_dir
        self.process: TryProcess | None = None
        self._started = 0.0
        self.setWindowTitle(self.tr("Try run %1").replace("%1", text.short_run(run_id)))
        fit_to_screen(self, 900, 700)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(
            label(
                self.tr(
                    "Ask your own questions, one per line. The base model and the trained "
                    "model answer the same way evaluation does (greedy decoding), so you see "
                    "what training changed. Answers stay on this computer."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        self.questions = QPlainTextEdit()
        self.questions.setPlaceholderText(self.tr("One question per line"))
        self.questions.setMaximumHeight(110)
        layout.addWidget(self.questions)
        controls = QHBoxLayout()
        controls.addWidget(label(self.tr("Max new tokens"), "Secondary"))
        self.max_new_tokens = QSpinBox()
        self.max_new_tokens.setRange(16, 2048)
        self.max_new_tokens.setSingleStep(64)
        self.max_new_tokens.setValue(256)
        controls.addWidget(self.max_new_tokens)
        controls.addStretch(1)
        self.status = label("", "Secondary", word_wrap=True)
        controls.addWidget(self.status, 2)
        self.cancel_button = QPushButton(self.tr("Stop"))
        self.cancel_button.hide()
        self.generate = QPushButton(self.tr("Answer"))
        self.generate.setObjectName("Primary")
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.generate)
        layout.addLayout(controls)

        self.results = QWidget()
        self.results_layout = QVBoxLayout(self.results)
        self.results_layout.setContentsMargins(0, 0, 0, 0)
        self.results_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.results)
        layout.addWidget(scroll, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self.generate.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self._cancel)

    def asked(self) -> list[str]:
        lines = [line.strip() for line in self.questions.toPlainText().splitlines()]
        return [line for line in lines if line][:MAX_QUESTIONS]

    def start(self) -> None:
        questions = self.asked()
        if not questions:
            self.status.setText(self.tr("Write at least one question."))
            return
        job = TryJob(
            run_dir=self.run_dir,
            questions=questions,
            settings=GenerationSettings(max_new_tokens=self.max_new_tokens.value()),
        )
        process = TryProcess(job)
        self.process = process
        self.generate.setEnabled(False)
        self.cancel_button.show()
        self._started = time.monotonic()
        self._tick()
        self._timer.start()
        run_in_background(process.run, self._done, self._failed)

    def _tick(self) -> None:
        self.status.setText(
            self.tr("Loading the model and answering… %1").replace(
                "%1", text.duration(time.monotonic() - self._started)
            )
        )

    def _finish(self) -> None:
        self._timer.stop()
        self.process = None
        self.generate.setEnabled(True)
        self.cancel_button.hide()

    def _done(self, result: TryResult | None) -> None:
        self._finish()
        if result is None:
            self.status.setText(self.tr("Stopped."))
            return
        self.status.setText(
            self.tr("Answered in %1.").replace(
                "%1", text.duration(time.monotonic() - self._started)
            )
        )
        self.show_result(result)

    def _failed(self, exc: Exception) -> None:
        self._finish()
        self.status.setText(text.exception_message(exc))

    def _cancel(self) -> None:
        if self.process is not None:
            self.process.cancel()
            self.status.setText(self.tr("Stopping…"))

    def show_result(self, result: TryResult) -> None:
        while self.results_layout.count() > 1:
            item = self.results_layout.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        for index, answer in enumerate(result.answers):
            card = Card()
            question = label(answer.question, "CardTitle", word_wrap=True)
            question.setTextFormat(Qt.TextFormat.PlainText)  # never read as HTML
            card.body.addWidget(question)
            grid = QGridLayout()
            grid.setHorizontalSpacing(16)
            grid.addWidget(label(self.tr("Base model"), "CardLabel"), 0, 0)
            grid.addWidget(label(self.tr("Trained"), "CardLabel"), 0, 1)
            for column, body in enumerate((answer.base, answer.trained)):
                shown = label(body.strip() or "—", word_wrap=True)
                shown.setTextFormat(Qt.TextFormat.PlainText)
                shown.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                grid.addWidget(shown, 1, column)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            card.body.addLayout(grid)
            self.results_layout.insertWidget(index, card)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt)
        self._cancel()
        super().closeEvent(event)
