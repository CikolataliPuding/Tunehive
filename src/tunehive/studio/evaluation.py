"""The evaluation step: score a finished run against an eval set, then make it a version.

Answers are compared question by question with the previous version (or the base
model), because regressions are what the publish decision is based on. An assistant
with documents can also be evaluated without any run: a base model answering only
from the documents, compared with the same model without them. That evaluation can
become a version too, so an organization has a working assistant on day one.
"""

import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidgetItem,
    QWidget,
)
from shiboken6 import isValid

from tunehive.core.assistants.project import RunSummary
from tunehive.core.assistants.versions import VersionRecord, latest_trained_version
from tunehive.core.evaluation.evalset import SCORED_CHECKS, EvalSet, load_eval_set
from tunehive.core.evaluation.report import EvalReport, ItemResult, VariantResult
from tunehive.studio import text
from tunehive.studio.advice import advice_color, advice_message
from tunehive.studio.data import DOCUMENTS_ONLY, EvaluationDetails
from tunehive.studio.pages import (
    fit_badge_column,
    fit_height,
    make_table,
    page_header,
    page_layout,
    section_layout,
    set_badge,
)
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, EmptyState, InfoCard, colored, dot, label, set_rich

_CELL_LIMIT = 120
_CHANGE_ORDER = {"regressed": 0, "improved": 1, "unchanged": 2}
# Variants in the order they are shown: before → after.
_VARIANT_ORDER = ("base", "previous", "candidate")


def _short(value: str) -> str:
    flat = " ".join(value.split())
    return flat if len(flat) <= _CELL_LIMIT else flat[: _CELL_LIMIT - 1] + "…"


def _percent(value: float) -> str:
    return text.integer(round(value * 100)) + "%"


class AnswerCard(Card):
    """One variant's answer to the selected question, with its check result."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, padding=14)
        self.title = label("", "CardLabel")
        self.result = label("", "Secondary")
        self.answer = label("", word_wrap=True)
        self.answer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.answer.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        for widget in (self.title, self.result, self.answer):
            self.body.addWidget(widget)
        self.body.addStretch(1)


class EvaluationPage(QWidget):
    run_selected = Signal(str)
    evaluate_requested = Signal(str, object)
    """Run ID and the eval set's ``Path``."""
    evaluate_documents_requested = Signal(str, object)
    """A base model (Hugging Face ID or folder) and the eval set's ``Path``."""
    cancel_requested = Signal()
    create_version_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.eval_set_path: Path | None = None
        self.eval_set: EvalSet | None = None
        self.details: EvaluationDetails | None = None
        self.latest_version_id: str | None = None
        self.busy = False
        self._busy_since = 0.0
        self._items: list[ItemResult] = []
        self._shown: list[ItemResult] = []

        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Evaluation"),
            self.tr("Score a finished run on your own test questions and see what regressed."),
        )
        layout.addLayout(header)

        # --- setup ----------------------------------------------------------------------
        self.no_runs = EmptyState(
            self.tr("No finished runs yet"),
            self.tr(
                "Train a run first; it can be evaluated once it has finished. Or add "
                "documents to the assistant to answer from them without training."
            ),
        )
        layout.addWidget(self.no_runs)

        self.setup = Card()
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(10)
        self.runs = QComboBox()
        # Run descriptions are long: don't let the longest one widen the page.
        self.runs.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.runs.setMinimumContentsLength(24)
        eval_row = QHBoxLayout()
        self.eval_path = label(self.tr("No file chosen"), "Secondary")
        self.choose = QPushButton(self.tr("Choose file…"))
        eval_row.addWidget(self.eval_path, 1)
        eval_row.addWidget(self.choose)
        self.base_model = QLineEdit()
        self.base_model.setPlaceholderText(
            self.tr("A chat model: Hugging Face ID, for example Qwen/Qwen2.5-1.5B-Instruct")
        )
        self.base_model.setToolTip(
            self.tr("A Hugging Face model ID or a model folder on this computer")
        )
        self.form = form
        form.addRow(self.tr("Run"), self.runs)
        form.addRow(self.tr("Base model"), self.base_model)
        form.addRow(self.tr("Eval set"), eval_row)
        form.setRowVisible(self.base_model, False)
        self.setup.body.addLayout(form)
        self.eval_info = label("", "Secondary", word_wrap=True)
        self.eval_info.hide()
        self.setup.body.addWidget(self.eval_info)
        self.compare_note = label("", "Muted", word_wrap=True)
        self.setup.body.addWidget(self.compare_note)

        actions = QHBoxLayout()
        self.status = label("", "Secondary", word_wrap=True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # no per-question progress yet: just show it's working
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        self.evaluate = QPushButton(self.tr("Evaluate"))
        self.evaluate.setObjectName("Primary")
        self.cancel = QPushButton(self.tr("Cancel"))
        self.cancel.setObjectName("Danger")
        self.cancel.hide()
        actions.addWidget(self.status, 1)
        actions.addWidget(self.progress)
        actions.addWidget(self.evaluate)
        actions.addWidget(self.cancel)
        self.setup.body.addLayout(actions)
        layout.addWidget(self.setup)

        # --- results --------------------------------------------------------------------
        self.results = QWidget()
        results = section_layout(self.results)
        self.banners = QWidget()
        self.banner_layout = section_layout(self.banners)
        self.banner_layout.setSpacing(4)
        results.addWidget(self.banners)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.improved = InfoCard(self.tr("Improved"))
        self.regressed = InfoCard(self.tr("Regressed"))
        self.unchanged = InfoCard(self.tr("Unchanged"))
        self.pass_rate = InfoCard(self.tr("Pass rate"))
        self.scores = InfoCard(self.tr("Mean score"))
        for card in (self.improved, self.regressed, self.unchanged, self.pass_rate, self.scores):
            card.detail.setWordWrap(True)  # five cards share the row: wrap, don't widen
            cards.addWidget(card)
        results.addLayout(cards)

        questions = Card()
        title_row = QHBoxLayout()
        title_row.addWidget(label(self.tr("Questions"), "CardTitle"), 1)
        self.filter = QComboBox()
        title_row.addWidget(self.filter)
        questions.body.addLayout(title_row)
        self.table = make_table(
            [
                self.tr("ID"),
                self.tr("Check"),
                self.tr("Question"),
                self.tr("Change"),
                self.tr("Before"),
                self.tr("After"),
            ],
            stretch=2,
        )
        self.table.setToolTip(self.tr("Select a question to compare the answers"))
        questions.body.addWidget(self.table)
        results.addWidget(questions)

        self.detail = Card()
        self.detail_title = label("", "CardTitle")
        self.detail.body.addWidget(self.detail_title)
        self.question = label("", word_wrap=True)
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.body.addWidget(self.question)
        self.reference_title = label(self.tr("Expected answer"), "CardLabel")
        self.reference = label("", "Secondary", word_wrap=True)
        self.reference.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.body.addWidget(self.reference_title)
        self.detail.body.addWidget(self.reference)
        answers = QHBoxLayout()
        answers.setSpacing(12)
        self.answers = {variant: AnswerCard() for variant in _VARIANT_ORDER}
        for answer_card in self.answers.values():
            answers.addWidget(answer_card, 1)
        self.detail.body.addLayout(answers)
        results.addWidget(self.detail)

        footer = QHBoxLayout()
        self.version_note = label("", "Secondary", word_wrap=True)
        self.create_version = QPushButton()
        self.create_version.setObjectName("Primary")
        footer.addWidget(self.version_note, 1)
        footer.addWidget(self.create_version)
        results.addLayout(footer)
        layout.addWidget(self.results)
        layout.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        self.runs.currentIndexChanged.connect(self._on_run_changed)
        self.choose.clicked.connect(self._ask_eval_set)
        self.base_model.textChanged.connect(self._update_actions)
        self.evaluate.clicked.connect(self._on_evaluate)
        self.cancel.clicked.connect(self._on_cancel)
        self.filter.currentIndexChanged.connect(self._fill_table)
        self.table.itemSelectionChanged.connect(self._on_question_selected)
        self.create_version.clicked.connect(self._on_create_version)
        self.set_runs([], [])

    # --- runs and eval set --------------------------------------------------------------

    def set_runs(
        self,
        runs: Sequence[RunSummary],
        versions: Sequence[VersionRecord],
        has_documents: bool = False,
    ) -> None:
        """Offer the finished runs (newest first) and, for an assistant with documents,
        the base model without training; keeps the selection if it still exists."""
        versioned = {v.run_id: v.version_id for v in versions}
        compared = latest_trained_version(list(versions))
        self.latest_version_id = compared.version_id if compared else None
        self._suggest_base_model(runs, versions)
        selected = self.current_run_id()
        self.runs.blockSignals(True)
        self.runs.clear()
        for run in runs:
            if run.status == "finished":
                self.runs.addItem(self._run_label(run, versioned.get(run.run_id)), run.run_id)
        if has_documents:
            self.runs.addItem(
                self.tr("No training: a base model with the documents"), DOCUMENTS_ONLY
            )
        index = self.runs.findData(selected) if selected else -1
        if index < 0:
            index = 0 if self.runs.count() else -1
        self.runs.setCurrentIndex(index)
        self.runs.blockSignals(False)

        has_runs = self.runs.count() > 0
        self.no_runs.setVisible(not has_runs)
        self.setup.setVisible(has_runs)
        self._update_compare_note()
        self._update_actions()
        if not has_runs:
            self.details = None
            self.results.hide()
        elif self.current_run_id() != selected or self.details is None:
            self._on_run_changed()

    def _run_label(self, run: RunSummary, version_id: str | None) -> str:
        parts = [text.short_run(run.run_id)]
        if run.started_at is not None:
            parts.append(text.relative_time(run.started_at))
        parts.append(run.base_model)
        if run.final_loss is not None:
            parts.append(self.tr("loss %1").replace("%1", text.number(run.final_loss)))
        if version_id is not None:
            parts.append(version_id)
        return " · ".join(parts)

    def current_run_id(self) -> str | None:
        """The selected run's ID, or ``DOCUMENTS_ONLY`` for the base model with documents."""
        data = self.runs.currentData()
        return data if isinstance(data, str) else None

    @property
    def documents_only(self) -> bool:
        return self.current_run_id() == DOCUMENTS_ONLY

    def _suggest_base_model(
        self, runs: Sequence[RunSummary], versions: Sequence[VersionRecord]
    ) -> None:
        """Pre-fill the base model with the one last used, unless the user typed one."""
        if self.base_model.text().strip():
            return
        documents = [v for v in versions if v.kind == "documents"]
        if documents:
            self.base_model.setText(documents[-1].base_model.model_id)
        elif runs and not runs[0].base_model.startswith("local/"):
            self.base_model.setText(runs[0].base_model)

    def select_run(self, run_id: str) -> None:
        index = self.runs.findData(run_id)
        if index >= 0 and index != self.runs.currentIndex():
            self.runs.setCurrentIndex(index)

    def _on_run_changed(self) -> None:
        self.details = None
        self.results.hide()
        self.form.setRowVisible(self.base_model, self.documents_only)
        self._update_compare_note()
        self._update_actions()
        run_id = self.current_run_id()
        if run_id is not None:
            self.run_selected.emit(run_id)

    def _ask_eval_set(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Choose an eval set"), "", self.tr("JSON Lines (*.jsonl);;All files (*)")
        )
        if path:
            self.set_eval_set(Path(path))

    def set_eval_set(self, path: Path) -> None:
        """Check the eval set in the background and show what it holds."""
        self.eval_set_path = path
        self.eval_set = None
        self.eval_path.setText(f"{path.parent.name}/{path.name}" if path.parent.name else path.name)
        self.eval_path.setToolTip(str(path))
        self._set_info(self.tr("Checking the eval set…"), error=False)
        self._update_actions()

        def checked(eval_set: EvalSet) -> None:
            if isValid(self.eval_info):  # the page may be gone (Studio closed meanwhile)
                self._on_eval_set(path, eval_set)

        def failed(exc: Exception) -> None:
            if isValid(self.eval_info):
                self._on_eval_set_error(path, exc)

        run_in_background(lambda: load_eval_set(path), checked, failed)

    def _on_eval_set(self, path: Path, eval_set: EvalSet) -> None:
        if path != self.eval_set_path:
            return
        self.eval_set = eval_set
        counts = Counter(item.check for item in eval_set.items)
        checks = ", ".join(
            f"{text.check_name(check)} {text.integer(count)}"
            for check, count in counts.most_common()
        )
        self._set_info(
            self.tr("%1 questions · %2")
            .replace("%1", text.integer(len(eval_set.items)))
            .replace("%2", checks),
            error=False,
        )
        self._update_actions()

    def _on_eval_set_error(self, path: Path, exc: Exception) -> None:
        if path != self.eval_set_path:
            return
        self._set_info(text.exception_message(exc), error=True)
        self._update_actions()

    def _set_info(self, message: str, error: bool) -> None:
        self.eval_info.setObjectName("ErrorText" if error else "Secondary")
        self.eval_info.setStyleSheet("")  # re-apply the stylesheet for the new object name
        self.eval_info.setText(message)
        self.eval_info.setVisible(bool(message))

    def _update_compare_note(self) -> None:
        if self.documents_only:
            note = self.tr(
                "No training needed: the base model answers only from the assistant's "
                "documents. Its answers with and without the documents are compared question "
                "by question."
            )
        elif self.latest_version_id is not None:
            note = self.tr(
                "Answers from the base model, %1 and the selected run are generated and "
                "compared question by question."
            ).replace("%1", self.latest_version_id)
        else:
            note = self.tr(
                "There is no version yet, so the selected run is compared with the base model."
            )
        self.compare_note.setText(note)

    # --- running --------------------------------------------------------------------------

    def _update_actions(self) -> None:
        ready = (
            not self.busy
            and self.current_run_id() is not None
            and self.eval_set is not None
            and (not self.documents_only or bool(self.base_model.text().strip()))
        )
        self.evaluate.setEnabled(ready)
        self.evaluate.setText(
            self.tr("Evaluate again")
            if self.details is not None and self.details.report is not None
            else self.tr("Evaluate")
        )
        self.runs.setEnabled(not self.busy)
        self.choose.setEnabled(not self.busy)
        self.base_model.setEnabled(not self.busy)

    def _on_evaluate(self) -> None:
        run_id = self.current_run_id()
        if run_id is None or self.eval_set_path is None:
            return
        if run_id == DOCUMENTS_ONLY:
            model = self.base_model.text().strip()
            if model:
                self.evaluate_documents_requested.emit(model, self.eval_set_path)
        else:
            self.evaluate_requested.emit(run_id, self.eval_set_path)

    def _on_cancel(self) -> None:
        self.cancel.setEnabled(False)
        self.cancel.setText(self.tr("Cancelling…"))
        self.cancel_requested.emit()

    def set_busy(self, busy: bool) -> None:
        """Show that an evaluation is running (or no longer is)."""
        self.busy = busy
        self.progress.setVisible(busy)
        self.cancel.setVisible(busy)
        self.cancel.setEnabled(True)
        self.cancel.setText(self.tr("Cancel"))
        self.evaluate.setVisible(not busy)
        if busy:
            self._busy_since = time.monotonic()
            self._tick()
            self._timer.start()
        else:
            self._timer.stop()
            self.status.setText("")
        self._update_actions()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._busy_since
        self.status.setText(
            self.tr("Generating and scoring answers… %1").replace("%1", text.duration(elapsed))
        )

    def show_status(self, message: str, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        set_rich(self.status, colored(color, message))

    # --- results --------------------------------------------------------------------------

    def show_details(self, details: EvaluationDetails) -> None:
        if details.run_id != self.current_run_id():
            return  # the user picked another run meanwhile
        self.details = details
        self._update_actions()
        report = details.report
        if report is None:
            self.results.hide()
            return
        self._show_banners(details, report)
        self._show_summary(report)
        self._items = sorted(report.items, key=lambda i: _CHANGE_ORDER[i.change])
        summary = report.summary
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem(
            self.tr("All (%1)").replace("%1", text.integer(len(report.items))), "all"
        )
        for change, count in (
            ("regressed", summary.regressed),
            ("improved", summary.improved),
            ("unchanged", summary.unchanged),
        ):
            if count:
                self.filter.addItem(f"{text.change_name(change)} ({text.integer(count)})", change)
        self.filter.setCurrentIndex(0)
        self.filter.blockSignals(False)
        self._fill_table()
        self._show_version_footer(details, report)
        self.results.show()

    def _show_banners(self, details: EvaluationDetails, report: EvalReport) -> None:
        while self.banner_layout.count():
            item = self.banner_layout.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        messages: list[tuple[str, str]] = []
        if details.version_id is not None:
            messages.append(
                (
                    COLORS["success"],
                    self.tr("This evaluation is version %1.").replace("%1", details.version_id)
                    if details.documents_only
                    else self.tr("This run is version %1.").replace("%1", details.version_id),
                )
            )
        if details.outdated and details.knowledge_changed:
            messages.append(
                (
                    COLORS["warning"],
                    self.tr(
                        "The documents changed after this evaluation. Evaluate again before "
                        "creating a version."
                    ),
                )
            )
        elif details.outdated:
            messages.append(
                (
                    COLORS["warning"],
                    self.tr(
                        "This evaluation was compared with %1, but the latest version is now "
                        "%2. Evaluate again before creating a version."
                    )
                    .replace("%1", report.previous_version_id or self.tr("the base model"))
                    .replace("%2", details.latest_version_id or "—"),
                )
            )
        if report.base_model is not None:
            messages.append(
                (
                    COLORS["text_secondary"],
                    self.tr("Base model %1, no training · answers only from the documents").replace(
                        "%1", report.base_model.model_id
                    ),
                )
            )
        if report.training_overlap:
            messages.append(
                (
                    COLORS["warning"],
                    self.tr(
                        "%1 eval questions also appear in the training data, so their scores "
                        "are too optimistic."
                    ).replace("%1", text.integer(report.training_overlap)),
                )
            )
        messages += [(advice_color(a), advice_message(a)) for a in details.advice]
        messages.append(
            (
                COLORS["text_secondary"],
                self.tr(
                    "%1 questions from %2, compared with %3 · evaluated %4 · "
                    "up to %5 new tokens per answer"
                )
                .replace("%1", text.integer(len(report.items)))
                .replace("%2", report.eval_set_name)
                .replace("%3", self.reference_name(report))
                .replace("%4", text.relative_time(report.created_at))
                .replace("%5", text.integer(report.generation.max_new_tokens)),
            )
        )
        for color, message in messages:
            banner = label(dot(color, message), "Secondary", True, rich=True)
            self.banner_layout.addWidget(banner)

    def _show_summary(self, report: EvalReport) -> None:
        summary = report.summary
        self.improved.set(text.integer(summary.improved))
        self.regressed.set(text.integer(summary.regressed))
        self.unchanged.set(text.integer(summary.unchanged))
        before_key = "previous" if summary.compared_with == "previous" else "base"
        before = summary.variants.get(before_key)
        after = summary.variants.get("candidate")
        if after is not None and after.pass_rate is not None:
            start = _percent(before.pass_rate) if before and before.pass_rate is not None else "—"
            self.pass_rate.set(
                f"{start} → {_percent(after.pass_rate)}",
                self.tr("of pass/fail checks"),
            )
            self.pass_rate.show()
        else:
            self.pass_rate.hide()
        if after is not None and after.mean_scores:
            lines = []
            for check, score in after.mean_scores.items():
                old = before.mean_scores.get(check) if before else None
                start = text.number(old) if old is not None else "—"
                lines.append(f"{text.check_name(check)} {start} → {text.number(score)}")
            self.scores.set(lines[0], " · ".join(lines[1:]))
            self.scores.show()
        else:
            self.scores.hide()

    def _fill_table(self) -> None:
        wanted = self.filter.currentData()
        self._shown = [i for i in self._items if wanted in (None, "all", i.change)]
        report = self.details.report if self.details else None
        before_key = (
            "previous"
            if report is not None and report.summary.compared_with == "previous"
            else "base"
        )
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(self._shown))
        for row, item in enumerate(self._shown):
            prompt = QTableWidgetItem(_short(item.prompt))
            prompt.setToolTip(item.prompt)
            cells = {
                0: QTableWidgetItem(item.item_id),
                1: QTableWidgetItem(text.check_name(item.check)),
                2: prompt,
                4: QTableWidgetItem(self._result_text(item, item.results.get(before_key))),
                5: QTableWidgetItem(self._result_text(item, item.results.get("candidate"))),
            }
            for column, cell in cells.items():
                self.table.setItem(row, column, cell)
            set_badge(self.table, row, 3, text.change_name(item.change), item.change)
        fit_badge_column(self.table, 3)
        fit_height(self.table)
        self.table.blockSignals(False)
        if self._shown:
            self.table.selectRow(0)
            self._on_question_selected()
        self.detail.setVisible(bool(self._shown))

    def _result_text(self, item: ItemResult, result: VariantResult | None) -> str:
        if result is None:
            return "—"
        if item.check in SCORED_CHECKS:
            return text.number(result.score)
        return self.tr("pass") if result.passed else self.tr("fail")

    def _on_question_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.details is None or self.details.report is None:
            return
        item = self._shown[rows[0].row()]
        report = self.details.report
        self.detail_title.setText(
            self.tr("Question %1 · %2")
            .replace("%1", item.item_id)
            .replace("%2", text.check_name(item.check))
        )
        self.question.setText(item.prompt)
        self.reference_title.setVisible(bool(item.reference))
        self.reference.setVisible(bool(item.reference))
        self.reference.setText(item.reference)
        documents_only = report.base_model is not None
        titles = {
            "base": self.tr("Without the documents") if documents_only else self.tr("Base model"),
            "previous": report.previous_version_id or self.tr("Previous version"),
            "candidate": self.tr("With the documents") if documents_only else self.tr("This run"),
        }
        for variant, card in self.answers.items():
            result = item.results.get(variant)
            card.setVisible(result is not None)
            if result is None:
                continue
            card.title.setText(titles[variant])
            if item.check in SCORED_CHECKS:
                card.result.setText(self.tr("Score %1").replace("%1", text.number(result.score)))
            else:
                passed = bool(result.passed)
                color = COLORS["success"] if passed else COLORS["danger"]
                verdict = self.tr("Passed") if passed else self.tr("Failed")
                set_rich(card.result, colored(color, verdict))
            card.answer.setText(result.answer.strip() or self.tr("(empty answer)"))

    def _show_version_footer(self, details: EvaluationDetails, report: EvalReport) -> None:
        self.create_version.setText(
            self.tr("Create version %1").replace("%1", details.next_version_id)
        )
        self.create_version.setVisible(details.version_id is None)
        self.create_version.setEnabled(details.can_create_version and not self.busy)
        regressed = report.summary.regressed
        if details.version_id is not None:
            note = ""
        elif details.outdated and details.knowledge_changed:
            note = self.tr("Evaluate again with the current documents.")
        elif details.outdated:
            note = self.tr("Evaluate again to compare with the latest version.")
        elif regressed:
            note = self.tr(
                "%1 questions regressed. Check their answers before creating the version."
            ).replace("%1", text.integer(regressed))
        else:
            note = self.tr("No regressions compared with %1.").replace(
                "%1", self.reference_name(report)
            )
        self.version_note.setText(note)

    def _on_create_version(self) -> None:
        if self.details is not None and self.details.can_create_version:
            self.create_version_requested.emit(self.details.run_id)

    def reference_name(self, report: EvalReport) -> str:
        """What the run was compared with: a version ID or 'the base model'."""
        if report.base_model is not None:
            return self.tr("the base model without the documents")
        return report.previous_version_id or self.tr("the base model")
