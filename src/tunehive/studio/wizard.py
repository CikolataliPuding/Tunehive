"""The new-run workflow: dataset, model and settings steps, and the training view."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.advice import AdviceAction
from tunehive.core.advice.training import run_advice
from tunehive.core.datasets.preview import DatasetPreview, preview_dataset
from tunehive.core.datasets.sources import DatasetRef
from tunehive.core.errors import TunehiveError
from tunehive.core.models.catalog import SUGGESTED_MODELS, ModelInfo, inspect_model
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef
from tunehive.core.ssh.client import ServerCheck
from tunehive.core.ssh.protocol import ModelStatus
from tunehive.core.templates import TaskTemplate
from tunehive.core.training.history import RunHistory
from tunehive.core.training.presets import PRESETS
from tunehive.protocol.jobs import WorkerInfo
from tunehive.studio import text
from tunehive.studio.advanced import AdvancedPanel
from tunehive.studio.advice import AdviceList
from tunehive.studio.charts import LossChart, MemoryPanel
from tunehive.studio.draft import RunDraft, ssh_host, ssh_target
from tunehive.studio.pages import fit_height, make_table, page_header, page_layout
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, InfoCard, dot, label, set_rich

_CELL_LIMIT = 160


def _short(value: Any) -> str:
    flat = " ".join(str(value).split())
    return flat if len(flat) <= _CELL_LIMIT else flat[: _CELL_LIMIT - 1] + "…"


FIXABLE_KEYS = frozenset(
    {
        "dataset.missing_column",
        "dataset.wrong_type",
        "dataset.messages_invalid",
        "dataset.no_assistant_reply",
    }
)
"""Dataset errors a person can fix row by row in the editor."""


class DatasetStep(QWidget):
    continue_requested = Signal()
    edit_requested = Signal(object)
    """The dataset ``Path`` to review and fix."""
    analyze_requested = Signal(object)
    """The dataset ``Path`` to analyze."""
    privacy_requested = Signal(object)
    """The dataset ``Path`` to check for personal data."""
    changed = Signal()
    fetch_requested = Signal(object)
    """A :class:`~tunehive.core.datasets.sources.DatasetRef` the user chose to download."""

    def __init__(self, draft: RunDraft, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.draft = draft
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Dataset"),
            self.tr(
                "A JSONL, CSV or Parquet file in instruction format or chat (messages) "
                "format, or a dataset from Hugging Face."
            ),
        )
        layout.addLayout(header)

        file_card = Card()
        row = QHBoxLayout()
        self.path = label(self.tr("No file chosen"), "Secondary")
        self.path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choose = QPushButton(self.tr("Choose file…"))
        self.from_hub = QPushButton(self.tr("From Hugging Face…"))
        row.addWidget(self.path, 1)
        row.addWidget(self.from_hub)
        row.addWidget(self.choose)
        file_card.body.addLayout(row)
        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        file_card.body.addWidget(self.status)
        layout.addWidget(file_card)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.rows = InfoCard(self.tr("Rows"))
        self.format = InfoCard(self.tr("Format"))
        self.split = InfoCard(self.tr("Training / validation"))
        for card in (self.rows, self.format, self.split):
            cards.addWidget(card)
        self.summary = QWidget()
        self.summary.setLayout(cards)
        layout.addWidget(self.summary)

        self.sample_card = Card()
        self.sample_card.body.addWidget(label(self.tr("First rows"), "CardTitle"))
        self.sample = make_table([""], stretch=0)
        self.sample_card.body.addWidget(self.sample)
        layout.addWidget(self.sample_card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.review = QPushButton(self.tr("Review and fix…"))
        self.review.setToolTip(
            self.tr("See every row, find likely problems, fix them and save a new file.")
        )
        self.review.hide()
        self.analyze = QPushButton(self.tr("Analyze…"))
        self.analyze.setToolTip(
            self.tr("Columns, repeated and empty rows, lengths, languages, labels and topics.")
        )
        self.analyze.hide()
        self.privacy = QPushButton(self.tr("Personal data…"))
        self.privacy.setToolTip(
            self.tr("Find e-mail addresses, phone numbers, ID numbers and more, and mask them.")
        )
        self.privacy.hide()
        footer.addWidget(self.analyze)
        footer.addWidget(self.privacy)
        footer.addWidget(self.review)
        self.next = QPushButton(self.tr("Continue to model"))
        self.next.setObjectName("Primary")
        footer.addWidget(self.next)
        layout.addLayout(footer)
        layout.addStretch(1)

        self.choose.clicked.connect(self._ask_file)
        self.from_hub.clicked.connect(self._ask_hub_dataset)
        self.next.clicked.connect(self.continue_requested)
        self.analyze.clicked.connect(
            lambda: self.analyze_requested.emit(self.last_path) if self.last_path else None
        )
        self.review.clicked.connect(
            lambda: self.edit_requested.emit(self.last_path) if self.last_path else None
        )
        self.privacy.clicked.connect(
            lambda: self.privacy_requested.emit(self.last_path) if self.last_path else None
        )
        self.last_path: Path | None = None
        self._show(None)

    def _ask_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Choose a dataset"),
            "",
            self.tr("Datasets (*.jsonl *.csv *.parquet);;All files (*)"),
        )
        if path:
            self.load(Path(path))

    def _ask_hub_dataset(self) -> None:
        dialog = HubDatasetDialog(self)
        if dialog.exec() and dialog.ref is not None:
            self.fetch_requested.emit(dialog.ref)

    def show_fetching(self, ref: DatasetRef) -> None:
        self.path.setText(ref.ref)
        self.path.setToolTip("")
        self._set_status(
            self.tr("Downloading %1 from Hugging Face…").replace("%1", ref.ref), error=False
        )
        self.from_hub.setEnabled(False)
        self.choose.setEnabled(False)

    def fetch_failed(self, exc: Exception) -> None:
        self.from_hub.setEnabled(True)
        self.choose.setEnabled(True)
        self._on_error(exc)

    def fetched(self, path: Path) -> None:
        self.from_hub.setEnabled(True)
        self.choose.setEnabled(True)
        self.load(path)

    def load(self, path: Path) -> None:
        self.last_path = path
        self.review.show()
        self.analyze.show()
        self.privacy.show()
        self.path.setText(f"{path.parent.name}/{path.name}" if path.parent.name else path.name)
        self.path.setToolTip(str(path))
        self._set_status(self.tr("Checking the dataset…"), error=False)
        run_in_background(
            lambda: preview_dataset(path),
            lambda preview: self._on_preview(path, preview),
            self._on_error,
        )

    def _on_preview(self, path: Path, preview: DatasetPreview) -> None:
        self.draft.dataset_path = path
        self.draft.preview = preview
        self._set_status("", error=False)
        self._show(preview)
        self.changed.emit()

    def _on_error(self, exc: Exception) -> None:
        self.draft.dataset_path = None
        self.draft.preview = None
        self._show(None)
        message = text.exception_message(exc)
        fixable = isinstance(exc, TunehiveError) and exc.key in FIXABLE_KEYS
        if fixable and self.last_path is not None:
            message += " " + self.tr("Use Review and fix to correct these rows.")
        self._set_status(message, error=True)
        self.changed.emit()

    def _set_status(self, message: str, error: bool) -> None:
        self.status.setObjectName("ErrorText" if error else "Secondary")
        self.status.setStyleSheet("")  # re-apply the stylesheet for the new object name
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def _show(self, preview: DatasetPreview | None) -> None:
        self.summary.setVisible(preview is not None)
        self.sample_card.setVisible(preview is not None)
        self.next.setVisible(preview is not None)
        if preview is None:
            return
        self.rows.set(text.integer(preview.num_rows), preview.name)
        formats = {"instruction": self.tr("Instruction"), "chat": self.tr("Chat")}
        source = preview.source
        self.format.set(
            formats[preview.format],
            self.tr("From Hugging Face: %1 (%2), license %3")
            .replace("%1", source.repo_id)
            .replace("%2", source.split)
            .replace("%3", source.license or self.tr("unknown"))
            if source is not None
            else "",
        )
        self.format.detail.setWordWrap(True)
        notes = [text.error_message(w.key, w.params) for w in preview.warnings]
        if preview.dropped_duplicates:
            notes.insert(
                0,
                self.tr("%1 duplicate rows will be skipped.").replace(
                    "%1", text.integer(preview.dropped_duplicates)
                ),
            )
        self.split.set(
            f"{text.integer(preview.train_rows)} / {text.integer(preview.validation_rows)}",
            " ".join(notes),
        )
        self.split.detail.setWordWrap(True)

        if preview.format == "chat":
            headers = [self.tr("Conversation")]
            rows = [
                [
                    " · ".join(
                        f"{m.get('role')}: {_short(m.get('content', ''))}"
                        for m in row.get("messages", [])
                    )
                ]
                for row in preview.sample
            ]
        else:
            headers = [self.tr("Instruction"), self.tr("Input"), self.tr("Output")]
            rows = [
                [_short(row.get(key, "") or "") for key in ("instruction", "input", "output")]
                for row in preview.sample
            ]
        self.sample.setColumnCount(len(headers))
        self.sample.setHorizontalHeaderLabels(headers)
        # Long rows are elided; the columns share the card's width instead of widening it.
        self.sample.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sample.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                item = QTableWidgetItem(_short(value))
                item.setToolTip(str(value))
                self.sample.setItem(r, c, item)
        fit_height(self.sample)


class ModelStep(QWidget):
    continue_requested = Signal()
    changed = Signal()

    def __init__(self, draft: RunDraft, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.draft = draft
        self.hardware: HardwareInfo | None = None
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Model"),
            self.tr("The base model to fine-tune. Only its configuration and size are read now."),
        )
        layout.addLayout(header)

        choose = Card()
        choose.body.addWidget(label(self.tr("Suggested for small GPUs"), "CardTitle"))
        for suggestion in SUGGESTED_MODELS:
            detail = f"{suggestion.size} · {suggestion.license}"
            if suggestion.gated:
                detail += " · " + self.tr("needs Hugging Face access")
            button = QPushButton(f"{suggestion.model_id}    {detail}")
            button.setObjectName("StepButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda _=False, m=suggestion.model_id: self.check(ModelRef(source="hf", ref=m))
            )
            choose.body.addWidget(button)
        choose.body.addSpacing(6)
        choose.body.addWidget(label(self.tr("Or enter a model"), "CardLabel"))
        row = QHBoxLayout()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText(self.tr("org/model-name"))
        self.browse = QPushButton(self.tr("Local folder…"))
        self.check_button = QPushButton(self.tr("Check"))
        row.addWidget(self.entry, 1)
        row.addWidget(self.browse)
        row.addWidget(self.check_button)
        choose.body.addLayout(row)
        self.status = label("", "Secondary", word_wrap=True)
        self.status.hide()
        choose.body.addWidget(self.status)
        layout.addWidget(choose)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.name = InfoCard(self.tr("Base model"))
        self.parameters = InfoCard(self.tr("Parameters"))
        self.license = InfoCard(self.tr("License"))
        self.memory = MemoryPanel()
        for card in (self.name, self.parameters, self.license, self.memory):
            cards.addWidget(card)
        self.summary = QWidget()
        self.summary.setLayout(cards)
        layout.addWidget(self.summary)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.next = QPushButton(self.tr("Continue to training"))
        self.next.setObjectName("Primary")
        footer.addWidget(self.next)
        layout.addLayout(footer)
        layout.addStretch(1)

        self.check_button.clicked.connect(self._check_entry)
        self.entry.returnPressed.connect(self._check_entry)
        self.browse.clicked.connect(self._ask_folder)
        self.next.clicked.connect(self.continue_requested)
        self._show(None)

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        self.hardware = hardware
        self.refresh_memory()

    def refresh_memory(self) -> None:
        estimate = self.draft.estimate(self.hardware)
        waiting = self.tr("Detecting the GPU…") if self.hardware is None else None
        self.memory.set_estimate(estimate, waiting)

    def _check_entry(self) -> None:
        value = self.entry.text().strip()
        if not value:
            self._set_status(self.tr("Enter a model ID or choose a folder."), error=True)
            return
        source: Literal["hf", "local"] = "local" if Path(value).is_dir() else "hf"
        self.check(ModelRef(source=source, ref=value))

    def _ask_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.tr("Choose a model folder"))
        if folder:
            self.entry.setText(folder)
            self.check(ModelRef(source="local", ref=folder))

    def check(self, ref: ModelRef) -> None:
        self.entry.setText(ref.ref)
        self._set_status(self.tr("Reading %1…").replace("%1", ref.ref), error=False)
        run_in_background(
            lambda: inspect_model(ref),
            lambda info: self._on_model(ref, info),
            self._on_error,
        )

    def _on_model(self, ref: ModelRef, info: ModelInfo) -> None:
        self.draft.model_ref = ref
        self.draft.model = info
        self._set_status("", error=False)
        self._show(info)
        self.changed.emit()

    def _on_error(self, exc: Exception) -> None:
        self.draft.model_ref = None
        self.draft.model = None
        self._show(None)
        self._set_status(text.exception_message(exc), error=True)
        self.changed.emit()

    def _set_status(self, message: str, error: bool) -> None:
        self.status.setObjectName("ErrorText" if error else "Secondary")
        self.status.setStyleSheet("")
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def _show(self, info: ModelInfo | None) -> None:
        self.summary.setVisible(info is not None)
        self.next.setVisible(info is not None)
        if info is None:
            return
        resolved = info.resolved
        revision = resolved.revision[:10] if resolved.revision else ""
        self.name.set(resolved.model_id, revision)
        billions = info.shape.num_parameters / 1e9
        self.parameters.set(
            self.tr("%1 billion").replace("%1", text.number(billions, 2)),
            self.tr("%1 layers").replace("%1", text.integer(info.shape.num_layers)),
        )
        self.license.set(resolved.license or self.tr("Unknown"))
        self.refresh_memory()


CUT_WARNING_SHARE = 0.1
"""Warn (in color) when at least this share of examples is cut at the max length."""


ModelWork = Literal["checking", "downloading", "sending"]
"""What Studio is doing about the base model on an SSH server."""

SETUP_KEYS = frozenset({"ssh.tunehive_missing", "ssh.version_mismatch", "ssh.uv_missing"})
"""Server errors that setting Tunehive up on the server fixes."""


class TrainingSetup(QWidget):
    start_requested = Signal()
    go_to = Signal(str)
    ssh_check_requested = Signal(str)
    """A server reached over SSH was chosen (or "Check again"): check it."""
    ssh_setup_requested = Signal(str, bool)
    """Install this Tunehive on the server; True: install uv there first."""
    ssh_model_check_requested = Signal(str, str, object)
    """(host, model id, revision or None): is the base model on the server?"""
    ssh_model_download_requested = Signal(str, str, object)
    """The server downloads the base model from Hugging Face."""
    ssh_model_send_requested = Signal(str, str, object)
    """This computer sends its copy of the base model to the server."""
    tokens_requested = Signal()
    developer_mode_changed = Signal(bool)
    """Show the dataset's tokens with the chosen model's tokenizer."""

    def __init__(self, draft: RunDraft, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.draft = draft
        self.hardware: HardwareInfo | None = None
        self.has_assistant = True
        self.template: TaskTemplate | None = None
        """The assistant's task template: its preset is the default, and its model
        sizes are shown as advice."""
        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Training"),
            self.tr("Check the settings, then start. Training runs in the background."),
        )
        layout.addLayout(header)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.dataset = InfoCard(self.tr("Dataset"))
        self.model = InfoCard(self.tr("Base model"))
        self.memory = MemoryPanel()
        for card in (self.dataset, self.model, self.memory):
            cards.addWidget(card)
        layout.addLayout(cards)

        settings = Card()
        title_row = QHBoxLayout()
        title_row.addWidget(label(self.tr("Settings"), "CardTitle"))
        title_row.addStretch(1)
        self.developer = QCheckBox(self.tr("Developer mode"))
        self.developer.setToolTip(
            self.tr("Show and edit every training setting instead of choosing a preset.")
        )
        title_row.addWidget(self.developer)
        settings.body.addLayout(title_row)
        self.preset_row = QWidget()
        preset_layout = QVBoxLayout(self.preset_row)
        preset_layout.setContentsMargins(0, 0, 0, 4)
        preset_buttons = QHBoxLayout()
        self.preset_group = QButtonGroup(self)
        self.preset_buttons: dict[str, QPushButton] = {}
        for name, title in (
            ("fast", self.tr("Fast")),
            ("balanced", self.tr("Balanced")),
            ("best", self.tr("Best quality")),
        ):
            button = QPushButton(title)
            button.setCheckable(True)
            button.setObjectName("PresetButton")
            self.preset_group.addButton(button)
            self.preset_buttons[name] = button
            preset_buttons.addWidget(button)
        preset_layout.addLayout(preset_buttons)
        self.preset_note = label("", "Secondary", word_wrap=True)
        preset_layout.addWidget(self.preset_note)
        self.template_note = label("", "Secondary", word_wrap=True)
        self.template_note.hide()
        preset_layout.addWidget(self.template_note)
        settings.body.addWidget(self.preset_row)
        form = QFormLayout()
        self.form = form
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(10)
        self.target = QComboBox()
        self.target.addItem(self.tr("This computer"), None)
        self.target_label = label(self.tr("Train on"))
        form.addRow(self.target_label, self.target)
        self.server_row = QWidget()
        server_layout = QHBoxLayout(self.server_row)
        server_layout.setContentsMargins(0, 0, 0, 0)
        self.server_note = label("", "Secondary", word_wrap=True)
        self.server_check = QPushButton(self.tr("Check again"))
        self.server_setup = QPushButton(self.tr("Set up Tunehive there"))
        server_layout.addWidget(self.server_note, 1)
        server_layout.addWidget(self.server_check)
        server_layout.addWidget(self.server_setup)
        form.addRow("", self.server_row)
        self.server_model_row = QWidget()
        model_layout = QVBoxLayout(self.server_model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_buttons = QHBoxLayout()
        self.server_model_note = label("", "Secondary", word_wrap=True)
        self.server_model_download = QPushButton(self.tr("Download it on the server"))
        self.server_model_send = QPushButton(self.tr("Send from this computer"))
        model_buttons.addWidget(self.server_model_note, 1)
        model_buttons.addWidget(self.server_model_download)
        model_buttons.addWidget(self.server_model_send)
        self.server_model_progress = QProgressBar()
        self.server_model_progress.setTextVisible(False)
        self.server_model_progress.setMaximumHeight(6)
        model_layout.addLayout(model_buttons)
        model_layout.addWidget(self.server_model_progress)
        form.addRow("", self.server_model_row)
        self.server_models: dict[tuple[str, str], ModelStatus] = {}
        self.server_model_busy: dict[
            tuple[str, str], Literal["checking", "downloading", "sending"]
        ] = {}
        self.server_model_errors: dict[tuple[str, str], TunehiveError] = {}
        self.server_model_sent: dict[tuple[str, str], tuple[int, int]] = {}
        self.workers: list[WorkerInfo] = []
        self.ssh_hosts: list[str] = []
        self.ssh_checks: dict[str, ServerCheck] = {}
        self.ssh_errors: dict[str, TunehiveError] = {}
        self.ssh_busy: dict[str, Literal["checking", "installing", "installing_uv"]] = {}
        self.method = QComboBox()
        self.method.addItem(self.tr("QLoRA (4-bit, needs an NVIDIA GPU)"), "qlora")
        self.method.addItem(self.tr("LoRA"), "lora")
        self.epochs = QDoubleSpinBox()
        self.epochs.setRange(0.1, 50)
        self.epochs.setSingleStep(0.5)
        self.epochs.setDecimals(1)
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        self.max_length = QSpinBox()
        self.max_length.setRange(64, 8192)
        self.max_length.setSingleStep(64)
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(6)
        self.learning_rate.setRange(0.000001, 0.01)
        self.learning_rate.setSingleStep(0.00005)
        self.rank = QSpinBox()
        self.rank.setRange(1, 256)
        self.checkpointing = QCheckBox(self.tr("Use less memory, about 30% slower"))
        form.addRow(self.tr("Method"), self.method)
        form.addRow(self.tr("Epochs"), self.epochs)
        form.addRow(self.tr("Batch size"), self.batch)
        form.addRow(self.tr("Max length (tokens)"), self.max_length)
        form.addRow(self.tr("Learning rate"), self.learning_rate)
        form.addRow(self.tr("LoRA rank"), self.rank)
        form.addRow(self.tr("Gradient checkpointing"), self.checkpointing)
        settings.body.addLayout(form)
        self.advanced_toggle = QPushButton()
        self.advanced_toggle.setObjectName("LinkButton")
        self.advanced_toggle.setCheckable(True)
        self.advanced = AdvancedPanel()
        self.advanced.hide()
        settings.body.addWidget(self.advanced_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        settings.body.addWidget(self.advanced)
        self.length_note = label("", "Secondary", word_wrap=True)
        self.length_note.hide()
        settings.body.addWidget(self.length_note)
        self.tokens_button = QPushButton(self.tr("Look at the tokens"))
        self.tokens_button.setObjectName("LinkButton")
        self.tokens_button.hide()
        settings.body.addWidget(self.tokens_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.advice = AdviceList()
        settings.body.addWidget(self.advice)
        layout.addWidget(settings)

        footer = QHBoxLayout()
        self.missing = label("", "Secondary", word_wrap=True)
        footer.addWidget(self.missing, 1)
        self.start = QPushButton(self.tr("Start training"))
        self.start.setObjectName("Primary")
        footer.addWidget(self.start)
        layout.addLayout(footer)
        layout.addStretch(1)

        self.start.clicked.connect(self._on_start)
        for spin in (self.epochs, self.learning_rate):
            spin.valueChanged.connect(self._read_form)
        for box in (self.batch, self.max_length, self.rank):
            box.valueChanged.connect(self._read_form)
        self.method.currentIndexChanged.connect(self._read_form)
        self.checkpointing.toggled.connect(self._read_form)
        self.advanced.changed.connect(self._read_form)
        self.developer.toggled.connect(self._on_developer)
        for name, button in self.preset_buttons.items():
            button.clicked.connect(lambda _=False, n=name: self._choose_preset(n))
        self.advanced_toggle.toggled.connect(self._show_advanced)
        self.tokens_button.clicked.connect(self.tokens_requested)
        self.advice.action_requested.connect(self._apply_advice)
        self.target.currentIndexChanged.connect(self._on_target)
        self.server_check.clicked.connect(self._check_server)
        self.server_setup.clicked.connect(self._setup_server)
        self.server_model_download.clicked.connect(lambda: self._get_server_model("downloading"))
        self.server_model_send.clicked.connect(lambda: self._get_server_model("sending"))
        self.set_workers([])
        self.set_developer_mode(True)

    # --- simple mode (presets) and developer mode -----------------------------------------

    def set_developer_mode(self, on: bool) -> None:
        """Developer mode shows every setting; simple mode picks them from a preset."""
        self.developer.blockSignals(True)
        self.developer.setChecked(on)
        self.developer.blockSignals(False)
        self._apply_mode(on)

    def _on_developer(self, on: bool) -> None:
        self._apply_mode(on)
        self.developer_mode_changed.emit(on)

    def _apply_mode(self, on: bool) -> None:
        if on:
            self.draft.preset = None  # keep the preset's values as a starting point
        elif self.draft.preset is None:
            self.draft.preset = self.template.models.preset if self.template else "balanced"
        for widget in (
            self.method,
            self.epochs,
            self.batch,
            self.max_length,
            self.learning_rate,
            self.rank,
            self.checkpointing,
        ):
            self.form.setRowVisible(widget, on)
        self.advanced_toggle.setVisible(on)
        self.advanced.setVisible(on and self.advanced_toggle.isChecked())
        self.preset_row.setVisible(not on)
        self.refresh()

    def set_template(self, template: TaskTemplate | None) -> None:
        """Start from the template's preset (in simple mode) and show its advice.

        The preset changes only with the template: the assistant is loaded again after
        every action, and a preset the user picked must stay."""
        changed = template != self.template
        self.template = template
        if changed and template is not None and self.draft.preset is not None:
            self.draft.preset = template.models.preset
        self.refresh()

    def _show_template(self) -> None:
        template = self.template
        if template is None:
            self.template_note.hide()
            return
        models = template.models
        note = (
            self.tr("The %1 template suggests base models of %2 to %3 parameters.")
            .replace("%1", text.template_text(template.title))
            .replace("%2", text.params_b(models.min_params_b))
            .replace("%3", text.params_b(models.max_params_b))
        )
        model = self.draft.model
        if model is not None and not models.fits(model.shape.num_parameters / 1e9):
            note += " " + self.tr("The chosen model is outside this range.")
        self.template_note.setText(note)
        self.template_note.show()

    def _choose_preset(self, name: str) -> None:
        if name in PRESETS:
            self.draft.preset = name
            self.refresh()

    def _show_preset(self) -> None:
        draft = self.draft
        if draft.preset is None:
            return
        for name, button in self.preset_buttons.items():
            button.setChecked(name == draft.preset)
        descriptions = {
            "fast": self.tr("A quick first try: one pass over the data, a small adapter."),
            "balanced": self.tr("A good default: two passes, a medium adapter."),
            "best": self.tr(
                "More passes and a larger adapter; stops early when the validation loss stops "
                "improving. Takes longest."
            ),
        }
        method = "QLoRA" if draft.method == "qlora" else "LoRA"
        summary = (
            self.tr("%1 · %2 epochs · batch %3 · max length %4 · LoRA rank %5")
            .replace("%1", method)
            .replace("%2", text.number(draft.num_epochs, 0))
            .replace("%3", text.integer(draft.batch_size))
            .replace("%4", text.integer(draft.max_length))
            .replace("%5", text.integer(draft.lora_r))
        )
        self.preset_note.setText(descriptions[draft.preset] + " " + summary)

    def _show_advanced(self, shown: bool) -> None:
        self.advanced.setVisible(shown)
        self._label_advanced()

    def _label_advanced(self) -> None:
        arrow = "▾" if self.advanced_toggle.isChecked() else "▸"
        title = self.tr("Advanced settings")
        count = self.advanced.changed_count()
        if count:
            title += " " + self.tr("(%1 changed)").replace("%1", text.integer(count))
        self.advanced_toggle.setText(f"{arrow} {title}")

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        self.hardware = hardware
        self.draft.adapt_to(hardware)
        self.refresh()

    def set_workers(self, workers: list[WorkerInfo]) -> None:
        """The team's training servers (through the Hub)."""
        self.workers = workers
        self._fill_targets()

    def set_ssh_hosts(self, hosts: list[str]) -> None:
        """Servers from the user's SSH config, reached directly over SSH."""
        self.ssh_hosts = hosts
        self._fill_targets()

    def _fill_targets(self) -> None:
        """The "Train on" choice, shown only when there is a server to choose."""
        chosen = self.draft.target
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItem(self.tr("This computer"), None)
        for worker in self.workers:
            gpu = worker.hardware.device_name if worker.hardware else None
            state = self.tr("online") if worker.online else self.tr("offline")
            details = ", ".join(part for part in (gpu, state) if part)
            self.target.addItem(
                self.tr("Server: %1 (%2)").replace("%1", worker.name).replace("%2", details),
                worker.worker_id,
            )
        hosts = list(self.ssh_hosts)
        if (host := ssh_host(chosen)) is not None and host not in hosts:
            hosts.append(host)
        for host in hosts:
            self.target.addItem(
                self.tr("My server over SSH: %1").replace("%1", host), ssh_target(host)
            )
        index = self.target.findData(chosen) if chosen else 0
        self.target.setCurrentIndex(max(0, index))
        self.target.blockSignals(False)
        visible = self.target.count() > 1
        self.target.setVisible(visible)
        self.target_label.setVisible(visible)
        self._on_target()

    def _on_target(self) -> None:
        target = self.target.currentData()
        host = ssh_host(target)
        hardware: HardwareInfo | None = None
        if host is not None:
            self.draft.target = target
            check = self.ssh_checks.get(host)
            hardware = check.info.hardware if check is not None else None
            self.draft.target_ready = check is not None
            if check is None and host not in self.ssh_busy and host not in self.ssh_errors:
                self.ssh_busy[host] = "checking"
                self.ssh_check_requested.emit(host)
        else:
            worker = next((w for w in self.workers if w.worker_id == target), None)
            self.draft.target = worker.worker_id if worker else None
            self.draft.target_ready = True
            if worker is not None and worker.hardware is not None:
                hardware = HardwareInfo(
                    device=worker.hardware.device,
                    device_name=worker.hardware.device_name,
                    total_memory_bytes=worker.hardware.total_memory_bytes,
                )
        self.draft.target_hardware = hardware
        if (
            self.draft.target is not None
            and self.draft.method == "qlora"
            and hardware is not None
            and hardware.device != "cuda"
        ):
            self.draft.method = "lora"  # QLoRA needs CUDA on the server too
        self._show_server(host)
        self.refresh()

    # --- the base model on the chosen SSH server -------------------------------------

    def _server_model(self) -> tuple[str, str, str | None] | None:
        """(host, model id, revision) when a checked SSH server and a Hugging Face model
        are chosen."""
        host = ssh_host(self.draft.target)
        draft = self.draft
        if (
            host is None
            or host not in self.ssh_checks
            or draft.model is None
            or draft.model_ref is None
            or draft.model_ref.source != "hf"
        ):
            return None
        resolved = draft.model.resolved
        return host, resolved.model_id, resolved.revision

    def _show_server_model(self) -> None:
        chosen = self._server_model()
        self.server_model_row.setVisible(chosen is not None)
        if chosen is None:
            self.draft.target_model_ready = True
            return
        host, model_id, revision = chosen
        key = (host, model_id)
        status = self.server_models.get(key)
        busy = self.server_model_busy.get(key)
        error = self.server_model_errors.get(key)
        if status is None and busy is None and error is None:
            busy = self.server_model_busy[key] = "checking"
            self.ssh_model_check_requested.emit(host, model_id, revision)
        ready = busy is None and status is not None and status.state != "missing"
        self.draft.target_model_ready = ready
        offer = busy is None and not ready
        progress = self.server_model_sent.get(key)
        if busy == "checking":
            note = self.tr("Looking for %1 on the server…").replace("%1", model_id)
        elif busy == "downloading":
            note = self.tr(
                "The server is downloading %1 from Hugging Face. Large models take a while…"
            ).replace("%1", model_id)
        elif busy == "sending":
            note = self.tr("Sending %1 to the server…").replace("%1", model_id)
            if progress is not None and progress[1]:
                note += " " + text.gigabytes(progress[0]) + " / " + text.gigabytes(progress[1])
        elif error is not None:
            note = text.error_message(error.key, error.params)
        elif status is not None and status.state == "ready":
            note = self.tr("The base model is on the server.")
            if revision and status.revision and status.revision != revision:
                note = self.tr(
                    "The server has another revision of the base model. Send it again to "
                    "train on exactly the chosen one."
                )
                offer = True
        elif status is not None and status.state == "cached":
            note = self.tr("The base model is in the server's Hugging Face cache.")
        else:
            note = self.tr("The server does not have %1 yet.").replace("%1", model_id)
            if status is not None and status.free_disk_bytes is not None:
                note += " " + self.tr("Free disk space there: %1.").replace(
                    "%1", text.gigabytes(status.free_disk_bytes)
                )
        self.server_model_note.setText(note)
        self.server_model_download.setVisible(offer)
        self.server_model_send.setVisible(offer)
        self.server_model_progress.setVisible(busy in ("downloading", "sending"))
        if busy == "sending" and progress is not None and progress[1]:
            self.server_model_progress.setRange(0, 1000)
            self.server_model_progress.setValue(int(1000 * progress[0] / progress[1]))
        else:
            self.server_model_progress.setRange(0, 0)  # busy, no amount known

    def set_server_model(self, host: str, model_id: str, status: ModelStatus) -> None:
        key = (host, model_id)
        self.server_model_busy.pop(key, None)
        self.server_model_errors.pop(key, None)
        self.server_model_sent.pop(key, None)
        self.server_models[key] = status
        self.refresh()

    def set_server_model_error(self, host: str, model_id: str, error: TunehiveError) -> None:
        key = (host, model_id)
        self.server_model_busy.pop(key, None)
        self.server_model_sent.pop(key, None)
        self.server_models.pop(key, None)
        self.server_model_errors[key] = error
        self.refresh()

    def set_server_model_sent(self, host: str, model_id: str, done: int, total: int) -> None:
        self.server_model_sent[(host, model_id)] = (done, total)
        self._show_server_model()

    def _get_server_model(self, how: ModelWork) -> None:
        chosen = self._server_model()
        if chosen is None:
            return
        host, model_id, revision = chosen
        key = (host, model_id)
        self.server_model_errors.pop(key, None)
        self.server_model_busy[key] = how
        signal = (
            self.ssh_model_download_requested
            if how == "downloading"
            else self.ssh_model_send_requested
        )
        signal.emit(host, model_id, revision)
        self.refresh()

    def _show_server(self, host: str | None) -> None:
        """The chosen SSH server's state, under the "Train on" choice."""
        self.server_row.setVisible(host is not None)
        if host is None:
            return
        busy = self.ssh_busy.get(host)
        check = self.ssh_checks.get(host)
        error = self.ssh_errors.get(host)
        offer_setup = False
        if busy == "checking":
            note = self.tr("Connecting to %1…").replace("%1", host)
        elif busy == "installing_uv":
            note = self.tr(
                "Installing uv on %1, then Tunehive. The first time, the server downloads "
                "PyTorch and the other dependencies; this can take several minutes…"
            ).replace("%1", host)
        elif busy == "installing":
            note = self.tr(
                "Installing Tunehive on %1. The first time, the server downloads PyTorch and "
                "the other dependencies; this can take several minutes…"
            ).replace("%1", host)
        elif error is not None:
            note = text.error_message(error.key, error.params)
            offer_setup = error.key in SETUP_KEYS
        elif check is not None:
            note = self._describe_server(check)
            offer_setup = not check.same_build
        else:
            note = ""
        self.server_note.setText(note)
        self.server_check.setVisible(busy is None)
        needs_uv = error is not None and error.key == "ssh.uv_missing"
        self.server_setup.setText(
            self.tr("Install uv and Tunehive") if needs_uv else self.tr("Set up Tunehive there")
        )
        self.server_setup.setVisible(busy is None and offer_setup)

    def _describe_server(self, check: ServerCheck) -> str:
        hardware = check.info.hardware
        if hardware.device == "cuda":
            device = hardware.device_name or "CUDA"
            if hardware.total_memory_bytes:
                device += ", " + text.gigabytes(hardware.total_memory_bytes)
            note = self.tr("Ready: %1, Tunehive %2.").replace("%1", device)
        else:
            note = self.tr("Ready, but without an NVIDIA GPU: only LoRA, and slowly. Tunehive %2.")
        note = note.replace("%2", check.info.tunehive_version)
        if not check.same_build:
            note += " " + self.tr(
                "The server runs other code of this version; set it up again to update it."
            )
        return note

    def set_ssh_check(self, host: str, check: ServerCheck) -> None:
        self.ssh_busy.pop(host, None)
        self.ssh_errors.pop(host, None)
        self.ssh_checks[host] = check
        self._on_target()

    def set_ssh_error(self, host: str, error: TunehiveError) -> None:
        self.ssh_busy.pop(host, None)
        self.ssh_checks.pop(host, None)
        self.ssh_errors[host] = error
        self._on_target()

    def set_ssh_installing(self, host: str, with_uv: bool = False) -> None:
        self.ssh_busy[host] = "installing_uv" if with_uv else "installing"
        self._on_target()

    def _check_server(self) -> None:
        host = ssh_host(self.draft.target)
        if host is not None:
            self.ssh_errors.pop(host, None)
            self.ssh_checks.pop(host, None)
            self.ssh_busy[host] = "checking"
            self._show_server(host)
            self.ssh_check_requested.emit(host)

    def _setup_server(self) -> None:
        host = ssh_host(self.draft.target)
        if host is not None:
            error = self.ssh_errors.get(host)
            needs_uv = error is not None and error.key == "ssh.uv_missing"
            self.ssh_setup_requested.emit(host, needs_uv)

    def set_has_assistant(self, has_assistant: bool) -> None:
        """Runs belong to an assistant: without one, starting is not possible."""
        self.has_assistant = has_assistant
        self.refresh()

    def refresh(self) -> None:
        """Show the draft: chosen dataset and model, settings and the memory estimate."""
        widgets = (
            self.method,
            self.epochs,
            self.batch,
            self.max_length,
            self.learning_rate,
            self.rank,
            self.checkpointing,
        )
        for widget in widgets:
            widget.blockSignals(True)
        draft = self.draft
        draft.apply_preset(draft.training_hardware(self.hardware))
        self.method.setCurrentIndex(max(0, self.method.findData(draft.method)))
        self.epochs.setValue(draft.num_epochs)
        self.batch.setValue(draft.batch_size)
        self.max_length.setValue(draft.max_length)
        self.learning_rate.setValue(draft.learning_rate)
        self.rank.setValue(draft.lora_r)
        self.checkpointing.setChecked(draft.gradient_checkpointing)
        for widget in widgets:
            widget.blockSignals(False)
        self.advanced.set_settings(draft.advanced)
        self._label_advanced()
        self._show_preset()
        self._show_template()

        preview = draft.preview
        if preview is not None:
            self.dataset.set(
                preview.name,
                self.tr("%1 rows").replace("%1", text.integer(preview.num_rows)),
            )
        else:
            self.dataset.set(self.tr("Not chosen"))
        if draft.model is not None:
            self.model.set(draft.model.resolved.model_id, draft.method.upper())
        else:
            self.model.set(self.tr("Not chosen"))
        self.memory.set_estimate(
            draft.estimate(draft.training_hardware(self.hardware)),
            self.tr("Choose a model to see the estimate.") if draft.model is None else None,
        )

        self._show_server_model()
        missing = draft.missing()
        messages = {
            "dataset": self.tr("choose a dataset"),
            "model": self.tr("choose a base model"),
            "assistant": self.tr("create an assistant"),
            "remote_model": self.tr(
                "choose a model from Hugging Face (a server can't see this computer's folders)"
            ),
            "server": self.tr("wait until the server is checked and ready"),
            "server_model": self.tr("get the base model onto the server"),
        }
        needed: list[str] = list(missing)
        if not self.has_assistant:
            needed.insert(0, "assistant")
        if needed:
            self.missing.setText(
                self.tr("Before you start: %1.").replace(
                    "%1", ", ".join(messages[m] for m in needed)
                )
            )
        else:
            self.missing.setText("")
        self.start.setEnabled(not needed)
        self.show_lengths()
        self.show_advice()

    def _read_form(self) -> None:
        draft = self.draft
        draft.method = "qlora" if self.method.currentData() == "qlora" else "lora"
        draft.num_epochs = self.epochs.value()
        draft.batch_size = self.batch.value()
        draft.max_length = self.max_length.value()
        draft.learning_rate = self.learning_rate.value()
        draft.lora_r = self.rank.value()
        draft.gradient_checkpointing = self.checkpointing.isChecked()
        draft.advanced = self.advanced.settings()
        self._label_advanced()
        self.memory.set_estimate(draft.estimate(draft.training_hardware(self.hardware)), None)
        if draft.model is not None:
            self.model.set(draft.model.resolved.model_id, draft.method.upper())
        self.show_lengths()
        self.show_advice()

    def show_advice(self) -> None:
        """The advisors' notes on these settings. Changes are offered in developer mode,
        where the settings are shown; in simple mode the preset picks them."""
        draft = self.draft
        advice = draft.advice(draft.training_hardware(self.hardware))
        self.advice.set_advice(advice, actions=draft.preset is None)

    def _apply_advice(self, action: AdviceAction) -> None:
        self.draft.apply(action)
        self.refresh()

    def show_lengths(self) -> None:
        """How many examples the max length cuts, with the chosen model's tokenizer."""
        draft = self.draft
        stats = draft.lengths
        warn = False
        if draft.lengths_state == "measuring":
            message = self.tr("Counting the tokens in each example…")
        elif draft.lengths_state == "failed":
            message = self.tr("The examples could not be measured with this model's tokenizer.")
        elif draft.lengths_state == "ready" and stats is not None and stats.count:
            limit = draft.max_length
            cut = stats.cut(limit)
            if cut == 0:
                message = self.tr("All %1 examples fit in %2 tokens.")
                message = message.replace("%1", text.integer(stats.count))
                message = message.replace("%2", text.integer(limit))
            else:
                warn = cut / stats.count >= CUT_WARNING_SHARE
                message = (
                    self.tr(
                        "%1 of %2 examples (%3%) are longer than %4 tokens: the end of "
                        "their answer is cut off in training."
                    )
                    .replace("%1", text.integer(cut))
                    .replace("%2", text.integer(stats.count))
                    .replace("%3", text.number(100 * cut / stats.count, 0))
                    .replace("%4", text.integer(limit))
                )
                lost = stats.answer_lost(limit)
                if lost:
                    message += " " + self.tr(
                        "In %1 of them the question alone fills the limit, so the model "
                        "learns nothing from them."
                    ).replace("%1", text.integer(lost))
                message += " " + self.tr("%1 tokens would keep 95% of the examples whole.").replace(
                    "%1", text.integer(stats.needed_for(0.95))
                )
        else:
            self.length_note.hide()
            self.tokens_button.hide()
            return
        self.tokens_button.show()
        self.length_note.setText(message)
        name = "WarningText" if warn else "Secondary"
        if self.length_note.objectName() != name:
            self.length_note.setObjectName(name)
            # Qt applies object-name selectors when the widget is polished.
            self.length_note.style().unpolish(self.length_note)
            self.length_note.style().polish(self.length_note)
        self.length_note.show()

    def _on_start(self) -> None:
        if missing := self.draft.missing():
            step = {"remote_model": "model", "server": None}.get(missing[0], missing[0])
            if step is not None:
                self.go_to.emit(step)
            return
        self.start_requested.emit()


class TrainingView(QWidget):
    """Live progress of a run, or the record of a finished one."""

    cancel_requested = Signal()
    new_run_requested = Signal()
    evaluate_requested = Signal(str)
    reuse_requested = Signal(str)
    try_requested = Signal(str)
    """Ask the finished run's model your own questions."""
    """Start a new run with this run's dataset, model and settings."""
    rerun_requested = Signal(str, float)
    """Run again with these settings but this many epochs (an advisor's suggestion)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.history: RunHistory | None = None
        self.live = False
        self.memory_note: tuple[str, str] = ("—", "")
        self.remote_note: str | None = None
        """Where a remote run stands (queued, running on a server, downloading)."""
        layout = page_layout(self)

        header, self.subtitle = page_header(
            self.tr("Training"),
            self.tr("No run is open. Start one on the Prepare screen, or open a recent run."),
        )
        self.cancel = QPushButton(self.tr("Cancel training"))
        self.cancel.setObjectName("Danger")
        self.new_run = QPushButton(self.tr("New run"))
        self.reuse = QPushButton(self.tr("Run again with these settings"))
        self.reuse.setToolTip(
            self.tr(
                "A new run with the same dataset, base model and settings, to change one thing."
            )
        )
        self.evaluate = QPushButton(self.tr("Evaluate this run"))
        self.evaluate.setObjectName("Primary")
        self.try_it = QPushButton(self.tr("Try it"))
        self.try_it.setToolTip(self.tr("Ask your own questions and compare with the base model."))
        header.addWidget(self.cancel, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.evaluate, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.try_it, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.reuse, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.new_run, 0, Qt.AlignmentFlag.AlignTop)
        for run_only in (self.cancel, self.evaluate, self.try_it, self.reuse):
            run_only.hide()  # until a run is shown
        layout.addLayout(header)

        self.banner = label("", "Secondary", word_wrap=True)
        self.banner.hide()
        layout.addWidget(self.banner)
        self.advice = AdviceList(rerun=True)
        layout.addWidget(self.advice)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.dataset = InfoCard(self.tr("Dataset"))
        self.model = InfoCard(self.tr("Base model"))
        self.memory = InfoCard(self.tr("GPU memory"))
        for card in (self.dataset, self.model, self.memory):
            cards.addWidget(card)
        layout.addLayout(cards)

        progress = Card()
        row = QHBoxLayout()
        row.setSpacing(28)
        self.percent = label("0%", "BigNumber")
        row.addWidget(self.percent)
        self.step = label("", "Secondary")
        self.epoch = label("", "Secondary")
        self.eta = label("", "Secondary")
        self.loss = label("", "Secondary")
        for widget in (self.step, self.epoch, self.eta, self.loss):
            row.addWidget(widget)
        row.addStretch(1)
        progress.body.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        progress.body.addWidget(self.bar)
        layout.addWidget(progress)

        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        self.chart = LossChart()
        bottom.addWidget(self.chart, 3)
        params = Card()
        params.body.addWidget(label(self.tr("Hyperparameters"), "CardTitle"))
        self.params = make_table([self.tr("Name"), self.tr("Value")], stretch=0)
        self.params.horizontalHeader().hide()
        params.body.addWidget(self.params)
        params.body.addStretch(1)
        bottom.addWidget(params, 2)
        layout.addLayout(bottom)
        layout.addStretch(1)

        self.cancel.clicked.connect(self._on_cancel)
        self.new_run.clicked.connect(self.new_run_requested)
        self.try_it.clicked.connect(
            lambda: self.try_requested.emit(self.history.run_id) if self.history else None
        )
        self.reuse.clicked.connect(
            lambda: self.reuse_requested.emit(self.history.run_id) if self.history else None
        )
        self.evaluate.clicked.connect(self._on_evaluate)
        self.advice.action_requested.connect(self._on_advice)

    def _on_evaluate(self) -> None:
        if self.history is not None:
            self.evaluate_requested.emit(self.history.run_id)

    def show_run(
        self,
        history: RunHistory,
        live: bool,
        memory: tuple[str, str],
        remote_note: str | None = None,
    ) -> None:
        self.history = history
        self.live = live
        self.memory_note = memory
        self.remote_note = remote_note
        self.cancel.setEnabled(True)
        self.refresh()

    def set_remote_note(self, note: str | None) -> None:
        self.remote_note = note
        self.refresh()

    def set_live(self, live: bool, memory: tuple[str, str] | None = None) -> None:
        self.live = live
        if memory is not None:
            self.memory_note = memory
        self.refresh()

    def apply_colors(self) -> None:
        self.refresh()

    def _on_advice(self, action: AdviceAction) -> None:
        if self.history is not None and action.kind == "set_epochs":
            self.rerun_requested.emit(self.history.run_id, float(action.value))

    def _on_cancel(self) -> None:
        self.cancel.setEnabled(False)
        self.cancel.setText(self.tr("Cancelling…"))
        self.cancel_requested.emit()

    def refresh(self) -> None:
        history = self.history
        if history is None:
            return
        running = self.live and history.state in ("preparing", "running")
        self.cancel.setVisible(running)
        if running and self.cancel.isEnabled():
            self.cancel.setText(self.tr("Cancel training"))
        self.new_run.setVisible(not running)
        self.reuse.setVisible(not running and self.remote_note is None)
        self.try_it.setVisible(history.state == "finished" and self.remote_note is None)
        # A remote run can be evaluated once its result is on this computer.
        self.evaluate.setVisible(history.state == "finished" and self.remote_note is None)
        self.subtitle.setText(self.tr("Run %1").replace("%1", text.short_run(history.run_id)))

        banners = {
            "preparing": (COLORS["info"], self.tr("Loading the dataset and the model…")),
            "finished": (COLORS["success"], self.tr("Training finished.")),
            "cancelled": (COLORS["text_secondary"], self.tr("Training was cancelled.")),
        }
        if self.remote_note is not None and history.state in ("preparing", "running", "finished"):
            self._banner(COLORS["info"], self.remote_note)
        elif history.state == "failed":
            message = text.error_message(history.error_code or "training.unexpected_error")
            self._banner(COLORS["danger"], self.tr("Training failed: %1").replace("%1", message))
        elif history.state in banners and (self.live or history.state != "preparing"):
            self._banner(*banners[history.state])
        else:
            self.banner.hide()

        if history.dataset is not None:
            formats = {"instruction": self.tr("instruction"), "chat": self.tr("chat")}
            self.dataset.set(
                history.dataset.dataset_name or "—",
                self.tr("%1 rows · %2 format")
                .replace("%1", text.integer(history.dataset.num_rows))
                .replace("%2", formats.get(history.dataset.format, history.dataset.format)),
            )
        if history.started is not None:
            self.model.set(history.started.base_model_id, history.started.method.upper())
            self._fill_params(history.started.hyperparameters)
        self.memory.set(*self.memory_note)

        fraction = history.fraction
        self.percent.setText(text.integer(round(fraction * 100)) + "%")
        self.bar.setValue(int(fraction * 1000))
        progress = history.progress
        total = history.total_steps
        self.step.setText(
            self.tr("Step %1 / %2")
            .replace("%1", text.integer(progress.step if progress else 0))
            .replace("%2", text.integer(total) if total else "—")
        )
        epoch = progress.epoch if progress else None
        self.epoch.setText(
            self.tr("Epoch %1").replace("%1", text.number(epoch, 1)) if epoch is not None else ""
        )
        if running and progress is not None and progress.eta_seconds is not None:
            self.eta.setText(
                self.tr("About %1 left").replace("%1", text.duration(progress.eta_seconds))
            )
        elif history.duration_seconds is not None:
            self.eta.setText(
                self.tr("Took %1").replace("%1", text.duration(history.duration_seconds))
            )
        else:
            self.eta.setText("")
        loss = (
            history.final_loss
            if history.final_loss is not None
            else (progress.loss if progress else None)
        )
        self.loss.setText(
            self.tr("Train loss %1").replace("%1", text.number(loss)) if loss is not None else ""
        )
        self.chart.set_data(history.train_loss, history.validation_loss, total)
        # A new run can be set up from a finished one (like "Run again"), not a live one.
        self.advice.set_advice(
            run_advice(history), actions=not running and self.remote_note is None
        )

    def _banner(self, color: str, message: str) -> None:
        set_rich(self.banner, dot(color, message))
        self.banner.show()

    def _fill_params(self, values: dict[str, bool | int | float | str]) -> None:
        names = {
            "lora_r": self.tr("LoRA rank"),
            "lora_alpha": self.tr("LoRA alpha"),
            "lora_dropout": self.tr("Dropout"),
            "learning_rate": self.tr("Learning rate"),
            "num_epochs": self.tr("Epochs"),
            "batch_size": self.tr("Batch size"),
            "gradient_accumulation_steps": self.tr("Gradient accumulation"),
            "max_length": self.tr("Max length"),
            "seed": self.tr("Seed"),
            "gradient_checkpointing": self.tr("Gradient checkpointing"),
            "max_steps": self.tr("Max steps"),
            "lora_target_modules": self.tr("LoRA targets"),
        }
        rows = [(names.get(k, k), v) for k, v in values.items()]
        self.params.setRowCount(len(rows))
        for r, (name, value) in enumerate(rows):
            if isinstance(value, bool):
                shown = self.tr("on") if value else self.tr("off")
            elif isinstance(value, float):
                shown = (
                    f"{value:.0e}".replace("e-0", "e-")
                    if 0 < abs(value) < 0.001
                    else text.number(value, 2)
                )
            elif isinstance(value, int):
                shown = text.integer(value)
            else:
                shown = str(value)
            self.params.setItem(r, 0, QTableWidgetItem(name))
            item = QTableWidgetItem(shown)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.params.setItem(r, 1, item)
        fit_height(self.params)


class TrainingStep(QObject):
    """The training step: its settings (on the Prepare screen) and the run view (on the
    Results screen). ``showing_setup`` says which one "the training step" means now:
    the settings before a run starts, the run afterwards."""

    def __init__(self, draft: RunDraft, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.setup = TrainingSetup(draft)
        self.view = TrainingView()
        self.showing_setup = True

    def show_setup(self) -> None:
        self.setup.refresh()
        self.showing_setup = True

    def show_view(self) -> None:
        self.showing_setup = False


def recipe_json(draft: RunDraft) -> str:
    """The draft as a recipe file, for reuse from the command line."""
    return json.dumps(draft.recipe(), indent=2, ensure_ascii=False)


class HubDatasetDialog(QDialog):
    """Asks which Hugging Face dataset to download; downloading needs this explicit step."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ref: DatasetRef | None = None
        self.setWindowTitle(self.tr("Dataset from Hugging Face"))
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(
            label(
                self.tr(
                    "The dataset is downloaded from huggingface.co into this project's data "
                    "folder, with a note of its exact version and license. Training then "
                    "uses that local copy."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        form = QFormLayout()
        self.repo = QLineEdit()
        self.repo.setPlaceholderText("org/dataset-name")
        self.split = QLineEdit("train")
        self.config = QLineEdit()
        self.config.setPlaceholderText(self.tr("optional"))
        form.addRow(self.tr("Dataset"), self.repo)
        form.addRow(self.tr("Split"), self.split)
        form.addRow(self.tr("Subset"), self.config)
        layout.addLayout(form)
        self.error = label("", "ErrorText", word_wrap=True)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton(self.tr("Cancel"))
        self.download = QPushButton(self.tr("Download"))
        self.download.setObjectName("Primary")
        self.download.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(self.download)
        layout.addLayout(buttons)
        cancel.clicked.connect(self.reject)
        self.download.clicked.connect(self.submit)

    def submit(self) -> None:
        try:
            self.ref = DatasetRef(
                source="hf",
                ref=self.repo.text().strip(),
                split=self.split.text().strip() or "train",
                config=self.config.text().strip() or None,
            )
        except ValidationError:
            self.error.setText(
                self.tr("Enter a dataset ID like org/name, and a split such as train.")
            )
            self.error.show()
            return
        self.accept()
