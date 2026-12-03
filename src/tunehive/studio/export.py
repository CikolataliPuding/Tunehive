"""The export step: a version as a merged model or a LoRA adapter, for use elsewhere."""

import time
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QWidget,
)

from tunehive.core.assistants.versions import VersionRecord
from tunehive.core.export.export import ExportDtype, ExportFormat, ExportRecord
from tunehive.studio import text
from tunehive.studio.pages import page_header, page_layout, section_layout
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, EmptyState, InfoCard, label

EXPORTS_DIR = "exports"


def free_folder(parent: Path, name: str) -> Path:
    """``parent/name``, or ``name-2``, ``name-3``... if that exists and is not empty."""
    candidate = parent / name
    number = 2
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        candidate = parent / f"{name}-{number}"
        number += 1
    return candidate


class ExportPage(QWidget):
    export_requested = Signal(str, object, str, str)
    """Version ID, output folder (``Path``), format and dtype."""
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.assistant_id = ""
        self.project_root: Path | None = None
        self.versions: list[VersionRecord] = []
        self.parent_dir: Path | None = None
        self.busy = False
        self._busy_since = 0.0
        self._exported: Path | None = None

        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Export"),
            self.tr(
                "Export a version to use it outside Tunehive. Every export includes a model "
                "card and SHA-256 hashes of its files."
            ),
        )
        layout.addLayout(header)

        self.no_versions = EmptyState(
            self.tr("No versions yet"),
            self.tr("Evaluate a run and turn it into a version; versions can be exported."),
        )
        layout.addWidget(self.no_versions)

        self.content = QWidget()
        body = section_layout(self.content)

        choose = Card()
        row = QHBoxLayout()
        row.addWidget(label(self.tr("Version"), "CardLabel"))
        self.version = QComboBox()
        self.version.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.version.setMinimumContentsLength(24)
        row.addWidget(self.version, 1)
        choose.body.addLayout(row)
        body.addWidget(choose)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.base_model = InfoCard(self.tr("Base model"))
        self.dataset = InfoCard(self.tr("Dataset"))
        self.evaluation = InfoCard(self.tr("Evaluation"))
        for card in (self.base_model, self.dataset, self.evaluation):
            card.detail.setWordWrap(True)
            cards.addWidget(card)
        body.addLayout(cards)

        options = Card()
        options.body.addWidget(label(self.tr("Format"), "CardTitle"))
        self.merged = QRadioButton(self.tr("Merged model"))
        self.adapter = QRadioButton(self.tr("LoRA adapter"))
        self.formats = QButtonGroup(self)
        self.formats.addButton(self.merged)
        self.formats.addButton(self.adapter)
        self.merged.setChecked(True)
        options.body.addWidget(self.merged)
        options.body.addWidget(
            _indented(
                label(
                    self.tr(
                        "One standalone model: the adapter merged into a 16-bit copy of the "
                        "base model. Loads with plain transformers. Merging runs on the CPU "
                        "and needs memory for the whole model."
                    ),
                    "Secondary",
                    word_wrap=True,
                )
            )
        )
        dtype_row = QHBoxLayout()
        dtype_row.addWidget(label(self.tr("Weights"), "Secondary"))
        self.dtype = QComboBox()
        self.dtype.addItem("bfloat16", "bfloat16")
        self.dtype.addItem("float16", "float16")
        self.dtype.addItem("float32", "float32")
        dtype_row.addWidget(self.dtype)
        dtype_row.addStretch(1)
        self.dtype_holder = QWidget()
        self.dtype_holder.setLayout(dtype_row)
        options.body.addWidget(_indented(self.dtype_holder))
        options.body.addWidget(self.adapter)
        options.body.addWidget(
            _indented(
                label(
                    self.tr(
                        "Only the trained LoRA weights, usually a few megabytes. Load them "
                        "on top of the same base model."
                    ),
                    "Secondary",
                    word_wrap=True,
                )
            )
        )
        body.addWidget(options)

        target = Card()
        target.body.addWidget(label(self.tr("Destination"), "CardTitle"))
        target_row = QHBoxLayout()
        self.target = path_label()
        self.change = QPushButton(self.tr("Change folder…"))
        target_row.addWidget(self.target, 1)
        target_row.addWidget(self.change)
        target.body.addLayout(target_row)
        self.license_note = label("", "Muted", word_wrap=True)
        target.body.addWidget(self.license_note)
        body.addWidget(target)

        actions = QHBoxLayout()
        self.status = label("", "Secondary", word_wrap=True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        self.export = QPushButton(self.tr("Export"))
        self.export.setObjectName("Primary")
        self.cancel = QPushButton(self.tr("Cancel"))
        self.cancel.setObjectName("Danger")
        self.cancel.hide()
        actions.addWidget(self.status, 1)
        actions.addWidget(self.progress)
        actions.addWidget(self.export)
        actions.addWidget(self.cancel)
        body.addLayout(actions)

        self.result = Card()
        self.result.body.addWidget(label(self.tr("Exported"), "CardTitle"))
        self.result_path = path_label()
        self.result_detail = label("", "Secondary", word_wrap=True)
        result_row = QHBoxLayout()
        result_row.addWidget(self.result_detail, 1)
        self.open_folder = QPushButton(self.tr("Open folder"))
        result_row.addWidget(self.open_folder)
        self.result.body.addWidget(self.result_path)
        self.result.body.addLayout(result_row)
        self.result.hide()
        body.addWidget(self.result)

        layout.addWidget(self.content)
        layout.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self.version.currentIndexChanged.connect(self._on_version_changed)
        self.formats.buttonToggled.connect(lambda *_: self._on_format_changed())
        self.change.clicked.connect(self._ask_folder)
        self.export.clicked.connect(self._on_export)
        self.cancel.clicked.connect(self._on_cancel)
        self.open_folder.clicked.connect(self._open_folder)
        self.set_versions(None, "", [])

    # --- choices --------------------------------------------------------------------------

    def set_versions(
        self, project_root: Path | None, assistant_id: str, versions: Sequence[VersionRecord]
    ) -> None:
        """Offer an assistant's versions, newest first (``versions`` is oldest first)."""
        selected = self.version_id()
        if assistant_id != self.assistant_id:
            self.result.hide()
        self.assistant_id = assistant_id
        self.project_root = project_root
        # A documents-only version is the base model plus documents: no adapter to export.
        self.versions = [v for v in reversed(versions) if v.kind == "trained"]
        if project_root is not None and (
            self.parent_dir is None or not self.parent_dir.is_relative_to(project_root)
        ):
            self.parent_dir = project_root / EXPORTS_DIR
        self.version.blockSignals(True)
        self.version.clear()
        for v in self.versions:
            summary = v.eval_summary
            self.version.addItem(
                " · ".join(
                    [
                        v.version_id,
                        text.relative_time(v.created_at),
                        v.base_model.model_id,
                        self.tr("%1 improved, %2 regressed")
                        .replace("%1", text.integer(summary.improved))
                        .replace("%2", text.integer(summary.regressed)),
                    ]
                ),
                v.version_id,
            )
        index = self.version.findData(selected) if selected else -1
        self.version.setCurrentIndex(index if index >= 0 else 0 if self.versions else -1)
        self.version.blockSignals(False)
        self.no_versions.setVisible(not self.versions)
        self.content.setVisible(bool(self.versions))
        self._on_version_changed()

    def version_id(self) -> str | None:
        data = self.version.currentData()
        return data if isinstance(data, str) else None

    def select_version(self, version_id: str) -> None:
        index = self.version.findData(version_id)
        if index >= 0:
            self.version.setCurrentIndex(index)

    def export_format(self) -> ExportFormat:
        return "adapter" if self.adapter.isChecked() else "merged"

    def dtype_value(self) -> ExportDtype:
        value = self.dtype.currentData()
        return "float16" if value == "float16" else "float32" if value == "float32" else "bfloat16"

    def target_dir(self) -> Path | None:
        version_id = self.version_id()
        if self.parent_dir is None or version_id is None:
            return None
        name = f"{self.assistant_id}-{version_id}-{self.export_format()}"
        return free_folder(self.parent_dir, name)

    def _current(self) -> VersionRecord | None:
        version_id = self.version_id()
        return next((v for v in self.versions if v.version_id == version_id), None)

    def _on_version_changed(self) -> None:
        version = self._current()
        if version is None:
            self._update()
            return
        base = version.base_model
        self.base_model.set(base.model_id, base.license or self.tr("License unknown"))
        dataset = version.dataset  # only trained versions are offered: they have one
        self.dataset.set(
            (dataset.name or "—") if dataset else "—",
            self.tr("%1 rows").replace("%1", text.integer(dataset.num_rows)) if dataset else "",
        )
        summary = version.eval_summary
        compared = (
            self.tr("vs previous version")
            if summary.compared_with == "previous"
            else self.tr("vs the base model")
        )
        self.evaluation.set(
            self.tr("%1 improved, %2 regressed")
            .replace("%1", text.integer(summary.improved))
            .replace("%2", text.integer(summary.regressed)),
            f"{version.eval_set_name} · {compared}",
        )
        if base.license:
            note = self.tr(
                "The base model's license (%1) also applies to the exported model. "
                "Check it before sharing the model."
            ).replace("%1", base.license)
        else:
            note = self.tr(
                "The base model's license is unknown. Check it before sharing the model."
            )
        self.license_note.setText(note)
        self._update()

    def _on_format_changed(self) -> None:
        self.dtype_holder.setVisible(self.export_format() == "merged")
        self._update()

    def _ask_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, self.tr("Choose where to save exports"), str(self.parent_dir or "")
        )
        if folder:
            self.parent_dir = Path(folder)
            self._update()

    def _update(self) -> None:
        target = self.target_dir()
        self.target.setText(self.shown_path(target) if target else "—")
        self.target.setToolTip(str(target) if target else "")
        self.export.setEnabled(not self.busy and target is not None)
        for widget in (self.version, self.merged, self.adapter, self.dtype, self.change):
            widget.setEnabled(not self.busy)

    # --- running --------------------------------------------------------------------------

    def _on_export(self) -> None:
        version_id, target = self.version_id(), self.target_dir()
        if version_id is not None and target is not None:
            self.export_requested.emit(version_id, target, self.export_format(), self.dtype_value())

    def _on_cancel(self) -> None:
        self.cancel.setEnabled(False)
        self.cancel.setText(self.tr("Cancelling…"))
        self.cancel_requested.emit()

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.progress.setVisible(busy)
        self.cancel.setVisible(busy)
        self.cancel.setEnabled(True)
        self.cancel.setText(self.tr("Cancel"))
        self.export.setVisible(not busy)
        if busy:
            self.result.hide()
            self._busy_since = time.monotonic()
            self._tick()
            self._timer.start()
        else:
            self._timer.stop()
            self.status.setText("")
        self._update()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._busy_since
        message = (
            self.tr("Merging the model… %1")
            if self.export_format() == "merged"
            else self.tr("Copying the adapter… %1")
        )
        self.status.setText(message.replace("%1", text.duration(elapsed)))

    def show_status(self, message: str, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self.status.setText(f'<span style="color:{color}">{message}</span>')

    def show_result(self, folder: Path, record: ExportRecord) -> None:
        self._exported = folder
        size = sum((folder / name).stat().st_size for name in record.files)
        kind = self.tr("merged model") if record.format == "merged" else self.tr("LoRA adapter")
        self.result_path.setText(self.shown_path(folder))
        self.result_path.setToolTip(str(folder))
        self.result_detail.setText(
            self.tr("%1 of %2 · %3 files · %4")
            .replace("%1", kind)
            .replace("%2", record.version_id)
            .replace("%3", text.integer(len(record.files) + 1))
            .replace("%4", text.file_size(size))
        )
        self.result.show()
        self._update()  # the folder is taken now: suggest a new one

    def shown_path(self, path: Path) -> str:
        """Paths inside the project are shown relative to it; they are shorter."""
        root = self.project_root
        if root is not None and path.is_relative_to(root):
            return path.relative_to(root).as_posix()
        return str(path)

    def _open_folder(self) -> None:
        if self._exported is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._exported)))


def path_label() -> QLabel:
    """A label for a long path: it may be cut off rather than widen the page."""
    widget = label("", "Secondary")
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


def _indented(widget: QWidget) -> QWidget:
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(26, 0, 0, 4)
    row.addWidget(widget)
    return holder
