"""The "Environment" window: the software Tunehive trains with on this computer."""

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.models.environment import EnvironmentInfo, detect_environment
from tunehive.studio import text
from tunehive.studio.tasks import run_in_background
from tunehive.studio.widgets import label


class EnvironmentDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, load: bool = True) -> None:
        super().__init__(parent)
        self.info: EnvironmentInfo | None = None
        self.setWindowTitle(self.tr("Environment"))
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(
            label(
                self.tr(
                    "The libraries Tunehive trains with on this computer. Every run records "
                    "these versions, so a version can be rebuilt with the same software."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        self.status = label(self.tr("Reading the environment…"), "Secondary", word_wrap=True)
        layout.addWidget(self.status)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(4)
        layout.addLayout(self.grid)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.copy = QPushButton(self.tr("Copy for a bug report"))
        self.copy.setEnabled(False)
        close = QPushButton(self.tr("Close"))
        close.setObjectName("Primary")
        buttons.addWidget(self.copy)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        close.clicked.connect(self.accept)
        self.copy.clicked.connect(self._copy)
        if load:
            run_in_background(detect_environment, self.show_info, self._failed)

    def show_info(self, info: EnvironmentInfo) -> None:
        self.info = info
        self.status.hide()
        self.copy.setEnabled(True)
        hw = info.hardware
        if hw.device == "cuda":
            device = hw.device_name or "CUDA"
            if hw.total_memory_bytes:
                device += ", " + text.gigabytes(hw.total_memory_bytes)
        elif hw.device == "mps":
            device = self.tr("Apple GPU (MPS)")
        else:
            device = self.tr("CPU only")
        yes, no = self.tr("Yes"), self.tr("No")
        rows: list[tuple[str, str]] = [
            ("Tunehive", info.tunehive_version),
            ("Python", info.python_version),
            (self.tr("System"), info.platform),
            (self.tr("Device"), device),
            (self.tr("PyTorch CUDA build"), info.torch_cuda or self.tr("none (CPU build)")),
            ("cuDNN", info.cudnn or "—"),
            (self.tr("QLoRA (4-bit) possible"), yes if info.qlora else no),
            (self.tr("FlashAttention 2 possible"), yes if info.flash_attention else no),
        ]
        rows += [
            (name, version or self.tr("not installed")) for name, version in info.libraries.items()
        ]
        for row, (name, value) in enumerate(rows):
            self.grid.addWidget(label(name, "Secondary"), row, 0)
            self.grid.addWidget(label(value), row, 1)

    def _failed(self, exc: Exception) -> None:
        self.status.setObjectName("ErrorText")
        self.status.setText(text.exception_message(exc))

    def _copy(self) -> None:
        if self.info is not None:
            QGuiApplication.clipboard().setText(self.info.as_text())
