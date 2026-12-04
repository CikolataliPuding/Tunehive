"""The "Advanced settings" of a training run: expert knobs, hidden until asked for.

Every value maps one to one onto :class:`~tunehive.core.training.config.AdvancedSettings`;
the defaults are what Tunehive does without them.
"""

from typing import cast

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.training.config import AdvancedSettings
from tunehive.protocol.jobs import Attention, Optimizer, Scheduler
from tunehive.studio.widgets import label


class AdvancedPanel(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addWidget(
            label(
                self.tr(
                    "For experienced users. The defaults are what Tunehive does anyway; every "
                    "change is saved with the run, so it can be repeated exactly."
                ),
                "Secondary",
                word_wrap=True,
            )
        )
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(8)

        self.scheduler = QComboBox()
        for name, title in (
            ("linear", self.tr("Linear decay")),
            ("cosine", self.tr("Cosine")),
            ("constant", self.tr("Constant")),
            ("constant_with_warmup", self.tr("Constant after warmup")),
        ):
            self.scheduler.addItem(title, name)
        self.scheduler.setToolTip(self.tr("How the learning rate changes during training."))
        self.warmup = QDoubleSpinBox()
        self.warmup.setRange(0, 50)
        self.warmup.setDecimals(0)
        self.warmup.setSuffix(" %")
        self.warmup.setToolTip(
            self.tr("The learning rate rises from 0 over this share of the steps.")
        )
        self.weight_decay = QDoubleSpinBox()
        self.weight_decay.setRange(0, 1)
        self.weight_decay.setDecimals(3)
        self.weight_decay.setSingleStep(0.01)
        self.max_grad_norm = QDoubleSpinBox()
        self.max_grad_norm.setRange(0.1, 100)
        self.max_grad_norm.setDecimals(1)
        self.max_grad_norm.setSingleStep(0.1)
        self.max_grad_norm.setToolTip(self.tr("Gradients larger than this are scaled down."))
        self.optimizer = QComboBox()
        for name, title in (
            ("default", self.tr("Automatic (AdamW)")),
            ("adamw_torch", self.tr("AdamW")),
            ("adamw_8bit", self.tr("AdamW 8-bit (less memory, NVIDIA)")),
            ("paged_adamw_8bit", self.tr("Paged AdamW 8-bit (least memory, NVIDIA)")),
            ("adafactor", self.tr("Adafactor (less memory)")),
        ):
            self.optimizer.addItem(title, name)
        self.completion_only = QCheckBox(self.tr("Learn from the answers only"))
        self.completion_only.setToolTip(
            self.tr(
                "The model learns to write the answers, not to repeat the questions. Usually "
                "better; turn off only for plain text."
            )
        )
        self.packing = QCheckBox(self.tr("Pack short examples together (faster)"))
        self.neftune = QDoubleSpinBox()
        self.neftune.setRange(0, 20)
        self.neftune.setDecimals(1)
        self.neftune.setSpecialValueText(self.tr("Off"))
        self.neftune.setToolTip(
            self.tr("Noise on the embeddings while training (NEFTune); 5 is a common value.")
        )
        self.attention = QComboBox()
        for name, title in (
            ("auto", self.tr("Automatic")),
            ("sdpa", self.tr("PyTorch SDPA")),
            ("eager", self.tr("Eager (slowest, most compatible)")),
            ("flash_attention_2", self.tr("FlashAttention 2 (needs flash-attn)")),
        ):
            self.attention.addItem(title, name)
        self.rslora = QCheckBox(self.tr("Rank-stabilized LoRA (rsLoRA)"))
        self.rslora.setToolTip(self.tr("Steadier training at high LoRA ranks."))
        self.dora = QCheckBox(self.tr("DoRA (often a little better, slower)"))
        self.early_stopping = QSpinBox()
        self.early_stopping.setRange(0, 20)
        self.early_stopping.setSpecialValueText(self.tr("Off"))
        self.early_stopping.setToolTip(
            self.tr(
                "Stop when the validation loss has not improved for this many validation "
                "passes. Needs a validation split."
            )
        )
        rows: list[tuple[str, QWidget]] = [
            (self.tr("Learning rate schedule"), self.scheduler),
            (self.tr("Warmup"), self.warmup),
            (self.tr("Weight decay"), self.weight_decay),
            (self.tr("Gradient clipping"), self.max_grad_norm),
            (self.tr("Optimizer"), self.optimizer),
            (self.tr("Loss"), self.completion_only),
            (self.tr("Packing"), self.packing),
            (self.tr("NEFTune noise"), self.neftune),
            (self.tr("Attention"), self.attention),
            (self.tr("LoRA variant"), self.rslora),
            ("", self.dora),
            (self.tr("Early stopping"), self.early_stopping),
        ]
        for title, widget in rows:
            form.addRow(title, widget)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.reset = QPushButton(self.tr("Back to defaults"))
        buttons.addWidget(self.reset)
        layout.addLayout(buttons)

        self.set_settings(AdvancedSettings())
        for combo in (self.scheduler, self.optimizer, self.attention):
            combo.currentIndexChanged.connect(self.changed)
        for spin in (self.warmup, self.weight_decay, self.max_grad_norm, self.neftune):
            spin.valueChanged.connect(self.changed)
        self.early_stopping.valueChanged.connect(self.changed)
        for box in (self.completion_only, self.packing, self.rslora, self.dora):
            box.toggled.connect(self.changed)
        self.reset.clicked.connect(self._reset)

    def _reset(self) -> None:
        self.set_settings(AdvancedSettings())
        self.changed.emit()

    def set_settings(self, settings: AdvancedSettings) -> None:
        widgets: list[QWidget] = [
            self.scheduler,
            self.warmup,
            self.weight_decay,
            self.max_grad_norm,
            self.optimizer,
            self.completion_only,
            self.packing,
            self.neftune,
            self.attention,
            self.rslora,
            self.dora,
            self.early_stopping,
        ]
        for widget in widgets:
            widget.blockSignals(True)
        self.scheduler.setCurrentIndex(max(0, self.scheduler.findData(settings.lr_scheduler)))
        self.warmup.setValue(round(settings.warmup_ratio * 100))
        self.weight_decay.setValue(settings.weight_decay)
        self.max_grad_norm.setValue(settings.max_grad_norm)
        self.optimizer.setCurrentIndex(max(0, self.optimizer.findData(settings.optimizer)))
        self.completion_only.setChecked(settings.completion_only_loss)
        self.packing.setChecked(settings.packing)
        self.neftune.setValue(settings.neftune_noise_alpha or 0)
        self.attention.setCurrentIndex(max(0, self.attention.findData(settings.attention)))
        self.rslora.setChecked(settings.use_rslora)
        self.dora.setChecked(settings.use_dora)
        self.early_stopping.setValue(settings.early_stopping_patience or 0)
        for widget in widgets:
            widget.blockSignals(False)

    def settings(self) -> AdvancedSettings:
        return AdvancedSettings(
            lr_scheduler=cast(Scheduler, self.scheduler.currentData()),
            warmup_ratio=self.warmup.value() / 100,
            weight_decay=self.weight_decay.value(),
            max_grad_norm=self.max_grad_norm.value(),
            optimizer=cast(Optimizer, self.optimizer.currentData()),
            completion_only_loss=self.completion_only.isChecked(),
            packing=self.packing.isChecked(),
            neftune_noise_alpha=self.neftune.value() or None,
            attention=cast(Attention, self.attention.currentData()),
            use_rslora=self.rslora.isChecked(),
            use_dora=self.dora.isChecked(),
            early_stopping_patience=self.early_stopping.value() or None,
        )

    def changed_count(self) -> int:
        """How many settings differ from the defaults (shown on the toggle)."""
        current = self.settings().model_dump()
        return sum(1 for k, v in AdvancedSettings().model_dump().items() if current[k] != v)
