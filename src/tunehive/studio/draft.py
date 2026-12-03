"""The run being set up in the wizard. No Qt here, so it is easy to test."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.datasets.preview import DatasetPreview
from tunehive.core.models.catalog import ModelInfo
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef
from tunehive.core.models.vram import MemoryEstimate, estimate_training_memory
from tunehive.core.training.config import AdvancedSettings

SSH_PREFIX = "ssh:"
"""``RunDraft.target`` of a server reached over SSH: ``ssh:<host>``."""

Missing = Literal["dataset", "model", "remote_model", "server", "server_model"]


def ssh_target(host: str) -> str:
    return SSH_PREFIX + host


def ssh_host(target: str | None) -> str | None:
    """The SSH host of a target, or None for this computer or a Hub server."""
    if target is not None and target.startswith(SSH_PREFIX):
        return target[len(SSH_PREFIX) :]
    return None


@dataclass
class RunDraft:
    dataset_path: Path | None = None
    preview: DatasetPreview | None = None
    model_ref: ModelRef | None = None
    model: ModelInfo | None = None
    method: Literal["lora", "qlora"] = "qlora"
    num_epochs: float = 3.0
    batch_size: int = 4
    max_length: int = 512
    learning_rate: float = 2e-4
    lora_r: int = 16
    gradient_checkpointing: bool = True
    advanced: AdvancedSettings = field(default_factory=AdvancedSettings)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    lengths: LengthStats | None = None
    """Token counts of the examples with the chosen model's tokenizer."""
    lengths_for: tuple[str, str] | None = None
    """The (dataset, model) that ``lengths`` was measured for."""
    lengths_state: Literal["none", "measuring", "ready", "failed"] = "none"
    target: str | None = None
    """Where to train: None for this computer, ``ssh:<host>`` for your own server over
    SSH, else a team training server's worker ID (through the Hub)."""
    target_hardware: HardwareInfo | None = None
    """The training server's hardware, for the memory estimate."""
    target_ready: bool = True
    """False while a server reached over SSH is not checked (or can't train yet)."""
    target_model_ready: bool = True
    """False while that server lacks the base model (or it is not checked yet)."""

    def adapt_to(self, hardware: HardwareInfo | None) -> None:
        """QLoRA needs CUDA; elsewhere fall back to LoRA."""
        if hardware is not None and hardware.device != "cuda" and self.method == "qlora":
            self.method = "lora"

    def missing(self) -> list[Missing]:
        missing: list[Missing] = []
        if self.preview is None or self.dataset_path is None:
            missing.append("dataset")
        if self.model is None or self.model_ref is None:
            missing.append("model")
        elif self.target is not None and self.model_ref.source != "hf":
            missing.append("remote_model")
        if self.target is not None and not self.target_ready:
            missing.append("server")
        elif self.target is not None and "model" not in missing and not self.target_model_ready:
            missing.append("server_model")
        return missing

    def training_hardware(self, local: HardwareInfo | None) -> HardwareInfo | None:
        """The hardware the run will use: this computer's, or the chosen server's."""
        return self.target_hardware if self.target is not None else local

    def lengths_key(self) -> tuple[str, str] | None:
        """What the token counts depend on: the dataset file and the exact model."""
        if self.dataset_path is None or self.model is None:
            return None
        resolved = self.model.resolved
        return str(self.dataset_path.resolve()), f"{resolved.load_from}@{resolved.revision}"

    def estimate(self, hardware: HardwareInfo | None) -> MemoryEstimate | None:
        if self.model is None or hardware is None:
            return None
        return estimate_training_memory(
            self.model.shape,
            method=self.method,
            lora_r=self.lora_r,
            batch_size=self.batch_size,
            max_length=self.max_length,
            gradient_checkpointing=self.gradient_checkpointing,
            hardware=hardware,
            optimizer=self.advanced.optimizer,
        )

    def recipe(self) -> dict[str, Any]:
        """A recipe for ``Project.prepare_run`` (the project adds the run-specific fields)."""
        if self.dataset_path is None or self.model_ref is None or self.preview is None:
            raise ValueError("the draft needs a dataset and a model first")
        return {
            "model": self.model_ref.model_dump(),
            "dataset_path": str(self.dataset_path.resolve()),
            "dataset_format": self.preview.format,
            "method": self.method,
            "device": self.device,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "learning_rate": self.learning_rate,
            "gradient_checkpointing": self.gradient_checkpointing,
            "lora": {"r": self.lora_r, "alpha": 2 * self.lora_r},
            "advanced": self.advanced.model_dump(),
        }
