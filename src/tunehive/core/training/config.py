"""Training configuration. Paths in here stay local: they never go into events."""

import math
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.datasets.splits import SplitSettings
from tunehive.core.models.sources import ModelRef
from tunehive.protocol.events import Id
from tunehive.protocol.jobs import (
    AdvancedTraining,
)


def _new_run_id() -> str:
    return uuid.uuid4().hex[:12]


class LoraSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    r: int = Field(default=16, ge=1, le=1024)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: list[str] | Literal["all-linear"] = "all-linear"


# The expert settings travel to training servers too, so they live in the protocol.
AdvancedSettings = AdvancedTraining


class ValidationSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    path: Path | None = None
    """A separate validation file. If not set, part of the dataset is held out."""
    split: SplitSettings = Field(default_factory=SplitSettings)
    passes: int = Field(default=10, ge=1, le=100)
    """Validation passes per run, evenly spaced; the last one is at the end. 1 = end only."""


class TrainingConfig(BaseModel):
    """Everything needed to start (and later re-run) one training run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor: Id = "local"
    assistant_id: Id
    run_id: Id = Field(default_factory=_new_run_id)

    model: ModelRef
    dataset_path: Path
    dataset_format: Literal["auto", "instruction", "chat"] = "auto"
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    output_dir: Path

    method: Literal["lora", "qlora"] = "lora"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    lora: LoraSettings = Field(default_factory=LoraSettings)
    advanced: AdvancedSettings = Field(default_factory=AdvancedSettings)

    learning_rate: float = Field(default=2e-4, gt=0)
    num_epochs: float = Field(default=1.0, gt=0)
    max_steps: int | None = Field(default=None, ge=1)
    """If set, overrides ``num_epochs``."""
    batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    max_length: int = Field(default=512, ge=8)
    seed: int = 42
    gradient_checkpointing: bool = True
    """Recompute activations in the backward pass: much less memory, ~30% slower."""

    progress_interval_seconds: float = Field(default=5.0, ge=0)
    """Minimum time between ``training.progress`` events."""

    def total_steps(self, num_rows: int) -> int:
        if self.max_steps is not None:
            return self.max_steps
        rows_per_step = self.batch_size * self.gradient_accumulation_steps
        steps_per_epoch = max(1, math.ceil(num_rows / rows_per_step))
        return max(1, math.ceil(steps_per_epoch * self.num_epochs))

    def hyperparameters(self) -> dict[str, bool | int | float | str]:
        """Scalar hyperparameters, safe to share in events."""
        targets = self.lora.target_modules
        values: dict[str, bool | int | float | str] = {
            "lora_r": self.lora.r,
            "lora_alpha": self.lora.alpha,
            "lora_dropout": self.lora.dropout,
            "lora_target_modules": targets if isinstance(targets, str) else ",".join(targets),
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_length": self.max_length,
            "seed": self.seed,
            "gradient_checkpointing": self.gradient_checkpointing,
        }
        if self.max_steps is not None:
            values["max_steps"] = self.max_steps
        advanced = self.advanced
        for name, default in AdvancedSettings().model_dump().items():
            value = getattr(advanced, name)
            if value != default and value is not None:
                values[name] = value  # only what differs, so old runs read the same
        return values
