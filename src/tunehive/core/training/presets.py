"""Fast / Balanced / Best quality: training settings chosen for the user.

A preset turns into concrete settings for this dataset and this hardware: QLoRA on an
NVIDIA GPU (LoRA elsewhere), a max length that keeps 95% of the examples whole, and
the largest batch the memory estimate says fits. Developer mode shows and edits the
same values directly; a preset never hides what a run actually used, because the run
record stores the concrete settings.
"""

import math
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.vram import MemoryEstimate
from tunehive.core.training.config import AdvancedSettings

Preset = Literal["fast", "balanced", "best"]
PRESETS: tuple[Preset, ...] = ("fast", "balanced", "best")
BATCH_SIZES = (8, 4, 2, 1)
CPU_BATCH_SIZES = (4, 2, 1)
MIN_LENGTH, MAX_LENGTH, LENGTH_STEP = 128, 2048, 64
SMALL_DATASET = 200
"""Fewer examples than this get one more epoch: there is little to learn from."""

Estimator = Callable[[str, int, int, int], MemoryEstimate | None]
"""(method, lora_r, batch_size, max_length) -> memory estimate, or None if unknown."""


class PresetSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["lora", "qlora"]
    num_epochs: float
    batch_size: int
    max_length: int
    learning_rate: float
    lora_r: int
    gradient_checkpointing: bool
    advanced: AdvancedSettings


_BASE: dict[Preset, dict[str, object]] = {
    "fast": {"num_epochs": 1.0, "learning_rate": 2e-4, "lora_r": 8},
    "balanced": {"num_epochs": 2.0, "learning_rate": 2e-4, "lora_r": 16},
    "best": {"num_epochs": 3.0, "learning_rate": 1e-4, "lora_r": 32},
}
_ADVANCED: dict[Preset, AdvancedSettings] = {
    "fast": AdvancedSettings(),
    "balanced": AdvancedSettings(lr_scheduler="cosine", warmup_ratio=0.05),
    "best": AdvancedSettings(
        lr_scheduler="cosine", warmup_ratio=0.1, use_rslora=True, early_stopping_patience=3
    ),
}


def preset_max_length(lengths: LengthStats | None, fallback: int = 512) -> int:
    """A max length that keeps 95% of the examples whole, rounded up to a step."""
    if lengths is None or not lengths.count:
        return fallback
    needed = lengths.needed_for(0.95)
    rounded = math.ceil(needed / LENGTH_STEP) * LENGTH_STEP
    return max(MIN_LENGTH, min(MAX_LENGTH, rounded))


def choose_preset(
    preset: Preset,
    hardware: HardwareInfo | None,
    lengths: LengthStats | None,
    num_rows: int,
    estimate: Estimator | None = None,
) -> PresetSettings:
    base = _BASE[preset]
    cuda = hardware is not None and hardware.device == "cuda"
    method: Literal["lora", "qlora"] = "qlora" if cuda else "lora"
    epochs = float(str(base["num_epochs"]))
    if 0 < num_rows < SMALL_DATASET:
        epochs += 1
    lora_r = int(str(base["lora_r"]))
    max_length = preset_max_length(lengths)
    # Without a CUDA GPU there is no memory limit to check; keep the batch modest.
    candidates = BATCH_SIZES if cuda else CPU_BATCH_SIZES
    batch = candidates[-1]
    for candidate in candidates:
        result = estimate(method, lora_r, candidate, max_length) if estimate else None
        if result is None or result.verdict in ("fits", "unknown"):
            batch = candidate
            break
    return PresetSettings(
        method=method,
        num_epochs=epochs,
        batch_size=batch,
        max_length=max_length,
        learning_rate=float(str(base["learning_rate"])),
        lora_r=lora_r,
        gradient_checkpointing=True,
        advanced=_ADVANCED[preset],
    )
