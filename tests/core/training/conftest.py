from collections.abc import Callable
from pathlib import Path

import pytest

from tunehive.core.models.sources import ModelRef
from tunehive.core.training.config import LoraSettings, TrainingConfig

MakeConfig = Callable[..., TrainingConfig]


@pytest.fixture
def make_config(tiny_model_dir: Path, instructions_jsonl: Path, tmp_path: Path) -> MakeConfig:
    """Build a fast CPU config for the tiny model. Keyword arguments override fields."""

    def make(**overrides: object) -> TrainingConfig:
        values: dict[str, object] = {
            "actor": "u_test",
            "assistant_id": "maint-assistant",
            "run_id": "run1",
            "model": ModelRef(source="local", ref=str(tiny_model_dir)),
            "dataset_path": instructions_jsonl,
            "output_dir": tmp_path / "run",
            "device": "cpu",
            "lora": LoraSettings(r=4, alpha=8, target_modules=["c_attn"]),
            "max_steps": 4,
            "batch_size": 4,
            "max_length": 64,
            "progress_interval_seconds": 0.0,
        }
        values.update(overrides)
        return TrainingConfig.model_validate(values)

    return make
