"""Run records: everything needed to reproduce a run, stored next to its outputs."""

from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.datasets.sources import FetchedDataset
from tunehive.core.datasets.splits import SplitInfo
from tunehive.core.models.hardware import Device
from tunehive.core.training.config import TrainingConfig

RUN_RECORD_FILE = "run.json"

_TRACKED_LIBRARIES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "bitsandbytes",
)


class DatasetRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    format: str
    version_id: str
    template_id: str
    num_rows: int
    source: FetchedDataset | None = None
    """Where the file came from, if Tunehive fetched it from the Hugging Face Hub."""


class BaseModelRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    source: str
    revision: str | None
    license: str | None


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    record_version: Literal[1] = 1
    status: Literal["finished", "cancelled"]
    config: TrainingConfig
    dataset: DatasetRecord
    split: SplitInfo | None = None
    """None in records written before validation splits existed."""
    base_model: BaseModelRecord
    device: Device
    total_steps: int
    completed_steps: int
    final_loss: float | None
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    peak_memory_bytes: int | None
    """Peak GPU memory reserved by PyTorch (CUDA only)."""
    started_at: AwareDatetime
    ended_at: AwareDatetime
    library_versions: dict[str, str]


def library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def write_run_record(record: RunRecord, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RUN_RECORD_FILE
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return path


def read_run_record(output_dir: Path) -> RunRecord:
    return RunRecord.model_validate_json((output_dir / RUN_RECORD_FILE).read_text(encoding="utf-8"))


def utc_now() -> datetime:
    return datetime.now(UTC)
