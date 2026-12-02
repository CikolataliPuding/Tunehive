"""What a dataset will look like to training, before training starts."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.datasets.formatting import DatasetFormat, prepare_dataset
from tunehive.core.datasets.loading import dataset_name_from_path, read_jsonl
from tunehive.core.datasets.splits import SplitSettings, SplitWarning, split_examples


class DatasetPreview(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    format: DatasetFormat
    num_rows: int
    version_id: str
    sample: list[dict[str, Any]]
    """The first rows as they are in the file, for display."""
    train_rows: int
    validation_rows: int
    dropped_duplicates: int
    warnings: list[SplitWarning]


def preview_dataset(
    path: Path,
    dataset_format: DatasetFormat | Literal["auto"] = "auto",
    split: SplitSettings | None = None,
    sample_size: int = 20,
) -> DatasetPreview:
    """Read, validate, format and split a dataset. Raises ``TunehiveError`` if invalid."""
    rows = read_jsonl(path)
    prepared = prepare_dataset(
        rows, name=dataset_name_from_path(path), dataset_format=dataset_format
    )
    result = split_examples(prepared.examples, split or SplitSettings())
    return DatasetPreview(
        name=prepared.name,
        format=prepared.format,
        num_rows=prepared.num_rows,
        version_id=prepared.version_id,
        sample=rows[:sample_size],
        train_rows=result.info.train_rows,
        validation_rows=result.info.validation_rows,
        dropped_duplicates=result.info.dropped_duplicates,
        warnings=result.info.warnings,
    )
