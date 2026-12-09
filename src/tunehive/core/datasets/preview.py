"""What a dataset will look like to training, before training starts."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.datasets.formatting import DatasetFormat, prepare_dataset
from tunehive.core.datasets.loading import dataset_name_from_path, load_rows
from tunehive.core.datasets.sources import FetchedDataset, read_provenance
from tunehive.core.datasets.splits import SplitSettings, SplitWarning, split_examples
from tunehive.core.privacy.masking import PersonalDataCheck, is_masked_copy, quick_check


class DatasetPreview(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    format: DatasetFormat
    num_rows: int
    version_id: str
    sample: list[dict[str, Any]]
    """The first rows (after column mapping), for display."""
    train_rows: int
    validation_rows: int
    dropped_duplicates: int
    warnings: list[SplitWarning]
    source: FetchedDataset | None = None
    """Where the file came from, if Tunehive fetched it (Hugging Face)."""
    personal_data: PersonalDataCheck | None = None
    """What looks like personal data in the first rows (counts only)."""


def preview_dataset(
    path: Path,
    dataset_format: DatasetFormat | Literal["auto"] = "auto",
    split: SplitSettings | None = None,
    sample_size: int = 20,
) -> DatasetPreview:
    """Read, validate, format and split a dataset. Raises ``TunehiveError`` if invalid."""
    loaded = load_rows(path)
    rows = loaded.rows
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
        warnings=_mapping_warnings(loaded.mapped_columns) + result.info.warnings,
        source=read_provenance(path),
        personal_data=quick_check(rows, masked_copy=is_masked_copy(path)),
    )


def _mapping_warnings(mapped: dict[str, str]) -> list[SplitWarning]:
    if not mapped:
        return []
    mapping = ", ".join(f"{source} → {target}" for target, source in mapped.items())
    return [SplitWarning(key="dataset.columns_mapped", params={"mapping": mapping})]
