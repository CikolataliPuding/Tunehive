"""Where datasets come from: a local file, or the Hugging Face Hub.

Training always reads a local file. A Hugging Face dataset is fetched once, on an
explicit user action, into the project's ``data/`` folder as Parquet, next to a
``.source.json`` that records the repository, the exact commit and the license. The
content hash (dataset version) is then computed from that local copy like any other
file, so a version stays reproducible even if the dataset changes upstream. An
offline dataset repository (Phase 4) is another source with the same interface.
"""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json

DATA_DIR = "data"
SOURCE_SUFFIX = ".source.json"
_REPO_ID = r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class DatasetRef(BaseModel):
    """A dataset as the user selected it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["local", "hf"] = "local"
    ref: str = Field(min_length=1, max_length=500)
    """A local file, or a Hugging Face repository id for ``source='hf'``."""
    split: str = Field(default="train", pattern=_NAME, max_length=100)
    config: str | None = Field(default=None, pattern=_NAME, max_length=100)
    """The dataset's configuration (subset), if it has several."""
    revision: str | None = Field(default=None, max_length=100)


class FetchedDataset(BaseModel):
    """Provenance of a fetched dataset, saved next to the local copy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    source: Literal["hf"]
    repo_id: str
    config: str | None
    split: str
    revision: str | None
    """The exact commit that was downloaded, when the Hub reported one."""
    license: str | None
    num_rows: int
    fetched_at: AwareDatetime
    file: str
    """The local copy's file name (in the same folder)."""


Loader = Callable[[DatasetRef], Any]
"""Returns a ``datasets.Dataset`` for a reference; replaceable in tests."""
InfoReader = Callable[[str, str | None], tuple[str | None, str | None]]
"""Returns (resolved commit, license) for a repository and revision."""


def fetch_dataset(
    ref: DatasetRef,
    data_dir: Path,
    *,
    loader: Loader | None = None,
    info: InfoReader | None = None,
) -> Path:
    """The local file to train on: the file itself, or a fresh copy of a Hub dataset.

    Downloads only for ``source='hf'``; call it only when the user asked for it.
    """
    if ref.source == "local":
        path = Path(ref.ref)
        if not path.is_file():
            raise TunehiveError("dataset.file_not_found")
        return path
    if not re.match(_REPO_ID, ref.ref):
        raise TunehiveError("dataset.hf_not_found", repo_id=ref.ref)

    commit, license_value = (info or _hub_info)(ref.ref, ref.revision)
    dataset = (loader or _load_from_hub)(
        ref.model_copy(update={"revision": commit or ref.revision})
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    stem = "--".join(part for part in (ref.ref.replace("/", "--"), ref.config, ref.split) if part)
    target = data_dir / f"{stem}.parquet"
    partial = target.with_name(target.name + ".partial")
    dataset.to_parquet(str(partial))
    partial.replace(target)
    write_model_json(
        data_dir / f"{stem}{SOURCE_SUFFIX}",
        FetchedDataset(
            source="hf",
            repo_id=ref.ref,
            config=ref.config,
            split=ref.split,
            revision=commit or ref.revision,
            license=license_value,
            num_rows=len(dataset),
            fetched_at=datetime.now(UTC),
            file=target.name,
        ),
    )
    return target


def read_provenance(path: Path) -> FetchedDataset | None:
    """Where a dataset file came from, if Tunehive fetched it."""
    source = path.with_name(path.stem + SOURCE_SUFFIX)
    if not source.is_file():
        return None
    return FetchedDataset.model_validate_json(source.read_text(encoding="utf-8"))


def _hub_info(repo_id: str, revision: str | None) -> tuple[str | None, str | None]:
    from huggingface_hub import dataset_info
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    try:
        info = dataset_info(repo_id, revision=revision)
    except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
        raise TunehiveError("dataset.hf_not_found", repo_id=repo_id) from exc
    except Exception as exc:
        raise TunehiveError("dataset.hf_unavailable") from exc
    license_value = info.card_data.get("license") if info.card_data else None
    if isinstance(license_value, list):
        license_value = ",".join(str(item) for item in license_value)
    return info.sha, license_value if isinstance(license_value, str) else None


def _load_from_hub(ref: DatasetRef) -> Any:
    # datasets 4+ never runs dataset loading scripts: only data files are read.
    from datasets import load_dataset

    try:
        return load_dataset(ref.ref, name=ref.config, split=ref.split, revision=ref.revision)
    except ValueError as exc:
        if "split" in str(exc).lower():
            raise TunehiveError("dataset.hf_split_not_found", split=ref.split) from exc
        raise TunehiveError("dataset.hf_unavailable") from exc
    except Exception as exc:
        raise TunehiveError("dataset.hf_unavailable") from exc
