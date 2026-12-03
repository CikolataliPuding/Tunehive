"""Exporting an assistant version for use outside Tunehive.

Only versions can be exported, never bare runs, so every exported model stays
traceable to its data, run and evaluation. Two formats:

* ``adapter``: the LoRA adapter and tokenizer, to load on top of the base model.
* ``merged``: the adapter merged into a 16-bit copy of the base model, one standalone
  model. Merging runs on the CPU, so it does not need GPU memory.

Every export gets a ``README.md`` model card (numbers only, never data or eval
questions) and ``tunehive_export.json`` with SHA-256 hashes of all files.
"""

import hashlib
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tunehive.core.assistants.project import Assistant, Project
from tunehive.core.assistants.versions import (
    ADAPTER_WEIGHTS,
    VersionRecord,
    get_version,
    version_adapter_dir,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.export.model_card import render_model_card
from tunehive.core.fileio import write_model_json
from tunehive.core.training.record import BaseModelRecord, read_run_record

ExportFormat = Literal["adapter", "merged"]
ExportDtype = Literal["bfloat16", "float16", "float32"]

EXPORT_RECORD = "tunehive_export.json"
MODEL_CARD = "README.md"


class ExportRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    export_version: Literal[1] = 1
    format: ExportFormat
    dtype: ExportDtype | None
    """Weights dtype of a merged export; None for adapter exports."""
    assistant_id: str
    version_id: str
    run_id: str
    base_model: BaseModelRecord
    adapter_sha256: str
    exported_at: AwareDatetime
    exported_by: str
    tunehive_version: str
    files: dict[str, str]
    """Relative path -> SHA-256 of every exported file except this record."""


def export_version(
    project: Project,
    assistant_id: str,
    version_id: str,
    out_dir: Path,
    *,
    export_format: ExportFormat = "merged",
    dtype: ExportDtype = "bfloat16",
    actor: str,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> ExportRecord:
    """Export a version into ``out_dir`` (new or empty).

    Checks ``cancel_requested`` between steps and raises ``JobCancelledError``; a
    cancelled or failed export leaves no partial folder behind.
    """
    from tunehive.core.jobs.child import JobCancelledError

    def check_cancel() -> None:
        if cancel_requested():
            raise JobCancelledError

    assistant = project.get_assistant(assistant_id)
    version = get_version(project, assistant_id, version_id)
    if version.run_id is None or version.adapter_sha256 is None:
        # A documents-only version is the base model plus documents: nothing to export.
        raise TunehiveError("version.no_adapter", version_id=version_id)
    adapter_dir = version_adapter_dir(project, version)
    if _sha256_file(adapter_dir / ADAPTER_WEIGHTS) != version.adapter_sha256:
        raise TunehiveError("export.adapter_changed", version_id=version_id)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise TunehiveError("export.target_not_empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        check_cancel()
        if export_format == "adapter":
            _copy_adapter(adapter_dir, out_dir)
        else:
            _merge(project, version, adapter_dir, out_dir, dtype, check_cancel)
        check_cancel()
        card = render_model_card(
            assistant, version, export_format, dtype if export_format == "merged" else None
        )
        (out_dir / MODEL_CARD).write_text(card, encoding="utf-8")
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    record = ExportRecord(
        format=export_format,
        dtype=dtype if export_format == "merged" else None,
        assistant_id=assistant_id,
        version_id=version_id,
        run_id=version.run_id,
        base_model=version.base_model,
        adapter_sha256=version.adapter_sha256,
        exported_at=datetime.now(UTC),
        exported_by=actor,
        tunehive_version=metadata.version("tunehive"),
        files={
            path.relative_to(out_dir).as_posix(): _sha256_file(path)
            for path in sorted(out_dir.rglob("*"))
            if path.is_file()
        },
    )
    write_model_json(out_dir / EXPORT_RECORD, record)
    return record


def _copy_adapter(adapter_dir: Path, out_dir: Path) -> None:
    for path in adapter_dir.iterdir():
        if path.is_file() and path.name != MODEL_CARD:  # PEFT writes its own empty card
            shutil.copy2(path, out_dir / path.name)


def _merge(
    project: Project,
    version: VersionRecord,
    adapter_dir: Path,
    out_dir: Path,
    dtype: ExportDtype,
    check_cancel: Callable[[], None],
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
    base = version.base_model
    if base.source == "local":
        assert version.run_id is not None  # only trained versions are exported
        config = read_run_record(project.runs_dir(version.assistant_id) / version.run_id).config
        load_from, revision = config.model.ref, None
    else:
        load_from, revision = base.model_id, base.revision

    # Always the 16-bit base, also for QLoRA: merging into 4-bit weights would lose
    # precision, and a 4-bit merged model could not be loaded without bitsandbytes.
    model = AutoModelForCausalLM.from_pretrained(
        load_from,
        revision=revision,
        dtype=getattr(torch, dtype),
        device_map={"": "cpu"},
        use_safetensors=True,
    )
    check_cancel()
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    check_cancel()
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    del merged, model


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = ["Assistant", "ExportFormat", "ExportRecord", "export_version"]
