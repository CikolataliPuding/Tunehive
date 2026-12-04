"""Training runs on a team server: submit, follow, fetch the result.

A remote run lives in the local project like any other run: ``config.json`` holds
the local settings, and ``remote.json`` notes the Hub job. Its events arrive through
the Hub and are stored in the local event log, so the run list, the training view and
the audit trail treat it like a local run. When the job has finished, the result
(adapter, run record, log) is downloaded, its hash checked, and unpacked into the run
folder; from then on evaluation and versions work as for a local run.
"""

import hashlib
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tunehive.core.datasets.loading import dataset_name_from_path
from tunehive.core.datasets.sources import read_provenance
from tunehive.core.datasets.splits import SplitSettings
from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.fileio import write_model_json
from tunehive.core.models.sources import ModelRef, model_on_server
from tunehive.core.sync.client import HubClient
from tunehive.core.training.config import LoraSettings, TrainingConfig, ValidationSettings
from tunehive.core.training.process import CONFIG_FILE
from tunehive.core.training.record import RUN_RECORD_FILE, RunRecord
from tunehive.core.training.types import ADAPTER_DIR
from tunehive.protocol.events import Event
from tunehive.protocol.jobs import (
    TERMINAL_STATES,
    AdvancedTraining,
    JobInfo,
    JobRequest,
    RemoteModel,
    RemoteTraining,
    is_run_event,
)

REMOTE_FILE = "remote.json"
RESULT_FILES = frozenset({RUN_RECORD_FILE, "train.log"})
"""Files of a result archive besides the adapter folder; nothing else is unpacked."""
MAX_RESULT_ENTRY = 8 * 1024**3


class RemoteRun(BaseModel):
    """Which Hub job a local run is, saved as ``remote.json`` in the run folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    job_id: str
    hub_url: str
    worker_name: str | None = None
    submitted_at: AwareDatetime
    fetched: bool = False
    """True once the result is in the run folder."""
    events_after: int = 0
    """Hub sequence number of the last event already stored locally."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def remote_training(config: TrainingConfig, dataset_sha256: str) -> RemoteTraining:
    """The settings a worker needs, without local paths. Raises for what can't run remotely."""
    if config.model.source != "hf":
        raise TunehiveError("job.local_model")
    if config.validation.path is not None:
        raise TunehiveError("job.validation_file")
    suffix = config.dataset_path.suffix.lower()
    if suffix not in (".jsonl", ".csv", ".parquet"):
        raise TunehiveError("dataset.unsupported_format", suffix=suffix)
    targets = config.lora.target_modules
    return RemoteTraining.model_validate(
        {
            "model": RemoteModel(model_id=config.model.ref, revision=config.model.revision),
            "dataset_name": dataset_name_from_path(config.dataset_path),
            "dataset_sha256": dataset_sha256,
            "dataset_suffix": suffix,
            "dataset_format": config.dataset_format,
            "validation": config.validation.enabled,
            "validation_passes": config.validation.passes,
            "split_seed": config.validation.split.seed,
            "method": config.method,
            "lora_r": config.lora.r,
            "lora_alpha": config.lora.alpha,
            "lora_dropout": config.lora.dropout,
            "lora_target_modules": targets,
            "learning_rate": config.learning_rate,
            "num_epochs": config.num_epochs,
            "max_steps": config.max_steps,
            "batch_size": config.batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "max_length": config.max_length,
            "seed": config.seed,
            "gradient_checkpointing": config.gradient_checkpointing,
            "advanced": None if config.advanced == AdvancedTraining() else config.advanced,
        }
    )


def server_training_config(
    ids: tuple[str, str, str],
    training: RemoteTraining,
    job_dir: Path,
    dataset: Path,
    models_dir: Path | None = None,
) -> TrainingConfig:
    """The training config on the server that trains a run (paths on that server).

    ``ids`` is ``(actor, assistant_id, run_id)``. Used by the Hub worker and by the
    runner of a run started over SSH.
    """
    actor, assistant_id, run_id = ids
    t = training
    return TrainingConfig(
        actor=actor,
        assistant_id=assistant_id,
        run_id=run_id,
        model=server_model_ref(t.model, models_dir),
        dataset_path=dataset,
        dataset_format=t.dataset_format,
        validation=ValidationSettings(
            enabled=t.validation, passes=t.validation_passes, split=SplitSettings(seed=t.split_seed)
        ),
        output_dir=job_dir / "run",
        method=t.method,
        lora=LoraSettings(
            r=t.lora_r,
            alpha=t.lora_alpha,
            dropout=t.lora_dropout,
            target_modules=t.lora_target_modules,
        ),
        learning_rate=t.learning_rate,
        num_epochs=t.num_epochs,
        max_steps=t.max_steps,
        batch_size=t.batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        max_length=t.max_length,
        seed=t.seed,
        gradient_checkpointing=t.gradient_checkpointing,
        advanced=t.advanced or AdvancedTraining(),
    )


def server_model_ref(model: RemoteModel, models_dir: Path | None) -> ModelRef:
    """The run's model, from the server's models folder if it has it there."""
    return model_on_server(model.model_id, model.revision, models_dir)


def dataset_file_name(training: RemoteTraining) -> str:
    """``<dataset name><suffix>``: the name shows up in events, so keep it readable."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", training.dataset_name or "dataset").strip("-.")
    return f"{name or 'dataset'}{training.dataset_suffix}"


def submit_run(
    client: HubClient,
    config: TrainingConfig,
    worker_id: str | None = None,
    on_status: Callable[[str], None] | None = None,
) -> JobInfo:
    """Upload the dataset if the Hub doesn't have it yet, then queue the run.

    Writes the run's ``config.json`` and ``remote.json`` into ``config.output_dir``.
    ``on_status`` gets "hashing", "uploading" and "submitting".
    """
    status = on_status or (lambda _step: None)
    if not config.dataset_path.is_file():
        raise TunehiveError("dataset.file_not_found")
    status("hashing")
    sha = file_sha256(config.dataset_path)
    training = remote_training(config, sha)
    if not client.dataset_status(sha, training.dataset_suffix).present:
        status("uploading")
        client.upload_dataset(config.dataset_path, sha)
    status("submitting")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / CONFIG_FILE).write_text(config.model_dump_json(indent=2), encoding="utf-8")
    job = client.submit_job(
        JobRequest(
            assistant_id=config.assistant_id,
            run_id=config.run_id,
            training=training,
            worker_id=worker_id,
        )
    )
    save_remote(
        config.output_dir,
        RemoteRun(
            job_id=job.job_id,
            hub_url=client.connection.url,
            worker_name=job.worker_name,
            submitted_at=datetime.now(UTC),
        ),
    )
    return job


def read_remote(run_dir: Path) -> RemoteRun | None:
    path = run_dir / REMOTE_FILE
    if not path.is_file():
        return None
    return RemoteRun.model_validate_json(path.read_text(encoding="utf-8"))


def save_remote(run_dir: Path, remote: RemoteRun) -> None:
    write_model_json(run_dir / REMOTE_FILE, remote)


def pull_events(client: HubClient, run_dir: Path, log: EventLog) -> tuple[JobInfo, list[Event]]:
    """Store the job's new events in the local log; returns the job and those events."""
    remote = read_remote(run_dir)
    if remote is None:
        raise TunehiveError("hub.not_found")
    job = client.job(remote.job_id)
    after = remote.events_after
    new: list[Event] = []
    while True:
        page = client.job_events(remote.job_id, after)
        accepted = [
            received.event
            for received in page.events
            # Only this run's training events go into the user's own log.
            if is_run_event(received.event, run_dir.name, run_dir.parent.parent.name)
        ]
        if page.events:
            after = page.events[-1].seq
        # One transaction per page; marked synced: they came from the Hub, so they are
        # not sent back to it.
        added = log.append_many(accepted, synced=True)
        new += [event for event, is_new in zip(accepted, added, strict=True) if is_new]
        if page.next_after is None:
            break
    if after != remote.events_after or job.worker_name != remote.worker_name:
        save_remote(
            run_dir,
            remote.model_copy(update={"events_after": after, "worker_name": job.worker_name}),
        )
    return job, new


def fetch_result(client: HubClient, job: JobInfo, run_dir: Path) -> Path:
    """Download and unpack a finished job's result into the run folder (see
    :func:`install_result`); the client checks the archive's hash."""
    if job.state != "finished" or job.result_sha256 is None:
        raise TunehiveError("job.result_missing")
    with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
        archive = Path(scratch) / "result.zip"
        client.download_result(job, archive)
        install_result(archive, run_dir)
    remote = read_remote(run_dir)
    if remote is not None:
        save_remote(run_dir, remote.model_copy(update={"fetched": True}))
    return run_dir


def install_result(archive: Path, run_dir: Path) -> None:
    """Unpack a result archive (already hash-checked) into the run folder.

    Only the adapter folder, the run record and the log are unpacked. The run record
    keeps this computer's settings (paths) and the dataset's provenance, since the
    server knew neither.
    """
    with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
        unpacked = Path(scratch) / "unpacked"
        _safe_extract(archive, unpacked)
        record_path = unpacked / RUN_RECORD_FILE
        if not record_path.is_file() or not (unpacked / ADAPTER_DIR).is_dir():
            raise TunehiveError("job.result_invalid")
        local = TrainingConfig.model_validate_json(
            (run_dir / CONFIG_FILE).read_text(encoding="utf-8")
        )
        record = RunRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
        if record.config.run_id != local.run_id:
            raise TunehiveError("job.result_invalid")
        dataset = record.dataset.model_copy(update={"source": read_provenance(local.dataset_path)})
        record = record.model_copy(update={"config": local, "dataset": dataset})
        record_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        target_adapter = run_dir / ADAPTER_DIR
        if target_adapter.exists():
            shutil.rmtree(target_adapter)
        shutil.move(str(unpacked / ADAPTER_DIR), str(target_adapter))
        for name in RESULT_FILES:
            if (unpacked / name).is_file():
                shutil.move(str(unpacked / name), str(run_dir / name))


def needs_follow(run_dir: Path) -> bool:
    """A remote run whose result isn't here yet (Studio resumes following it)."""
    remote = read_remote(run_dir)
    return remote is not None and not remote.fetched


def is_terminal(job: JobInfo) -> bool:
    return job.state in TERMINAL_STATES


def pack_result(run_dir: Path, target: Path) -> str:
    """Zip a finished run's result (adapter, run record, log); returns the zip's SHA-256."""
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((run_dir / ADAPTER_DIR).rglob("*")):
            if path.is_file():
                archive.write(path, PurePosixPath(path.relative_to(run_dir).as_posix()))
        for name in sorted(RESULT_FILES):
            if (run_dir / name).is_file():
                archive.write(run_dir / name, name)
    return file_sha256(target)


_RESULT_PART = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
"""One part of a result entry's path: no separators, no ":" (a Windows drive or a
stream), no "..". The training side writes only such names."""
MAX_RESULT_ENTRIES = 500
MAX_RESULT_TOTAL = 16 * 1024**3


def _safe_extract(archive: Path, target: Path) -> None:
    """Unpack only expected entries with plain names, inside ``target``: no absolute
    paths, no drives, no ``..``, no links, bounded in number and size."""
    target.mkdir(parents=True)
    root = target.resolve()
    try:
        with zipfile.ZipFile(archive) as zipped:
            entries = [i for i in zipped.infolist() if not i.is_dir()]
            if len(entries) > MAX_RESULT_ENTRIES or (
                sum(i.file_size for i in entries) > MAX_RESULT_TOTAL
            ):
                raise TunehiveError("job.result_invalid")
            for info in entries:
                name = PurePosixPath(info.filename)
                if (
                    name.is_absolute()
                    or "\\" in info.filename
                    or not all(_RESULT_PART.fullmatch(part) for part in name.parts)
                ):
                    raise TunehiveError("job.result_invalid")
                if not (name.parts[0] == ADAPTER_DIR or info.filename in RESULT_FILES):
                    raise TunehiveError("job.result_invalid")
                if (
                    info.file_size > MAX_RESULT_ENTRY
                    or (info.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise TunehiveError("job.result_invalid")
                destination = target.joinpath(*name.parts)
                if not destination.resolve().is_relative_to(root):
                    raise TunehiveError("job.result_invalid")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(info) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)
    except zipfile.BadZipFile as exc:
        raise TunehiveError("job.result_invalid") from exc
