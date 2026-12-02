"""The worker's main loop: heartbeat, take a job, train it, report back.

The worker only makes outgoing requests to the Hub, so the training server needs no
open ports. One job runs at a time, in the same training subprocess Studio uses
locally; its events are forwarded to the Hub every couple of seconds. A cancel from
the job's owner arrives with the heartbeat and creates the run's cancel file.
"""

import logging
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from tunehive.core.datasets.splits import SplitSettings
from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef
from tunehive.core.sync.client import WorkerClient
from tunehive.core.sync.remote import pack_result
from tunehive.core.training.config import LoraSettings, TrainingConfig, ValidationSettings
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import Event, dump_event
from tunehive.protocol.jobs import (
    ClaimedJob,
    JobUpdate,
    RemoteModel,
    RemoteTraining,
    WorkerHardware,
    WorkerHello,
)

log = logging.getLogger("tunehive.worker")

HEARTBEAT_SECONDS = 5.0
FORWARD_SECONDS = 2.0
JOBS_DIR = "jobs"
TRAIN_LOG = "train.log"
Ended = Literal["finished", "failed", "cancelled"]


def model_ref(model: RemoteModel, models_dir: Path | None) -> ModelRef:
    """The job's model: from ``models_dir/<org>/<name>`` if the server has it there
    (servers without internet access), else from Hugging Face."""
    if models_dir is not None:
        local = models_dir.joinpath(*model.model_id.split("/"))
        if (local / "config.json").is_file() and local.resolve().is_relative_to(
            models_dir.resolve()
        ):
            return ModelRef(source="local", ref=str(local))
    return ModelRef(source="hf", ref=model.model_id, revision=model.revision)


def training_config(
    claimed: ClaimedJob, job_dir: Path, dataset: Path, models_dir: Path | None = None
) -> TrainingConfig:
    """The local training config for a claimed job (paths on this server)."""
    job, t = claimed.job, claimed.training
    return TrainingConfig(
        actor=job.actor,
        assistant_id=job.assistant_id,
        run_id=job.run_id,
        model=model_ref(t.model, models_dir),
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
    )


def dataset_file_name(training: RemoteTraining) -> str:
    """``<dataset name><suffix>``: the name shows up in events, so keep it readable."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", training.dataset_name or "dataset").strip("-.")
    return f"{name or 'dataset'}{training.dataset_suffix}"


class JobRunner:
    """Runs one claimed job to the end and reports it to the Hub."""

    def __init__(
        self,
        client: WorkerClient,
        claimed: ClaimedJob,
        work_dir: Path,
        python: str = sys.executable,
        keep_files: bool = False,
        say: Callable[[str], None] = print,
        models_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.claimed = claimed
        self.models_dir = models_dir
        self.job_id = claimed.job.job_id
        self.job_dir = work_dir / JOBS_DIR / self.job_id
        self.python = python
        self.keep_files = keep_files
        self.say = say
        self._cancel = threading.Event()
        self._process: TrainingProcess | None = None
        self._pending: list[Event] = []
        self._lock = threading.Lock()

    def cancel(self) -> None:
        self._cancel.set()
        if self._process is not None and self._process.running:
            self._process.cancel()

    def run(self) -> Ended:
        """Train the job; returns how it ended (finished, failed or cancelled)."""
        state: Ended
        error: str | None
        try:
            state, error = self._train()
        except TunehiveError as exc:
            log.exception("job %s failed", self.job_id)
            state, error = "failed", exc.key
        except Exception:
            log.exception("job %s failed unexpectedly", self.job_id)
            state, error = "failed", "training.unexpected_error"
        try:
            self._forward()
            self.client.update(self.job_id, JobUpdate(state=state, error_code=error))
        except TunehiveError as exc:
            if exc.key != "hub.conflict":  # conflict: the Hub had ended the job already
                log.exception("could not report job %s to the Hub", self.job_id)
        if not self.keep_files and state != "failed":
            shutil.rmtree(self.job_dir, ignore_errors=True)
        return state

    def _train(self) -> tuple[Ended, str | None]:
        training = self.claimed.training
        dataset = self.job_dir / "data" / dataset_file_name(training)
        self.say(f"Job {self.job_id}: downloading the dataset...")
        self.client.download_dataset(self.job_id, dataset, training.dataset_sha256)
        if self._cancel.is_set():
            return "cancelled", None
        config = training_config(self.claimed, self.job_dir, dataset, self.models_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        with (config.output_dir / TRAIN_LOG).open("a", encoding="utf-8") as log_file:

            def write_log(line: str) -> None:
                log_file.write(line + "\n")

            process = TrainingProcess(config, self._on_event, write_log, python=self.python)
            self._process = process
            self.say(f"Job {self.job_id}: training {training.model.model_id}...")
            process.start()
            if self._cancel.is_set():
                process.cancel()
            while True:
                try:
                    process.wait(timeout=FORWARD_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    self._forward_quietly()
        self._forward()
        result = process.result
        assert result is not None
        if result.status != "finished":
            return result.status, result.error_code
        self.say(f"Job {self.job_id}: uploading the result...")
        archive = self.job_dir / "result.zip"
        sha = pack_result(config.output_dir, archive)
        self.client.upload_result(self.job_id, archive, sha)
        return "finished", None

    def _on_event(self, event: Event) -> None:
        with self._lock:
            self._pending.append(event)

    def _forward(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
        for start in range(0, len(pending), 200):
            batch = pending[start : start + 200]
            try:
                self.client.push_events(self.job_id, [dump_event(e) for e in batch])
            except TunehiveError:
                with self._lock:  # keep them for the next try, in order
                    self._pending = pending[start:] + self._pending
                raise

    def _forward_quietly(self) -> None:
        try:
            self._forward()
        except TunehiveError as exc:
            if exc.key == "hub.conflict":
                # The Hub has ended this job (cancelled, or lost while we were away).
                self.say(f"Job {self.job_id}: ended on the Hub; stopping.")
                with self._lock:
                    self._pending.clear()
                self.cancel()
            elif exc.key == "hub.invalid_request":
                # Retrying can't help: drop what the Hub refused, keep training.
                with self._lock:
                    dropped, self._pending = len(self._pending), []
                log.warning("the Hub refused %d events of job %s", dropped, self.job_id)
            else:
                log.warning("could not reach the Hub (%s); events are kept", exc.key)


class WorkerLoop:
    def __init__(
        self,
        client: WorkerClient,
        hardware: HardwareInfo,
        work_dir: Path,
        make_client: Callable[[], WorkerClient],
        python: str = sys.executable,
        keep_files: bool = False,
        say: Callable[[str], None] = print,
        models_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.models_dir = models_dir
        self.hardware = WorkerHardware(
            device=hardware.device,
            device_name=hardware.device_name,
            total_memory_bytes=hardware.total_memory_bytes,
        )
        self.work_dir = work_dir
        self.make_client = make_client
        self.python = python
        self.keep_files = keep_files
        self.say = say
        self.runner: JobRunner | None = None
        self._thread: threading.Thread | None = None
        self.stopping = threading.Event()

    def tick(self) -> None:
        """One heartbeat; takes a job if idle. Raises ``TunehiveError`` if the Hub fails."""
        busy = self._thread is not None and self._thread.is_alive()
        running = self.runner.job_id if busy and self.runner else None
        answer = self.client.heartbeat(WorkerHello(hardware=self.hardware, running_job_id=running))
        if self.runner is not None and self.runner.job_id in answer.cancel_job_ids:
            self.say(f"Job {self.runner.job_id}: cancelled by its owner.")
            self.runner.cancel()
        if busy or self.stopping.is_set():
            return
        claimed = self.client.claim()
        if claimed is None:
            return
        job = claimed.job
        self.say(f"Job {job.job_id}: run {job.run_id} of {job.assistant_id} for {job.actor}.")
        self.runner = JobRunner(
            self.make_client(),
            claimed,
            self.work_dir,
            self.python,
            self.keep_files,
            self.say,
            self.models_dir,
        )
        runner = self.runner
        self._thread = threading.Thread(
            target=lambda: self.say(f"Job {runner.job_id}: {runner.run()}."), daemon=True
        )
        self._thread.start()

    def run_forever(self, interval: float = HEARTBEAT_SECONDS) -> None:
        """Until ``stopping`` is set; then waits for (or cancels) the running job."""
        while not self.stopping.is_set():
            try:
                self.tick()
            except TunehiveError as exc:
                self.say(f"Hub: {exc.message}")
            self.stopping.wait(interval)

    def shutdown(self, cancel_running: bool) -> None:
        self.stopping.set()
        if self.runner is not None and cancel_running:
            self.runner.cancel()
        if self._thread is not None:
            self._thread.join()

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
