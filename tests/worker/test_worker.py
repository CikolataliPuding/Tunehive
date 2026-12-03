"""Remote training end to end: Studio's side submits, a worker trains, the result comes back.

The Hub runs in-process (FastAPI's test client); the worker runs the real training
subprocess on the CPU with the tiny test model, taken from its local models folder.
"""

import shutil
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tunehive.core.assistants.project import Project
from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.sync.client import HubClient, WorkerClient
from tunehive.core.sync.connection import HubConnection
from tunehive.core.sync.remote import (
    dataset_file_name,
    fetch_result,
    needs_follow,
    pull_events,
    read_remote,
    remote_training,
    submit_run,
)
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import read_run_record
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.jobs import JobStore
from tunehive.hub.store import HubStore
from tunehive.worker.loop import WorkerLoop, model_ref

MODEL_ID = "test-org/tiny-gpt2"


class Setup:
    def __init__(self, tmp_path: Path, tiny_model_dir: Path, dataset: Path) -> None:
        self.store = HubStore(":memory:")
        self.app = create_app(self.store, files=FileStore(tmp_path / "hub-files"))
        self.user = self.store.create_user("Ayşe")
        self.worker = JobStore(self.store).create_worker("GPU server")
        self.models = tmp_path / "models"
        shutil.copytree(tiny_model_dir, self.models / "test-org" / "tiny-gpt2")
        self.project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
        with self.project.event_log() as log:
            self.project.create_assistant("Destek", actor="u_local", sink=log.record)
        self.dataset = dataset
        self.work_dir = tmp_path / "worker"

    def client(self) -> HubClient:
        connection = HubConnection(url="http://testserver", token=self.user.token)
        return HubClient(connection, http=TestClient(self.app))

    def worker_client(self) -> WorkerClient:
        connection = HubConnection(url="http://testserver", token=self.worker.token)
        return WorkerClient(connection, http=TestClient(self.app))

    def config(self, **extra: object) -> TrainingConfig:
        recipe = {
            "model": {"source": "hf", "ref": MODEL_ID},
            "dataset_path": str(self.dataset),
            "method": "lora",
            "device": "cpu",
            "max_steps": 2,
            "batch_size": 2,
            "max_length": 64,
            "lora": {"r": 4, "alpha": 8},
            "validation": {"enabled": False},
            **extra,
        }
        return self.project.prepare_run(
            recipe, assistant_id="destek", actor="u_local", recipe_dir=self.project.root
        )

    def loop(self) -> WorkerLoop:
        return WorkerLoop(
            self.worker_client(),
            HardwareInfo(device="cpu"),
            self.work_dir,
            make_client=self.worker_client,
            say=lambda line: None,
            models_dir=self.models,
        )


@pytest.fixture
def setup(tmp_path: Path, tiny_model_dir: Path, instructions_jsonl: Path) -> Iterator[Setup]:
    setup = Setup(tmp_path, tiny_model_dir, instructions_jsonl)
    yield setup
    setup.store.close()


def test_remote_settings_carry_no_paths(setup: Setup) -> None:
    config = setup.config()
    training = remote_training(config, "a" * 64)
    dumped = training.model_dump_json()
    assert str(setup.dataset.parent) not in dumped
    assert training.dataset_name == "instructions"
    assert (training.max_steps, training.max_length, training.method) == (2, 64, "lora")
    local = config.model_copy(update={"model": config.model.model_copy(update={"source": "local"})})
    with pytest.raises(TunehiveError) as info:
        remote_training(local, "a" * 64)
    assert info.value.key == "job.local_model"


def test_worker_prefers_its_models_folder(setup: Setup, tmp_path: Path) -> None:
    from tunehive.protocol.jobs import RemoteModel

    local = model_ref(RemoteModel(model_id=MODEL_ID), setup.models)
    assert (local.source, Path(local.ref)) == ("local", setup.models / "test-org" / "tiny-gpt2")
    other = model_ref(RemoteModel(model_id="Qwen/Qwen2.5-0.5B-Instruct"), setup.models)
    assert (other.source, other.ref) == ("hf", "Qwen/Qwen2.5-0.5B-Instruct")
    outside = setup.models.parent / "outside"
    shutil.copytree(setup.models / "test-org" / "tiny-gpt2", outside)
    escape = model_ref(RemoteModel(model_id="x/../../outside"), setup.models)
    assert escape.source == "hf"  # never a folder outside the models folder


@pytest.mark.slow
def test_a_run_trained_on_a_worker_comes_back_like_a_local_run(setup: Setup) -> None:
    config = setup.config()
    with setup.client() as client:
        steps: list[str] = []
        job = submit_run(client, config, on_status=steps.append)
        assert steps == ["hashing", "uploading", "submitting"]
        assert job.state == "queued"
        remote = read_remote(config.output_dir)
        assert remote is not None and remote.job_id == job.job_id
        assert needs_follow(config.output_dir)

        loop = setup.loop()
        loop.tick()  # heartbeat, then claim the job and start training
        assert loop.runner is not None and loop._thread is not None
        loop._thread.join(timeout=600)
        assert not loop._thread.is_alive()

        with setup.project.event_log() as log:
            job, new = pull_events(client, config.output_dir, log)
            assert job.state == "finished"
            assert [e.type for e in new][-1] == "training.finished"
            assert {e.actor for e in new} == {setup.user.user_id}
            _again, none = pull_events(client, config.output_dir, log)
            assert none == []  # already stored: nothing new

        fetch_result(client, job, config.output_dir)

    assert not needs_follow(config.output_dir)
    assert (config.output_dir / "adapter" / "adapter_model.safetensors").is_file()
    record = read_run_record(config.output_dir)
    assert record.status == "finished"
    assert record.config.dataset_path == setup.dataset  # this computer's path, not the server's
    runs = setup.project.list_runs("destek")
    assert [(r.run_id, r.status) for r in runs] == [(config.run_id, "finished")]
    assert not (setup.work_dir / "jobs" / job.job_id).exists()  # the worker cleaned up


@pytest.mark.slow
def test_cancelling_a_remote_run(setup: Setup) -> None:
    config = setup.config(max_steps=500)
    with setup.client() as client:
        job = submit_run(client, config)
        loop = setup.loop()
        loop.tick()
        runner = loop.runner
        assert runner is not None and loop._thread is not None
        client.cancel_job(job.job_id)

        def heartbeats() -> None:
            for _ in range(3):
                loop.tick()  # the Hub answers with the cancel

        stopper = threading.Thread(target=heartbeats)
        stopper.start()
        stopper.join()
        loop._thread.join(timeout=600)
        info = client.job(job.job_id)
        assert info.state == "cancelled"
        with setup.project.event_log() as log:
            _job, events = pull_events(client, config.output_dir, log)
        assert events[-1].type == "training.cancelled"
        with pytest.raises(TunehiveError) as missing:
            fetch_result(client, info, config.output_dir)
        assert missing.value.key == "job.result_missing"


def test_result_archives_are_unpacked_safely(setup: Setup, tmp_path: Path) -> None:
    from tunehive.core.sync.remote import _safe_extract

    for bad_name in ("../evil.txt", "/etc/passwd", "adapter/../../x", "notes.txt"):
        archive = tmp_path / "bad.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(bad_name, "x")
        target = tmp_path / f"out-{abs(hash(bad_name))}"
        with pytest.raises(TunehiveError) as info:
            _safe_extract(archive, target)
        assert info.value.key == "job.result_invalid"
    not_zip = tmp_path / "not.zip"
    not_zip.write_bytes(b"nope")
    with pytest.raises(TunehiveError):
        _safe_extract(not_zip, tmp_path / "out-2")


def test_dataset_file_names_stay_readable(setup: Setup) -> None:
    training = remote_training(setup.config(), "b" * 64)
    assert dataset_file_name(training) == "instructions.jsonl"
    odd = training.model_copy(update={"dataset_name": "Bakım verisi / v2"})
    assert dataset_file_name(odd) == "Bak-m-verisi-v2.jsonl"
