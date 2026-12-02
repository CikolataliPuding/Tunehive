"""Studio and training servers: choose a server, follow the run, get the result back."""

import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.catalog import ModelInfo
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef, ResolvedModel
from tunehive.core.sync import client as client_module
from tunehive.core.sync.client import WorkerClient
from tunehive.core.sync.connection import HubConnection
from tunehive.core.sync.remote import read_remote
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.jobs import JobStore
from tunehive.hub.store import HubStore
from tunehive.protocol.jobs import WorkerHardware, WorkerHello, WorkerInfo
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.wizard import TrainingSetup
from tunehive.worker.loop import WorkerLoop

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
URL = "http://hub.test:8765"
MODEL_ID = "test-org/tiny-gpt2"


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


class Team:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.store = HubStore(":memory:")
        self.app = create_app(self.store, files=FileStore(tmp_path / "hub-files"))
        monkeypatch.setattr(
            client_module, "open_http", lambda url, timeout: TestClient(self.app, base_url=url)
        )
        self.user = self.store.create_user("Ayşe")
        self.worker = JobStore(self.store).create_worker("Lab GPU")
        self.worker_connection = HubConnection(url=URL, token=self.worker.token)

    def worker_loop(self, models: Path, work_dir: Path) -> WorkerLoop:
        return WorkerLoop(
            WorkerClient(self.worker_connection),
            HardwareInfo(device="cpu"),
            work_dir,
            make_client=lambda: WorkerClient(self.worker_connection),
            say=lambda line: None,
            models_dir=models,
        )

    def say_hello(self) -> None:
        with WorkerClient(self.worker_connection) as client:
            client.heartbeat(
                WorkerHello(hardware=WorkerHardware(device="cuda", device_name="RTX 4090"))
            )


@pytest.fixture
def team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Team]:
    team = Team(tmp_path, monkeypatch)
    yield team
    team.store.close()


def hf_model(tiny_model_dir: Path) -> ModelInfo:
    """The tiny model, as if chosen from Hugging Face (the worker has it locally)."""
    from tunehive.core.models.catalog import inspect_model

    local = inspect_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    return ModelInfo(
        resolved=ResolvedModel(
            source="hf", load_from=MODEL_ID, model_id=MODEL_ID, revision=None, license="mit"
        ),
        shape=local.shape,
    )


def worker_info(**extra: object) -> WorkerInfo:
    values: dict[str, object] = {
        "worker_id": "w_1",
        "name": "Lab GPU",
        "online": True,
        "last_seen": None,
        "hardware": {"device": "cuda", "device_name": "RTX 4090", "total_memory_bytes": 24 << 30},
        "running_job_id": None,
        "queued_jobs": 0,
        **extra,
    }
    return WorkerInfo.model_validate(values)


def test_train_on_choice_appears_with_servers(qtbot: QtBot, tiny_model_dir: Path) -> None:
    draft = RunDraft(model_ref=ModelRef(source="hf", ref=MODEL_ID), model=hf_model(tiny_model_dir))
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    assert setup.target.isHidden()  # no servers: nothing to choose

    setup.set_workers([worker_info()])
    assert not setup.target.isHidden()
    assert setup.target.itemText(1) == "Server: Lab GPU (RTX 4090, online)"
    setup.target.setCurrentIndex(1)
    assert draft.target == "w_1"
    hardware = draft.training_hardware(HardwareInfo(device="cpu"))
    assert hardware is not None and hardware.device_name == "RTX 4090"

    draft.model_ref = ModelRef(source="local", ref=str(tiny_model_dir))
    setup.refresh()
    assert "choose a model from Hugging Face" in setup.missing.text()
    assert not setup.start.isEnabled()

    setup.set_workers([])  # the server list went away: back to this computer
    assert draft.target is None


@pytest.mark.slow
def test_a_run_on_a_training_server_from_studio(
    qtbot: QtBot,
    team: Team,
    tmp_path: Path,
    tiny_model_dir: Path,
    instructions_jsonl: Path,
) -> None:
    models = tmp_path / "models"
    shutil.copytree(tiny_model_dir, models / "test-org" / "tiny-gpt2")
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Destek", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.sync.set_connection(HubConnection(url=URL, token=team.user.token))
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id == "destek", timeout=10_000)

    team.say_hello()
    draft = window.draft
    draft.dataset_path = instructions_jsonl
    draft.preview = preview_dataset(instructions_jsonl)
    draft.model_ref = ModelRef(source="hf", ref=MODEL_ID)
    draft.model = hf_model(tiny_model_dir)
    draft.method, draft.max_length, draft.lora_r, draft.batch_size = "lora", 64, 4, 2
    draft.num_epochs = 1
    window.show_step("training")
    setup = window.training_step.setup
    qtbot.waitUntil(lambda: setup.target.count() == 2, timeout=10_000)
    setup.target.setCurrentIndex(1)

    setup.start.click()
    qtbot.waitUntil(lambda: len(window.remote_runs) == 1, timeout=30_000)
    run_id = next(iter(window.remote_runs))
    view = window.training_step.view
    assert view.remote_note is not None and "Queued" in view.remote_note
    run_dir = project.runs_dir("destek") / run_id
    assert read_remote(run_dir) is not None

    loop = team.worker_loop(models, tmp_path / "worker")
    trainer = threading.Thread(target=loop.tick)
    trainer.start()
    trainer.join()
    assert loop._thread is not None
    qtbot.waitUntil(lambda: not loop.busy, timeout=600_000)

    qtbot.waitUntil(lambda: run_id not in window.remote_runs, timeout=60_000)
    assert view.history is not None and view.history.state == "finished"
    assert view.remote_note is None
    assert not view.evaluate.isHidden()  # the result is here: it can be evaluated
    assert (run_dir / "adapter" / "adapter_model.safetensors").is_file()
    runs = project.list_runs("destek")
    assert [(r.run_id, r.status) for r in runs] == [(run_id, "finished")]
    window.sync.stop()
