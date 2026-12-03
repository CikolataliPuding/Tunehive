"""Training on your own server over SSH from Studio, with a fake ``ssh`` (no server)."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.errors import TunehiveError
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.catalog import ModelInfo
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef, ResolvedModel
from tunehive.core.ssh.agent import CANCEL_MARK, EVENTS_FILE, Agent, spawn_detached
from tunehive.core.ssh.client import ServerCheck, SshServer, read_ssh_run
from tunehive.core.ssh.fake import FakeSsh
from tunehive.core.ssh.protocol import ServerInfo
from tunehive.core.training.types import RunIds
from tunehive.protocol.events import (
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
    dump_event,
)
from tunehive.studio import main_window as main_window_module
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.wizard import TrainingSetup

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
MODEL_ID = "test-org/tiny-gpt2"
GPU = HardwareInfo(device="cuda", device_name="RTX 4090", total_memory_bytes=24 * 1024**3)


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSsh:
    """A fake server ``gpu-box`` in ~/.ssh/config, with a GPU and Tunehive installed."""
    import tunehive.core.models.hardware as hardware

    fake = FakeSsh(tmp_path / "server-home")
    monkeypatch.setattr(hardware, "detect_hardware", lambda: GPU)
    monkeypatch.setattr(main_window_module, "SshServer", lambda host: SshServer(host, fake))
    monkeypatch.setattr(main_window_module, "list_hosts", lambda: ["gpu-box"])
    return fake


def hf_model(tiny_model_dir: Path) -> ModelInfo:
    """The tiny model, as if chosen from Hugging Face (the server has it locally)."""
    from tunehive.core.models.catalog import inspect_model

    local = inspect_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    return ModelInfo(
        resolved=ResolvedModel(
            source="hf", load_from=MODEL_ID, model_id=MODEL_ID, revision=None, license="mit"
        ),
        shape=local.shape,
    )


def ready_draft(draft: RunDraft, dataset: Path, tiny_model_dir: Path) -> None:
    draft.dataset_path = dataset
    draft.preview = preview_dataset(dataset)
    draft.model_ref = ModelRef(source="hf", ref=MODEL_ID)
    draft.model = hf_model(tiny_model_dir)
    draft.method, draft.max_length, draft.lora_r, draft.batch_size = "lora", 64, 4, 2
    draft.num_epochs = 1


def server_check(hardware: HardwareInfo = GPU, same_build: bool = True) -> ServerCheck:
    info = ServerInfo(
        protocol=1, tunehive_version="0.1.0", build="b", platform="linux", hardware=hardware
    )
    return ServerCheck(info=info, same_build=same_build)


def test_ssh_hosts_are_offered_and_checked_before_training(
    qtbot: QtBot, tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    draft = RunDraft()
    ready_draft(draft, instructions_jsonl, tiny_model_dir)
    draft.method = "qlora"
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    assert setup.target.isHidden()
    assert setup.start.isEnabled()

    setup.set_ssh_hosts(["gpu-box"])
    assert not setup.target.isHidden()
    assert setup.target.itemText(1) == "My server over SSH: gpu-box"
    with qtbot.waitSignal(setup.ssh_check_requested) as requested:
        setup.target.setCurrentIndex(1)
    assert requested.args == ["gpu-box"]
    assert draft.target == "ssh:gpu-box"
    assert "Connecting to gpu-box" in setup.server_note.text()
    assert not setup.start.isEnabled()
    assert "wait until the server is checked" in setup.missing.text()

    setup.set_ssh_error("gpu-box", TunehiveError("ssh.tunehive_missing", host="gpu-box"))
    assert "Tunehive is not installed on gpu-box" in setup.server_note.text()
    assert not setup.server_setup.isHidden()
    with qtbot.waitSignal(setup.ssh_setup_requested):
        setup.server_setup.click()
    setup.set_ssh_installing("gpu-box")
    assert "Installing Tunehive on gpu-box" in setup.server_note.text()
    assert setup.server_setup.isHidden()

    setup.set_ssh_check("gpu-box", server_check())
    assert "Ready: RTX 4090, 24.0 GB" in setup.server_note.text()
    assert setup.server_setup.isHidden()
    assert setup.start.isEnabled()
    hardware = draft.training_hardware(HardwareInfo(device="cpu"))
    assert hardware is not None and hardware.device_name == "RTX 4090"
    assert draft.method in ("qlora",)

    setup.set_ssh_check("gpu-box", server_check(HardwareInfo(device="cpu"), same_build=False))
    assert draft.method in ("lora",)  # QLoRA needs CUDA on the server
    assert "without an NVIDIA GPU" in setup.server_note.text()
    assert not setup.server_setup.isHidden()  # other code of this version: offer an update

    setup.target.setCurrentIndex(0)
    assert draft.target is None and draft.target_ready
    assert setup.server_row.isHidden()


def open_window(qtbot: QtBot, tmp_path: Path, project: Project, name: str) -> MainWindow:
    settings = QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id == "destek", timeout=10_000)
    return window


def start_from_window(qtbot: QtBot, window: MainWindow, dataset: Path, tiny_model_dir: Path) -> str:
    ready_draft(window.draft, dataset, tiny_model_dir)
    window.show_step("training")
    setup = window.training_step.setup
    qtbot.waitUntil(lambda: setup.target.count() == 2, timeout=10_000)
    setup.target.setCurrentIndex(1)
    qtbot.waitUntil(setup.start.isEnabled, timeout=10_000)
    setup.start.click()
    qtbot.waitUntil(lambda: len(window.remote_runs) == 1, timeout=30_000)
    return next(iter(window.remote_runs))


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Destek", actor=IDENTITY.user_id, sink=log.record)
    return project


def test_a_run_on_my_server_is_followed_resumed_and_cancelled(
    qtbot: QtBot,
    fake: FakeSsh,
    project: Project,
    tmp_path: Path,
    tiny_model_dir: Path,
    instructions_jsonl: Path,
) -> None:
    window = open_window(qtbot, tmp_path, project, "studio")
    run_id = start_from_window(qtbot, window, instructions_jsonl, tiny_model_dir)
    run_dir = project.runs_dir("destek") / run_id
    run = read_ssh_run(run_dir)
    assert run is not None and run.host == "gpu-box"
    view = window.training_step.view
    assert view.remote_note is not None and "Training on gpu-box over SSH" in view.remote_note

    ids: RunIds = {"actor": IDENTITY.user_id, "assistant_id": "destek", "run_id": run_id}
    started = TrainingStarted(
        **ids,
        payload=TrainingStartedPayload(
            base_model_id=MODEL_ID, method="lora", dataset_version_id="sha256:ab", total_steps=8
        ),
    )
    progress = TrainingProgress(
        **ids, payload=TrainingProgressPayload(step=3, total_steps=8, loss=1.2)
    )
    events = fake.root / run_id / EVENTS_FILE
    events.write_text(dump_event(started) + "\n" + dump_event(progress) + "\n", "utf-8")
    window.poll_remote_runs()
    qtbot.waitUntil(lambda: view.history is not None and view.history.state == "running")

    # The server can't be reached for a while: Studio keeps following.
    from tunehive.core.ssh.transport import SshResult

    fake.failure = SshResult(255, b"", "ssh: connect to host gpu-box port 22: No route to host")
    window.poll_remote_runs()
    qtbot.waitUntil(lambda: "Can't reach gpu-box" in (view.remote_note or ""), timeout=10_000)
    assert run_id in window.remote_runs
    fake.failure = None

    # Studio restarts: the run is picked up again from ssh.json.
    window.close()
    again = open_window(qtbot, tmp_path, project, "studio-again")
    qtbot.waitUntil(lambda: run_id in again.remote_runs, timeout=10_000)
    assert again.remote_runs[run_id].ssh_host == "gpu-box"
    again.open_run(run_id)
    view = again.training_step.view
    qtbot.waitUntil(lambda: view.history is not None and view.history.state == "running")

    again.cancel_run()
    qtbot.waitUntil(lambda: (fake.root / run_id / CANCEL_MARK).is_file(), timeout=10_000)
    Agent(fake.root).run(run_id)  # the runner sees the cancel and stops
    again.poll_remote_runs()
    qtbot.waitUntil(lambda: run_id not in again.remote_runs, timeout=10_000)
    assert view.history is not None and view.history.state == "cancelled"
    assert not (fake.root / run_id).exists()  # removed from the server


@pytest.mark.slow
def test_a_run_on_my_server_comes_back_to_studio(
    qtbot: QtBot,
    fake: FakeSsh,
    project: Project,
    tmp_path: Path,
    tiny_model_dir: Path,
    instructions_jsonl: Path,
) -> None:
    models = fake.home / "models"
    shutil.copytree(tiny_model_dir, models / "test-org" / "tiny-gpt2")
    fake.models_dir = models
    fake.spawn = spawn_detached  # the real runner, training on the CPU
    window = open_window(qtbot, tmp_path, project, "studio")
    run_id = start_from_window(qtbot, window, instructions_jsonl, tiny_model_dir)
    qtbot.waitUntil(lambda: run_id not in window.remote_runs, timeout=600_000)
    view = window.training_step.view
    run_dir = project.runs_dir("destek") / run_id
    log = (fake.root / run_id / "runner.log") if (fake.root / run_id).exists() else None
    assert view.history is not None and view.history.state == "finished", log
    assert (run_dir / "adapter" / "adapter_model.safetensors").is_file()
    assert not view.evaluate.isHidden()
    assert [(r.run_id, r.status) for r in project.list_runs("destek")] == [(run_id, "finished")]
