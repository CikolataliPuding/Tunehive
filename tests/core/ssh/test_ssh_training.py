"""Training on a personal server over SSH, with a fake ``ssh`` (no network, no server).

The server side runs in-process against a folder that plays the server's
``~/.tunehive``. Most tests play the detached runner by hand (events and a result
file); the slow test starts the real runner, which trains the tiny model on the CPU.
"""

import json
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import tunehive
from tunehive.core.assistants.project import Project
from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.ssh import agent as agent_module
from tunehive.core.ssh import client as client_module
from tunehive.core.ssh.agent import (
    ALIVE_FILE,
    CANCEL_MARK,
    EVENTS_FILE,
    JOB_FILE,
    RESULT_FILE,
    Agent,
    spawn_detached,
)
from tunehive.core.ssh.client import (
    SshServer,
    cancel_ssh_run,
    fetch_ssh_result,
    install_on_server,
    install_uv,
    needs_ssh_follow,
    poll_ssh_run,
    read_ssh_run,
    start_ssh_run,
)
from tunehive.core.ssh.fake import FakeSsh
from tunehive.core.ssh.hosts import check_host, list_hosts
from tunehive.core.ssh.protocol import ServerResult, SshJob
from tunehive.core.ssh.transport import SSH_OPTIONS, OpenSshRunner, SshResult
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import read_run_record
from tunehive.protocol.events import (
    Event,
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
    dump_event,
)

MODEL_ID = "test-org/tiny-gpt2"
GPU = HardwareInfo(device="cuda", device_name="RTX 4090", total_memory_bytes=24 * 1024**3)


@pytest.fixture(autouse=True)
def server_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake server reports a GPU without importing torch."""
    import tunehive.core.models.hardware as hardware

    monkeypatch.setattr(hardware, "detect_hardware", lambda: GPU)


class Setup:
    def __init__(self, tmp_path: Path, dataset: Path) -> None:
        self.project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
        with self.project.event_log() as log:
            self.project.create_assistant("Destek", actor="u_local", sink=log.record)
        self.dataset = dataset
        self.fake = FakeSsh(tmp_path / "server-home")
        self.server = SshServer("gpu-box", self.fake)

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

    def job_dir(self, run_id: str) -> Path:
        return self.fake.root / run_id

    def write_events(self, run_id: str, events: list[Event]) -> None:
        with (self.job_dir(run_id) / EVENTS_FILE).open("a", encoding="utf-8") as out:
            for event in events:
                out.write(dump_event(event) + "\n")

    def finish(self, run_id: str, result: ServerResult) -> None:
        (self.job_dir(run_id) / RESULT_FILE).write_text(result.model_dump_json(), "utf-8")

    def poll(self, config: TrainingConfig) -> client_module.SshPoll:
        with EventLog(self.project.event_log_path) as log:
            return poll_ssh_run(self.server, config.output_dir, log)


@pytest.fixture
def setup(tmp_path: Path, instructions_jsonl: Path) -> Setup:
    return Setup(tmp_path, instructions_jsonl)


def ids(config: TrainingConfig) -> dict[str, Any]:
    return {"actor": "u_local", "assistant_id": "destek", "run_id": config.run_id}


def started(config: TrainingConfig) -> TrainingStarted:
    payload = TrainingStartedPayload(
        base_model_id=MODEL_ID, method="lora", dataset_version_id="sha256:ab", total_steps=2
    )
    return TrainingStarted(**ids(config), payload=payload)


def progress(config: TrainingConfig, step: int) -> TrainingProgress:
    payload = TrainingProgressPayload(step=step, total_steps=2, loss=1.0)
    return TrainingProgress(**ids(config), payload=payload)


# --- hosts and the ssh command line ----------------------------------------------------


def test_hosts_come_from_ssh_config_without_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssh_dir = tmp_path / ".ssh"
    (ssh_dir / "conf.d").mkdir(parents=True)
    (ssh_dir / "config").write_text(
        "# my servers\n"
        "Host gpu-box lab.example.org\n"
        "    HostName 10.0.0.5\n"
        "    User ayse\n"
        "Host *\n"
        "    ServerAliveInterval 30\n"
        "Host !bastion web-?\n"
        'Host "quoted-box" -oProxyCommand=evil\n'
        "Include conf.d/*\n"
        "host=gpu-box\n",
        encoding="utf-8",
    )
    (ssh_dir / "conf.d" / "work").write_text("Host work-gpu # the lab\n", encoding="utf-8")
    monkeypatch.setattr("tunehive.core.ssh.hosts.ssh_dir", lambda: ssh_dir)
    assert list_hosts() == ["gpu-box", "lab.example.org", "quoted-box", "work-gpu"]
    assert list_hosts(tmp_path / "missing") == []


@pytest.mark.parametrize("host", ["gpu-box", "ayse@gpu.lab.example", "gpu_01", "10.0.0.5"])
def test_safe_host_names_are_accepted(host: str) -> None:
    assert check_host(f" {host} ") == host


@pytest.mark.parametrize(
    "host", ["", "-oProxyCommand=calc", "gpu box", "gpu;rm -rf ~", "a@-b", "$(id)", "gpu\nbox"]
)
def test_host_names_that_could_be_options_or_shell_are_refused(host: str) -> None:
    with pytest.raises(TunehiveError) as info:
        check_host(host)
    assert info.value.key == "ssh.invalid_host"


def test_ssh_runs_in_batch_mode_with_the_host_after_double_dash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen["args"], seen["kwargs"] = args, kwargs
        return subprocess.CompletedProcess(args, 0, b"ok", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = OpenSshRunner("ssh").run("gpu-box", "echo hi", timeout=5)
    assert result == SshResult(0, b"ok", "")
    args = seen["args"]
    assert args[: 1 + len(SSH_OPTIONS)] == ["ssh", *SSH_OPTIONS]
    assert "BatchMode=yes" in args  # never a password prompt
    assert args[-3:] == ["--", "gpu-box", "echo hi"]
    assert seen["kwargs"]["stdin"] == subprocess.DEVNULL


@pytest.mark.parametrize(
    ("stderr", "key"),
    [
        ("ssh: Could not resolve hostname gpu-box: Name or service not known", "ssh.unknown_host"),
        ("ssh: connect to host 10.0.0.5 port 22: Connection timed out", "ssh.unreachable"),
        ("ayse@10.0.0.5: Permission denied (publickey).", "ssh.auth_failed"),
        ("Host key verification failed.", "ssh.host_key"),
    ],
)
def test_connection_failures_become_plain_messages(setup: Setup, stderr: str, key: str) -> None:
    setup.fake.failure = SshResult(255, b"", stderr)
    with pytest.raises(TunehiveError) as info:
        setup.server.probe()
    assert info.value.key == key
    assert "gpu-box" in info.value.message


def test_missing_tunehive_on_the_server(setup: Setup) -> None:
    setup.fake.installed = False
    with pytest.raises(TunehiveError) as info:
        setup.server.check()
    assert info.value.key == "ssh.tunehive_missing"
    assert "tunehive ssh setup gpu-box" in info.value.message


def test_check_reports_the_gpu_and_refuses_another_version(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = setup.server.check()
    assert check.info.hardware == GPU
    assert check.info.tunehive_version == tunehive.__version__
    assert check.same_build
    monkeypatch.setattr(agent_module, "build_fingerprint", lambda: "0" * 16)
    assert not setup.server.check().same_build  # same version, other code: a hint only
    monkeypatch.setattr(tunehive, "__version__", "0.0.1")
    monkeypatch.setattr(client_module, "tunehive", type("T", (), {"__version__": "0.2.0"}))
    with pytest.raises(TunehiveError) as info:
        setup.server.check()
    assert info.value.key == "ssh.version_mismatch"
    assert "0.0.1" in info.value.message and "0.2.0" in info.value.message


def test_every_ssh_message_key_has_english_text() -> None:
    import inspect

    sources = "".join(
        inspect.getsource(m) for m in (agent_module, client_module, OpenSshRunner, check_host)
    )
    import re

    keys = set(re.findall(r'"(ssh\.[a-z_]+)"', sources)) - {"ssh.json"}
    assert len(keys) > 15
    for key in keys:
        assert key in MESSAGES, key


# --- starting and following a run ------------------------------------------------------


def test_start_sends_the_dataset_and_settings_only(setup: Setup) -> None:
    config = setup.config()
    statuses: list[str] = []
    run = start_ssh_run(setup.server, config, statuses.append)
    assert statuses == ["checking", "hashing", "uploading", "starting"]
    assert run.host == "gpu-box" and run.state == "running"
    assert read_ssh_run(config.output_dir) == run
    assert (config.output_dir / "config.json").is_file()
    assert needs_ssh_follow(config.output_dir)

    job_dir = setup.job_dir(config.run_id)
    assert (job_dir / "data" / "instructions.jsonl").read_bytes() == setup.dataset.read_bytes()
    job = SshJob.model_validate_json((job_dir / JOB_FILE).read_text(encoding="utf-8"))
    assert job.actor == "u_local" and job.training.max_steps == 2
    assert str(setup.dataset.parent) not in job.model_dump_json()  # no local paths
    [spawned] = setup.fake.spawned
    assert spawned[-5:] == ["ssh", "run", config.run_id, "--root", str(setup.fake.root)]
    with pytest.raises(TunehiveError) as info:  # the same run can't start twice
        setup.server.call(["upload", config.run_id, "a" * 64], stdin=setup.dataset)
    assert info.value.key == "ssh.run_exists"


def test_qlora_needs_a_gpu_on_the_server(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    import tunehive.core.models.hardware as hardware

    monkeypatch.setattr(hardware, "detect_hardware", lambda: HardwareInfo(device="cpu"))
    with pytest.raises(TunehiveError) as info:
        start_ssh_run(setup.server, setup.config(method="qlora"))
    assert info.value.key == "ssh.no_gpu"
    assert not setup.fake.root.joinpath().exists() or not any(setup.fake.root.iterdir())


def test_the_server_checks_hashes_and_run_ids(setup: Setup, tmp_path: Path) -> None:
    with pytest.raises(TunehiveError) as info:
        setup.server.call(["upload", "r1", "0" * 64], stdin=setup.dataset)
    assert info.value.key == "job.dataset_mismatch"
    assert not (setup.job_dir("r1") / "data" / ("0" * 64)).exists()
    for bad in ("../outside", "a/b", ".hidden", "x" * 65):
        with pytest.raises(TunehiveError) as info:
            setup.server.call(["cancel", bad])
        assert info.value.key == "ssh.invalid_run"
    with pytest.raises(TunehiveError) as info:  # an option, not a run
        setup.server.call(["cancel", "--root=/etc"])
    assert info.value.key == "ssh.invalid_request"
    assert not (tmp_path / "outside").exists()
    with pytest.raises(TunehiveError) as info:
        setup.server.call(["start", "r1"], stdin=setup.dataset)  # not a job
    assert info.value.key == "ssh.invalid_request"


def test_events_come_back_once_and_survive_a_reconnect(setup: Setup) -> None:
    config = setup.config()
    start_ssh_run(setup.server, config)
    setup.write_events(config.run_id, [started(config), progress(config, 1)])
    # A half-written last line is not read yet.
    with (setup.job_dir(config.run_id) / EVENTS_FILE).open("a", encoding="utf-8") as out:
        out.write('{"schema_version": 1, "type": "training.prog')
    poll = setup.poll(config)
    assert [e.type for e in poll.new] == ["training.started", "training.progress"]
    assert poll.run.events_after == 2 and poll.run.last_step == 1 and not poll.ended

    # The connection drops; the next poll (or a restarted Studio) carries on from there.
    events = setup.job_dir(config.run_id) / EVENTS_FILE
    events.write_text(events.read_text("utf-8").rsplit("\n", 1)[0] + "\n", "utf-8")
    setup.fake.failure = SshResult(255, b"", "Connection reset by peer")
    with pytest.raises(TunehiveError) as info:
        setup.poll(config)
    assert info.value.key == "ssh.unreachable"
    setup.fake.failure = None
    setup.write_events(config.run_id, [progress(config, 2)])
    assert [e.payload for e in setup.poll(config).new] == [progress(config, 2).payload]
    assert setup.poll(config).new == []

    # Even a local log that lost track (events_after reset) stores nothing twice.
    run = read_ssh_run(config.output_dir)
    assert run is not None
    client_module.save_ssh_run(config.output_dir, run.model_copy(update={"events_after": 0}))
    assert setup.poll(config).new == []
    with EventLog(setup.project.event_log_path) as log:
        assert len(log.events(run_id=config.run_id)) == 3


def test_a_runner_that_disappears_still_ends_with_a_failure(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = setup.config()
    start_ssh_run(setup.server, config)
    setup.write_events(config.run_id, [started(config), progress(config, 1)])
    assert not setup.poll(config).ended
    monkeypatch.setattr(agent_module, "LOST_AFTER_SECONDS", 0.0)  # no sign of life
    poll = setup.poll(config)
    assert poll.ended and poll.run.state == "lost"
    [failed] = [e for e in poll.new if e.type == "training.failed"]
    assert failed.payload.model_dump() == {"error_code": "ssh.run_lost", "step": 1}
    assert not needs_ssh_follow(config.output_dir)
    assert setup.poll(config).new == []  # made up once only


def test_cancel_marks_the_run_and_ends_it_as_cancelled(setup: Setup) -> None:
    config = setup.config()
    start_ssh_run(setup.server, config)
    run = cancel_ssh_run(setup.server, config.output_dir)
    assert run.cancel_requested
    assert (setup.job_dir(config.run_id) / CANCEL_MARK).is_file()
    # The runner had not started training yet: it stops without a training event.
    result = Agent(setup.fake.root).run(config.run_id)
    assert result.status == "cancelled"
    poll = setup.poll(config)
    assert poll.run.state == "cancelled"
    assert [e.type for e in poll.new] == ["training.cancelled"]


def test_a_run_that_failed_on_the_server_reports_its_error(setup: Setup) -> None:
    config = setup.config()
    start_ssh_run(setup.server, config)
    setup.finish(config.run_id, ServerResult(status="failed", error_code="training.out_of_memory"))
    poll = setup.poll(config)
    assert poll.run.state == "failed" and poll.run.error_code == "training.out_of_memory"
    assert [e.payload.model_dump() for e in poll.new] == [
        {"error_code": "training.out_of_memory", "step": 0}
    ]
    with pytest.raises(TunehiveError) as info:
        fetch_ssh_result(setup.server, config.output_dir)
    assert info.value.key == "job.result_missing"


def test_a_damaged_result_is_refused(setup: Setup) -> None:
    config = setup.config()
    start_ssh_run(setup.server, config)
    job_dir = setup.job_dir(config.run_id)
    (job_dir / "result.zip").write_bytes(b"not the archive")
    setup.finish(config.run_id, ServerResult(status="finished", result_sha256="a" * 64))
    with pytest.raises(TunehiveError) as info:
        fetch_ssh_result(setup.server, config.output_dir)
    assert info.value.key == "job.result_invalid"
    assert not (config.output_dir / "adapter").exists()


# --- setting up a server ------------------------------------------------------------------


def test_setup_installs_the_wheel_with_uv(setup: Setup, tmp_path: Path) -> None:
    wheel = tmp_path / "tunehive-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"PK")
    setup.fake.installed = False
    statuses: list[str] = []
    check = install_on_server(setup.server, statuses.append, wheel=wheel)
    assert statuses == ["installing", "checking"]
    assert check.info.hardware == GPU
    _, script = setup.fake.calls[0]
    assert "uv tool install --force --python 3.12" in script
    assert wheel.name in script
    setup.fake.has_uv = False
    with pytest.raises(TunehiveError) as info:
        install_on_server(setup.server, wheel=wheel)
    assert info.value.key == "ssh.uv_missing"


def test_one_click_installs_uv_then_tunehive(setup: Setup, tmp_path: Path) -> None:
    wheel = tmp_path / "tunehive-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"PK")
    setup.fake.installed = False
    setup.fake.has_uv = False
    statuses: list[str] = []
    check = install_on_server(setup.server, statuses.append, wheel=wheel, with_uv=True)
    assert statuses == ["uv", "installing", "checking"]
    assert check.info.hardware == GPU
    _, uv_script = setup.fake.calls[0]
    assert "https://astral.sh/uv/install.sh" in uv_script
    assert "sudo" not in uv_script
    assert "command -v uv" in uv_script  # nothing happens when uv is there already


def test_uv_needs_curl_or_wget(setup: Setup) -> None:
    setup.fake.has_uv = False
    setup.fake.has_downloader = False
    with pytest.raises(TunehiveError) as info:
        install_uv(setup.server)
    assert info.value.key == "ssh.no_downloader"
    setup.fake.has_downloader = True
    setup.fake.failure = SshResult(1, b"", "curl: (6) Could not resolve host")
    with pytest.raises(TunehiveError) as failed:
        install_uv(setup.server)
    assert failed.value.key == "ssh.uv_install_failed"


# --- end to end, with the real runner ------------------------------------------------


@pytest.fixture
def real_server(
    setup: Setup, tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Setup]:
    models = setup.fake.home / "models"
    shutil.copytree(tiny_model_dir, models / "test-org" / "tiny-gpt2")
    setup.fake.models_dir = models
    setup.fake.spawn = spawn_detached
    yield setup


@pytest.mark.slow
def test_a_run_trains_on_the_server_and_comes_back(real_server: Setup) -> None:
    setup = real_server
    config = setup.config()
    start_ssh_run(setup.server, config)
    seen: list[str] = []
    deadline = time.monotonic() + 300
    while True:
        with EventLog(setup.project.event_log_path) as log:
            poll = poll_ssh_run(setup.server, config.output_dir, log, wait=5)
        seen += [e.type for e in poll.new]
        if poll.ended or time.monotonic() > deadline:
            break
    job_dir = setup.job_dir(config.run_id)
    runner_log = (job_dir / "runner.log").read_text("utf-8", errors="replace")
    assert poll.run.state == "finished", runner_log
    assert seen[0] == "dataset.loaded" and seen[-1] == "training.finished"
    assert (job_dir / ALIVE_FILE).is_file()

    fetch_ssh_result(setup.server, config.output_dir)
    assert (config.output_dir / "adapter" / "adapter_model.safetensors").is_file()
    record = read_run_record(config.output_dir)
    assert record.config.output_dir == config.output_dir  # this computer's settings
    assert record.config.dataset_path == config.dataset_path
    run = read_ssh_run(config.output_dir)
    assert run is not None and run.fetched and not needs_ssh_follow(config.output_dir)
    assert not job_dir.exists()  # removed from the server
    calls = len(setup.fake.calls)
    with EventLog(setup.project.event_log_path) as log:
        assert poll_ssh_run(setup.server, config.output_dir, log).run.state == "finished"
    assert len(setup.fake.calls) == calls  # done: the server is not asked again
    assert json.loads((config.output_dir / "ssh.json").read_text("utf-8"))["host"] == "gpu-box"
