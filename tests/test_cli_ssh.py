"""``tunehive train --ssh`` and ``tunehive ssh ...`` with a fake ``ssh`` (no server)."""

import json
from pathlib import Path

import pytest

from tunehive.cli import main
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.ssh import client as client_module
from tunehive.core.ssh.agent import EVENTS_FILE, RESULT_FILE
from tunehive.core.ssh.client import SshServer, read_ssh_run
from tunehive.core.ssh.fake import FakeSsh
from tunehive.core.ssh.protocol import ServerResult
from tunehive.core.ssh.transport import SshResult
from tunehive.core.training.types import RunIds
from tunehive.protocol.events import (
    TrainingProgress,
    TrainingProgressPayload,
    dump_event,
)

GPU = HardwareInfo(device="cuda", device_name="RTX 4090", total_memory_bytes=24 * 1024**3)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSsh:
    import tunehive.core.models.hardware as hardware

    fake = FakeSsh(tmp_path / "server-home")
    monkeypatch.setattr(hardware, "detect_hardware", lambda: GPU)

    class FakeServer(SshServer):
        def __init__(self, host: str) -> None:
            super().__init__(host, fake)

    monkeypatch.setattr(client_module, "SshServer", FakeServer)
    return fake


@pytest.fixture
def project(tmp_path: Path, instructions_jsonl: Path) -> Path:
    folder = tmp_path / "proj"
    assert main(["init", str(folder)]) == 0
    assert main(["assistant", "create", "Destek", "--project", str(folder)]) == 0
    recipe = {
        "model": {"source": "hf", "ref": "test-org/tiny-gpt2"},
        "dataset_path": str(instructions_jsonl),
        "method": "lora",
        "max_steps": 2,
        "validation": {"enabled": False},
    }
    (folder / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return folder


def test_hosts_from_ssh_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "config").write_text("Host gpu-box\nHost *\n", encoding="utf-8")
    monkeypatch.setattr("tunehive.core.ssh.hosts.ssh_dir", lambda: tmp_path)
    assert main(["ssh", "hosts"]) == 0
    assert capsys.readouterr().out.splitlines() == ["gpu-box"]


def test_check_shows_the_gpu_or_a_plain_error(
    fake: FakeSsh, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ssh", "check", "gpu-box"]) == 0
    out = capsys.readouterr().out
    assert "Device: RTX 4090, 24.00 GiB" in out and "Tunehive 0.1.0" in out
    fake.failure = SshResult(255, b"", "ayse@gpu-box: Permission denied (publickey).")
    assert main(["ssh", "check", "gpu-box"]) == 1
    assert "never asks for a password" in capsys.readouterr().err
    assert main(["ssh", "check", "--", "-oProxyCommand=calc"]) == 1
    assert "can't be used" in capsys.readouterr().err


def test_train_needs_an_assistant_and_one_place(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe = str(project / "recipe.json")
    assert main(["train", recipe, "--ssh", "gpu-box", "--project", str(project)]) == 2
    assert "--ssh needs --assistant" in capsys.readouterr().err
    args = ["train", recipe, "--assistant", "destek", "--project", str(project)]
    assert main([*args, "--ssh", "gpu-box", "--remote"]) == 2
    assert "either --remote or --ssh" in capsys.readouterr().err


def test_a_failed_start_leaves_no_run_behind(
    fake: FakeSsh, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.installed = False
    args = ["train", str(project / "recipe.json"), "--assistant", "destek"]
    assert main([*args, "--ssh", "gpu-box", "--project", str(project)]) == 1
    assert "Tunehive is not installed on gpu-box" in capsys.readouterr().err
    assert not any((project / "assistants" / "destek" / "runs").glob("*"))


def test_train_over_ssh_follows_the_run_to_its_end(
    fake: FakeSsh, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def runner(args: list[str], _log: Path) -> None:
        """Plays the detached runner: one progress event, then out of memory."""
        run_id = args[args.index("run") + 1]
        job_dir = fake.root / run_id
        ids: RunIds = {"actor": "u_x", "assistant_id": "destek", "run_id": run_id}
        payload = TrainingProgressPayload(step=1, total_steps=2, loss=2.5)
        event = TrainingProgress(**ids, payload=payload)
        (job_dir / EVENTS_FILE).write_text(dump_event(event) + "\n", encoding="utf-8")
        result = ServerResult(status="failed", error_code="training.out_of_memory")
        (job_dir / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")

    fake.spawn = runner
    args = ["train", str(project / "recipe.json"), "--assistant", "destek"]
    assert main([*args, "--ssh", "gpu-box", "--project", str(project)]) == 1
    captured = capsys.readouterr()
    assert "Sending the dataset to gpu-box" in captured.out
    assert "step 1/2  loss 2.5000" in captured.out
    assert "ran out of" in captured.err.lower()
    [run_dir] = (project / "assistants" / "destek" / "runs").iterdir()
    run = read_ssh_run(run_dir)
    assert run is not None and run.state == "failed"

    assert main(["remote", "status", run_dir.name, "--project", str(project)]) == 0
    assert f"Run {run_dir.name}: failed on gpu-box, step 1" in capsys.readouterr().out
