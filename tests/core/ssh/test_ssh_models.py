"""Base models on an SSH server: status, sending from this computer, downloading there."""

import json
from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.models.sources import model_on_server
from tunehive.core.ssh import agent as agent_module
from tunehive.core.ssh.agent import MARKER_FILE, MODELS_DIR
from tunehive.core.ssh.client import SshServer
from tunehive.core.ssh.fake import FakeSsh
from tunehive.core.ssh.models import (
    LocalModel,
    download_on_server,
    file_sha256,
    model_status,
    send_model,
)

MODEL = "test-org/tiny-model"


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSsh:
    # The server's Hugging Face cache is empty.
    monkeypatch.setattr(agent_module, "_in_hf_cache", lambda _model, _revision: False)
    return FakeSsh(tmp_path / "server")


@pytest.fixture
def server(fake: FakeSsh) -> SshServer:
    return SshServer("lab", runner=fake)


def a_local_model(folder: Path) -> LocalModel:
    files = {
        "config.json": b'{"model_type": "gpt2"}',
        "model.safetensors": b"\x00" * 3000,
        "tokenizer/tokenizer.json": b"{}",
    }
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return LocalModel(folder=folder, files=sorted(files), size_bytes=sum(map(len, files.values())))


def model_folder(fake: FakeSsh) -> Path:
    return fake.home / MODELS_DIR / "test-org" / "tiny-model"


def test_a_missing_model_is_sent_and_then_ready(
    server: SshServer, fake: FakeSsh, tmp_path: Path
) -> None:
    before = model_status(server, MODEL, "abc123")
    assert before.state == "missing"
    assert before.free_disk_bytes is not None

    local = a_local_model(tmp_path / "here")
    progress: list[tuple[int, int]] = []
    after = send_model(server, MODEL, "abc123", lambda d, t: progress.append((d, t)), local=local)
    assert after is not None
    assert after.state == "ready"
    assert after.revision == "abc123"
    assert after.size_bytes is not None
    assert after.size_bytes >= local.size_bytes
    assert progress[0] == (0, local.size_bytes)
    assert progress[-1] == (local.size_bytes, local.size_bytes)

    folder = model_folder(fake)
    assert (folder / "tokenizer" / "tokenizer.json").read_bytes() == b"{}"
    assert json.loads((folder / MARKER_FILE).read_text())["revision"] == "abc123"
    assert not folder.with_name("tiny-model.incoming").exists()
    # Training on the server now finds it there, without Hugging Face.
    ref = model_on_server(MODEL, "abc123", fake.home / MODELS_DIR)
    assert ref.source == "local"
    assert Path(ref.ref) == folder


def test_an_interrupted_transfer_resumes(server: SshServer, fake: FakeSsh, tmp_path: Path) -> None:
    local = a_local_model(tmp_path / "here")
    calls = 0

    def stop_after_first_file() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    assert send_model(server, MODEL, None, cancelled=stop_after_first_file, local=local) is None
    assert model_status(server, MODEL, None).state == "missing"  # not in place half-sent

    fake.calls.clear()
    assert send_model(server, MODEL, None, local=local) is not None
    puts = [command for _host, command in fake.calls if " model-put " in command]
    assert len(puts) == len(local.files) - 1  # the first file was not sent again


def test_a_damaged_file_is_refused(server: SshServer, tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"{}")
    with pytest.raises(TunehiveError) as raised:
        server.call(["model-put", MODEL, "config.json", "0" * 64], stdin=path)
    assert raised.value.key == "ssh.model_damaged"
    with pytest.raises(TunehiveError) as raised:
        server.call(["model-done", MODEL])
    assert raised.value.key == "ssh.model_incomplete"


@pytest.mark.parametrize(
    "args",
    [
        ["model-put", MODEL, "../../.bashrc"],
        ["model-put", MODEL, "/etc/passwd"],
        ["model-put", MODEL, "a/./b"],
        ["model-put", "../evil/x", "config.json"],
        ["model-status", "evil"],
        ["model-status", "a/b/c"],
        ["model-download", MODEL, "--revision", "../x"],
    ],
)
def test_paths_never_leave_the_model_folder(
    args: list[str], server: SshServer, fake: FakeSsh, tmp_path: Path
) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"x")
    sha = file_sha256(path)
    full = [*args, sha] if args[0] == "model-put" else args
    with pytest.raises(TunehiveError) as raised:
        server.call(full, stdin=path)
    assert raised.value.key == "ssh.invalid_request"
    assert not (fake.home.parent / ".bashrc").exists()


def test_the_server_downloads_the_model_itself(
    server: SshServer, fake: FakeSsh, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    asked: list[tuple[str, str | None]] = []

    def snapshot_download(repo_id: str, revision: str | None, local_dir: Path) -> str:
        asked.append((repo_id, revision))
        Path(local_dir, "config.json").write_text("{}", encoding="utf-8")
        Path(local_dir, ".cache").mkdir()
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    status = download_on_server(server, MODEL, "main")
    assert status.state == "ready"
    assert asked == [(MODEL, "main")]
    assert not (model_folder(fake) / ".cache").exists()


def test_a_failed_download_explains_itself(
    server: SshServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    def offline(repo_id: str, revision: str | None, local_dir: Path) -> str:
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    with pytest.raises(TunehiveError) as raised:
        download_on_server(server, MODEL, None)
    assert raised.value.key == "ssh.model_download_failed"
    assert raised.value.params["host"] == "lab"


def test_a_model_in_the_servers_cache_counts(
    server: SshServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_module, "_in_hf_cache", lambda _model, _revision: True)
    assert model_status(server, MODEL, "main").state == "cached"
