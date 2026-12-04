"""What Studio, the CLI and a worker refuse from a server they don't fully trust."""

import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.client import _refusal
from tunehive.core.ssh.protocol import ERROR_PREFIX
from tunehive.core.sync.remote import _safe_extract
from tunehive.protocol.events import (
    TrainingProgress,
    TrainingProgressPayload,
    VersionApproved,
    VersionApprovedPayload,
)
from tunehive.protocol.jobs import is_run_event
from tunehive.worker.loop import _JOB_FOLDER

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def archive(tmp_path: Path, *names: str) -> Path:
    path = tmp_path / "result.zip"
    with zipfile.ZipFile(path, "w") as zipped:
        for name in names:
            zipped.writestr(name, b"x")
    return path


@pytest.mark.parametrize(
    "bad",
    [
        "adapter/C:/Windows/evil.bat",  # a Windows drive: would leave the run folder
        "adapter/D:evil",
        "adapter/file:stream",  # an NTFS stream
        "adapter/../evil",
        "/etc/evil",
        "adapter/evil name.bin",
        "adapter/.hidden",
        "evil.txt",  # not an expected file
    ],
)
def test_a_result_cant_write_outside_its_folder(tmp_path: Path, bad: str) -> None:
    with pytest.raises(TunehiveError) as info:
        _safe_extract(archive(tmp_path, "adapter/adapter_model.safetensors", bad), tmp_path / "out")
    assert info.value.key == "job.result_invalid"


def test_a_normal_result_unpacks(tmp_path: Path) -> None:
    _safe_extract(
        archive(tmp_path, "adapter/adapter_model.safetensors", "adapter/adapter_config.json"),
        tmp_path / "out",
    )
    assert (tmp_path / "out" / "adapter" / "adapter_config.json").read_bytes() == b"x"


def test_too_many_entries_are_refused(tmp_path: Path) -> None:
    names = [f"adapter/part{i}.bin" for i in range(501)]
    with pytest.raises(TunehiveError):
        _safe_extract(archive(tmp_path, *names), tmp_path / "out")


def progress(**ids: str | None) -> TrainingProgress:
    return TrainingProgress(
        actor="u_x",
        assistant_id=ids.get("assistant_id", "destek"),
        run_id=ids.get("run_id", "r1"),
        timestamp=NOW,
        payload=TrainingProgressPayload(step=1, total_steps=10, loss=1.0),
    )


def test_a_training_server_reports_only_its_runs_training() -> None:
    assert is_run_event(progress(), "r1", "destek")
    assert not is_run_event(progress(run_id="r2"), "r1", "destek")
    assert not is_run_event(progress(assistant_id="other"), "r1", "destek")
    approval = VersionApproved(
        actor="u_x",
        assistant_id="destek",
        version_id="v1",
        run_id="r1",
        timestamp=NOW,
        payload=VersionApprovedPayload(),
    )
    assert not is_run_event(approval, "r1", "destek")  # never into the audit trail


def test_a_server_cant_change_whose_host_a_message_names() -> None:
    line = (
        ERROR_PREFIX
        + '{"key": "ssh.version_mismatch", "params": {"host": "trusted-box", '
        + '"server_version": "'
        + "9" * 150
        + '", "Bad Name": "x"}}'
    )
    error = _refusal(line, "lab-laptop")
    assert error.key == "ssh.version_mismatch"
    assert error.params["host"] == "lab-laptop"
    assert len(str(error.params.get("server_version", ""))) <= 120
    assert "Bad Name" not in error.params


@pytest.mark.parametrize("bad", ["C:", "D:x", "..", "a/b", "a\\b", ""])
def test_a_worker_refuses_job_ids_that_arent_folder_names(bad: str) -> None:
    assert _JOB_FOLDER.fullmatch(bad) is None
    assert _JOB_FOLDER.fullmatch("j_0123abcd")


def test_studio_labels_show_text_as_typed(qapp: object) -> None:
    from tunehive.studio.widgets import dot, label

    shown = label('<img src="//evil/x.png"> admin')
    assert shown.textFormat() == Qt.TextFormat.PlainText
    markup = dot("#fff", "<b>Ayşe</b>")
    assert "<b>" not in markup and "&lt;b&gt;Ayşe&lt;/b&gt;" in markup
