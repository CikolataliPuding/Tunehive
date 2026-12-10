"""Studio without a console (pythonw): stdout and stderr go to studio.log."""

import io
import sys
from pathlib import Path

import pytest

from tunehive.studio.app import MAX_LOG_BYTES, STUDIO_LOG, use_log_for_missing_streams


def test_missing_streams_write_to_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    path = use_log_for_missing_streams(tmp_path)
    assert path == tmp_path / STUDIO_LOG
    assert sys.stdout is not None and sys.stderr is not None
    # What a progress bar does when it closes: it must have somewhere to write.
    from tqdm import tqdm  # type: ignore[import-untyped]

    for _ in tqdm(range(3), desc="Creating parquet"):
        pass
    sys.stderr.write("a library's warning\n")
    sys.stderr.flush()
    text = path.read_text("utf-8")
    assert "Creating parquet" in text
    assert "a library's warning" in text
    sys.stdout.close()


def test_a_large_log_is_kept_once_and_started_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / STUDIO_LOG
    log.write_bytes(b"x" * (MAX_LOG_BYTES + 1))
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    use_log_for_missing_streams(tmp_path)
    assert (tmp_path / "studio.log.old").stat().st_size == MAX_LOG_BYTES + 1
    assert log.stat().st_size == 0
    assert isinstance(sys.stdout, io.StringIO)  # an existing stream is left alone
    sys.stderr.close()


def test_nothing_changes_with_a_console(tmp_path: Path) -> None:
    assert use_log_for_missing_streams(tmp_path) is None
    assert not (tmp_path / STUDIO_LOG).exists()
