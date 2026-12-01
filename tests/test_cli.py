from pathlib import Path

import pytest

from tunehive.cli import format_duration, format_event, main
from tunehive.core.training.callback import RunIds
from tunehive.protocol.events import (
    TrainingFailed,
    TrainingFailedPayload,
    TrainingProgress,
    TrainingProgressPayload,
)

IDS: RunIds = {"actor": "u_1", "assistant_id": "asst", "run_id": "r1"}


@pytest.mark.parametrize(
    ("seconds", "text"), [(5, "5s"), (65, "1m 05s"), (3725, "1h 02m"), (0.4, "0s")]
)
def test_format_duration(seconds: float, text: str) -> None:
    assert format_duration(seconds) == text


def test_format_progress_and_failure() -> None:
    progress = TrainingProgress(
        **IDS,
        payload=TrainingProgressPayload(step=3, total_steps=10, loss=1.23456, eta_seconds=70),
    )
    assert format_event(progress) == "step 3/10  loss 1.2346  ETA 1m 10s"
    failed = TrainingFailed(
        **IDS, payload=TrainingFailedPayload(error_code="training.qlora_needs_cuda")
    )
    assert format_event(failed) == "Training failed: QLoRA needs an NVIDIA GPU with CUDA."


def test_invalid_config_is_reported_plainly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"assistant_id": "a", "batch_size": 0}', encoding="utf-8")
    assert main(["train", str(config), "--project", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "batch_size" in err and "model" in err


def test_events_without_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["events", "--project", str(tmp_path)]) == 0
    assert "No events yet." in capsys.readouterr().out


def test_project_and_assistant_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "bakım"
    assert main(["init", str(project)]) == 0
    assert "Created project 'bakım'" in capsys.readouterr().out

    assert main(["assistant", "create", "Bakım asistanı", "--project", str(project)]) == 0
    out = capsys.readouterr().out
    assert "Assistant 'Bakım asistanı' created (bakim-asistani)" in out
    assert "--assistant bakim-asistani" in out

    assert main(["assistant", "list", "--project", str(project)]) == 0
    assert "bakim-asistani" in capsys.readouterr().out
    assert main(["runs", "bakim-asistani", "--project", str(project)]) == 0
    assert "No runs yet." in capsys.readouterr().out

    assert main(["events", "--project", str(project / "assistants")]) == 0
    assert "Assistant 'Bakım asistanı' created" in capsys.readouterr().out


def test_errors_are_plain_messages(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["assistant", "list", "--project", str(tmp_path)]) == 1
    assert "Run 'tunehive init' first." in capsys.readouterr().err

    main(["init", str(tmp_path)])
    recipe = tmp_path / "recipe.json"
    recipe.write_text('{"model": {"ref": "x/y"}, "dataset_path": "d.jsonl"}', encoding="utf-8")
    code = main(["train", str(recipe), "--assistant", "nope", "--project", str(tmp_path)])
    assert code == 1
    assert "There is no assistant 'nope'" in capsys.readouterr().err


def test_whoami(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["whoami", "--set-name", "Ayşe"]) == 0
    assert capsys.readouterr().out.startswith("Ayşe (u_")
