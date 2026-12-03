"""Trying a finished run with your own questions, in a subprocess like evaluation."""

from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.trying import (
    ANSWERS_FILE,
    MAX_QUESTIONS,
    TryJob,
    TryProcess,
    try_run,
)
from tunehive.core.models.sources import ModelRef
from tunehive.core.training.config import LoraSettings, TrainingConfig
from tunehive.core.training.record import read_run_record
from tunehive.core.training.runner import run_training


@pytest.fixture
def run_dir(tiny_model_dir: Path, instructions_jsonl: Path, tmp_path: Path) -> Path:
    config = TrainingConfig(
        assistant_id="destek",
        run_id="run-a",
        model=ModelRef(source="local", ref=str(tiny_model_dir)),
        dataset_path=instructions_jsonl,
        output_dir=tmp_path / "run-a",
        device="cpu",
        lora=LoraSettings(r=4, alpha=8, target_modules=["c_attn"]),
        max_steps=2,
        batch_size=4,
        max_length=64,
        progress_interval_seconds=0.0,
    )
    run_training(config, lambda e: None)
    return config.output_dir


SETTINGS = GenerationSettings(max_new_tokens=8)


def test_both_models_answer_each_question(run_dir: Path) -> None:
    record = read_run_record(run_dir)
    questions = ["How often is the filter replaced?", "Yağ basıncı düşükse ne yapılır?"]
    result = try_run(record, run_dir, questions, SETTINGS)
    assert result.run_id == "run-a"
    assert [a.question for a in result.answers] == questions
    assert all(isinstance(a.base, str) and isinstance(a.trained, str) for a in result.answers)
    assert result.settings.max_new_tokens == 8


def test_a_cancelled_run_cannot_be_tried(run_dir: Path) -> None:
    record = read_run_record(run_dir)
    cancelled = record.model_copy(update={"status": "cancelled"})
    with pytest.raises(TunehiveError) as raised:
        try_run(cancelled, run_dir, ["q"], SETTINGS)
    assert raised.value.key == "evaluation.run_not_finished"


def test_questions_are_limited() -> None:
    with pytest.raises(ValueError):
        TryJob(run_dir=Path("."), questions=[])
    with pytest.raises(ValueError):
        TryJob(run_dir=Path("."), questions=["q"] * (MAX_QUESTIONS + 1))


def test_the_subprocess_writes_the_answers_next_to_the_run(run_dir: Path) -> None:
    logs: list[str] = []
    process = TryProcess(
        TryJob(run_dir=run_dir, questions=["What does the red light mean?"], settings=SETTINGS),
        on_log=logs.append,
    )
    result = process.run()
    assert result is not None
    assert len(result.answers) == 1
    assert (run_dir / ANSWERS_FILE).is_file()


def test_a_broken_run_folder_fails_plainly(tmp_path: Path) -> None:
    process = TryProcess(TryJob(run_dir=tmp_path, questions=["q"], settings=SETTINGS))
    with pytest.raises(TunehiveError) as raised:
        process.run()
    assert raised.value.key == "evaluation.unexpected_error"
