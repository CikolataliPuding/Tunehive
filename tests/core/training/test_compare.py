"""Comparing two real (tiny) runs: settings that differ, results side by side."""

from collections.abc import Callable
from pathlib import Path

import pytest

from tunehive.core.training.compare import compare_runs
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import RunRecord, read_run_record
from tunehive.core.training.runner import run_training

MakeConfig = Callable[..., TrainingConfig]


@pytest.fixture
def two_runs(make_config: MakeConfig, tmp_path: Path) -> list[RunRecord]:
    records = []
    for run_id, rate in (("run-a", 2e-4), ("run-b", 5e-4)):
        config = make_config(run_id=run_id, learning_rate=rate, output_dir=tmp_path / run_id)
        run_training(config, lambda e: None)
        records.append(read_run_record(config.output_dir))
    return records


def test_only_the_differences(two_runs: list[RunRecord]) -> None:
    comparison = compare_runs(two_runs, only_differences=True)
    assert comparison.run_ids == ["run-a", "run-b"]
    assert [row.name for row in comparison.settings] == ["learning_rate"]
    assert comparison.settings[0].values == [2e-4, 5e-4]
    assert comparison.same_dataset
    results = {row.name: row for row in comparison.results}
    assert results["status"].values == ["finished", "finished"]
    assert results["steps"].values == ["4/4", "4/4"]
    assert all(isinstance(v, float) for v in results["final_loss"].values)


def test_everything_side_by_side(two_runs: list[RunRecord]) -> None:
    comparison = compare_runs(two_runs)
    names = {row.name: row for row in comparison.settings}
    assert not names["base_model"].differs
    assert names["learning_rate"].differs
    assert "optimizer" in names  # advanced settings are listed too
    assert not names["optimizer"].differs


def test_different_datasets_are_flagged(two_runs: list[RunRecord]) -> None:
    other = two_runs[1].model_copy(
        update={"dataset": two_runs[1].dataset.model_copy(update={"version_id": "sha256:other"})}
    )
    assert not compare_runs([two_runs[0], other]).same_dataset


def test_the_compare_command(
    make_config: MakeConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tunehive.cli import main
    from tunehive.core.assistants.project import Project

    project = Project.init(tmp_path / "proj", name="P", actor="u")
    project.create_assistant("Destek", actor="u", sink=lambda e: None)
    runs_dir = project.runs_dir("destek")
    for run_id, rank in (("run-a", 4), ("run-b", 8)):
        from tunehive.core.training.config import LoraSettings

        config = make_config(
            run_id=run_id,
            lora=LoraSettings(r=rank, alpha=2 * rank, target_modules=["c_attn"]),
            output_dir=runs_dir / run_id,
        )
        run_training(config, lambda e: None)
    capsys.readouterr()  # the trainer's own log lines
    code = main(
        ["compare", "destek", "run-a", "run-b", "--differences", "--project", str(project.root)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "* lora_r" in out
    assert "learning_rate" not in out  # the same in both
    assert "final_loss" in out
    assert main(["compare", "destek", "run-a", "nope", "--project", str(project.root)]) == 1
