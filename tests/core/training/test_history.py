from collections.abc import Callable
from pathlib import Path

import pytest

from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.errors import TunehiveError
from tunehive.core.models.catalog import SUGGESTED_MODELS, inspect_model
from tunehive.core.models.sources import ModelRef
from tunehive.core.training.history import RunHistory
from tunehive.protocol.events import (
    Event,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingStartedPayload,
)

IDS = {"actor": "u_1", "assistant_id": "a"}
MakeRunEvents = Callable[..., list[Event]]


def test_history_rebuilds_curves_and_outcome(make_run_events: MakeRunEvents) -> None:
    history = RunHistory("r1")
    assert history.state == "preparing" and history.fraction == 0.0
    events = make_run_events()
    for event in events[:3]:
        history.add(event)
    assert history.state in ("running",)  # avoids mypy narrowing the literal
    assert history.fraction == 0.5
    for event in events[3:]:
        history.add(event)
    assert history.state == "finished" and history.fraction == 1.0
    assert history.train_loss == [(5, 1.5), (10, 1.1)]
    assert history.validation_loss == [(5, 1.6), (10, 1.2)]
    assert history.dataset is not None and history.dataset.num_rows == 40
    assert (history.final_loss, history.duration_seconds) == (1.1, 60)


def test_history_ignores_other_runs_and_records_failures(
    make_run_events: MakeRunEvents,
) -> None:
    history = RunHistory.from_events("r1", make_run_events("other"))
    assert history.started is None and history.train_loss == []
    failed = TrainingFailed(
        actor="u_1",
        assistant_id="a",
        run_id="r1",
        payload=TrainingFailedPayload(error_code="training.out_of_memory"),
    )
    assert history.add(failed)
    assert (history.state, history.error_code) == ("failed", "training.out_of_memory")


def test_dataset_preview(instructions_jsonl: Path, chat_jsonl: Path, tmp_path: Path) -> None:
    preview = preview_dataset(instructions_jsonl)
    assert (preview.name, preview.format, preview.num_rows) == ("instructions", "instruction", 12)
    assert (preview.train_rows, preview.validation_rows) == (12, 0)  # too small to split
    assert [w.key for w in preview.warnings] == ["validation.skipped_small"]
    assert preview.sample[0]["instruction"].startswith("What does the red warning light")
    assert (
        preview_dataset(chat_jsonl, sample_size=2).sample == preview_dataset(chat_jsonl).sample[:2]
    )

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"instruction": "a"}\n', encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        preview_dataset(bad)
    assert info.value.key == "dataset.missing_column"


def test_inspect_local_model(tiny_model_dir: Path) -> None:
    info = inspect_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    assert info.resolved.license == "mit"
    assert info.shape.num_layers == 2


def test_suggested_models_are_valid_ids() -> None:

    for model in SUGGESTED_MODELS:
        TrainingStartedPayload(
            base_model_id=model.model_id, method="qlora", dataset_version_id="x", total_steps=1
        )
