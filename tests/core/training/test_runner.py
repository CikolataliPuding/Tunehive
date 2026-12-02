"""Runs real (tiny) LoRA training in-process on the CPU."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.models.sources import ModelRef
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import read_run_record
from tunehive.core.training.runner import run_training
from tunehive.protocol.events import (
    DatasetLoaded,
    Event,
    TrainingCancelled,
    TrainingFinished,
    TrainingProgress,
    TrainingStarted,
    dump_event,
)

MakeConfig = Callable[..., TrainingConfig]


def test_tiny_lora_run_emits_events_and_writes_outputs(
    make_config: MakeConfig, tiny_model_dir: Path, tmp_path: Path
) -> None:
    events: list[Event] = []
    config = make_config()

    outcome = run_training(config, events.append)

    types = [e.type for e in events]
    assert types[:2] == ["dataset.loaded", "training.started"]
    assert types[-1] == "training.finished"
    assert outcome.status == "finished"

    loaded, started, finished = events[0], events[1], events[-1]
    assert isinstance(loaded, DatasetLoaded) and loaded.payload.num_rows == 12
    assert loaded.payload.dataset_name == "instructions"
    assert isinstance(started, TrainingStarted)
    assert started.payload.base_model_id == f"local/{tiny_model_dir.name}"
    assert started.payload.base_model_license == "mit"
    assert started.payload.total_steps == 4
    progress = [e for e in events if isinstance(e, TrainingProgress)]
    assert [p.payload.step for p in progress] == [1, 2, 3, 4]
    assert isinstance(finished, TrainingFinished)

    # No local paths leak into any event.
    for event in events:
        line = dump_event(event)
        assert str(tmp_path) not in line and str(tiny_model_dir) not in line

    assert (outcome.adapter_dir is not None) and (
        outcome.adapter_dir / "adapter_model.safetensors"
    ).is_file()
    record = read_run_record(config.output_dir)
    assert record.status == "finished"
    assert record.completed_steps == 4
    assert record.dataset.version_id == loaded.payload.dataset_version_id
    assert {"torch", "transformers", "peft", "trl"} <= record.library_versions.keys()
    assert record.config == config


def test_chat_dataset_trains_with_the_model_chat_template(
    make_config: MakeConfig, chat_jsonl: Path
) -> None:
    events: list[Event] = []
    config = make_config(dataset_path=chat_jsonl)

    outcome = run_training(config, events.append)

    loaded = events[0]
    assert isinstance(loaded, DatasetLoaded)
    assert (loaded.payload.format, loaded.payload.num_rows) == ("chat", 8)
    assert outcome.status == "finished"
    assert outcome.final_loss is not None
    record = read_run_record(config.output_dir)
    assert (record.dataset.format, record.dataset.template_id) == ("chat", "chat-v1")
    assert record.peak_memory_bytes is None  # CPU run


def test_chat_needs_a_model_with_a_chat_template(
    make_config: MakeConfig, tiny_model_dir: Path, chat_jsonl: Path, tmp_path: Path
) -> None:
    plain = tmp_path / "no-template"
    shutil.copytree(tiny_model_dir, plain)
    (plain / "chat_template.jinja").unlink(missing_ok=True)
    tokenizer_config = plain / "tokenizer_config.json"
    settings = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    settings.pop("chat_template", None)
    tokenizer_config.write_text(json.dumps(settings), encoding="utf-8")

    config = make_config(dataset_path=chat_jsonl, model=ModelRef(source="local", ref=str(plain)))
    with pytest.raises(TunehiveError) as info:
        run_training(config, lambda e: None)
    assert info.value.key == "dataset.chat_needs_template"


def test_cancel_stops_early_without_saving_adapter(make_config: MakeConfig) -> None:
    events: list[Event] = []
    config = make_config(max_steps=50)

    def cancel_after_two_steps() -> bool:
        return any(isinstance(e, TrainingProgress) and e.payload.step >= 2 for e in events)

    outcome = run_training(config, events.append, cancel_after_two_steps)

    assert outcome.status == "cancelled"
    assert isinstance(events[-1], TrainingCancelled)
    assert 2 <= events[-1].payload.step < 50
    assert outcome.adapter_dir is None
    assert read_run_record(config.output_dir).status == "cancelled"


def test_qlora_on_cpu_is_refused_before_loading(make_config: MakeConfig) -> None:
    config = make_config(method="qlora")
    with pytest.raises(TunehiveError) as info:
        run_training(config, lambda e: None)
    assert info.value.key == "training.qlora_needs_cuda"


def test_missing_local_model_is_a_plain_error(make_config: MakeConfig, tmp_path: Path) -> None:
    config = make_config(model=ModelRef(source="local", ref=str(tmp_path / "no-model")))
    with pytest.raises(TunehiveError) as info:
        run_training(config, lambda e: None)
    assert info.value.key == "model.not_found"


def test_trains_from_a_parquet_file(make_config: MakeConfig, tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [{"question": f"Soru {i}?", "answer": f"Cevap {i}."} for i in range(12)]
    path = tmp_path / "qa.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    events: list[Event] = []
    run_training(make_config(dataset_path=path, max_steps=1), events.append)
    loaded = next(e for e in events if isinstance(e, DatasetLoaded))
    assert (loaded.payload.dataset_name, loaded.payload.num_rows) == ("qa", 12)
    assert events[-1].type == "training.finished"
