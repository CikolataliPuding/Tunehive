"""Advanced training settings: defaults change nothing, every knob reaches the trainer,
remote runs carry them, and settings this computer can't run are refused early."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.sync.remote import remote_training, server_training_config
from tunehive.core.training import runner
from tunehive.core.training.callback import EventCallback, ProgressThrottle, RunContext
from tunehive.core.training.config import AdvancedSettings, TrainingConfig
from tunehive.core.training.record import read_run_record
from tunehive.core.training.runner import check_advanced, run_training
from tunehive.protocol.events import Event, TrainingFinished, TrainingStarted
from tunehive.protocol.jobs import RemoteTraining

MakeConfig = Callable[..., TrainingConfig]
SHA = "a" * 64
EXPERT = AdvancedSettings(
    lr_scheduler="cosine",
    warmup_ratio=0.25,
    weight_decay=0.01,
    max_grad_norm=0.5,
    optimizer="adafactor",
    packing=True,
    neftune_noise_alpha=5.0,
    use_rslora=True,
    use_dora=True,
)


def test_defaults_are_what_tunehive_always_did(make_config: MakeConfig) -> None:
    config = make_config()
    assert config.advanced == AdvancedSettings()
    assert not set(config.hyperparameters()) & set(AdvancedSettings.model_fields)
    # A recipe from before this change still reads.
    assert TrainingConfig.model_validate(config.model_dump(exclude={"advanced"})) == config


def test_only_changed_settings_are_shared_as_hyperparameters(make_config: MakeConfig) -> None:
    values = make_config(advanced=EXPERT).hyperparameters()
    assert values["lr_scheduler"] == "cosine"
    assert values["optimizer"] == "adafactor"
    assert values["use_dora"] is True
    assert "completion_only_loss" not in values  # unchanged
    assert "early_stopping_patience" not in values


def test_every_setting_reaches_the_trainer(
    make_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: dict[str, Any] = {}
    original = runner._build_trainer

    def spy(*args: Any, **kwargs: Any) -> Any:
        trainer = original(*args, **kwargs)
        built["args"] = trainer.args
        built["peft"] = trainer.model.peft_config["default"]
        return trainer

    monkeypatch.setattr(runner, "_build_trainer", spy)
    events: list[Event] = []
    config = make_config(advanced=EXPERT)
    outcome = run_training(config, events.append)

    assert outcome.status == "finished"
    args, peft = built["args"], built["peft"]
    assert getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type) == "cosine"
    assert args.warmup_steps == 0.25
    assert args.weight_decay == 0.01
    assert args.max_grad_norm == 0.5
    assert getattr(args.optim, "value", args.optim) == "adafactor"
    assert args.packing is True
    assert args.neftune_noise_alpha == 5.0
    assert peft.use_rslora is True
    assert peft.use_dora is True
    started = next(e for e in events if isinstance(e, TrainingStarted))
    assert started.payload.hyperparameters["optimizer"] == "adafactor"
    assert read_run_record(config.output_dir).config.advanced == EXPERT


def test_learning_from_the_whole_text_can_be_chosen(
    make_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    original = runner._build_trainer

    def spy(*args: Any, **kwargs: Any) -> Any:
        trainer = original(*args, **kwargs)
        seen["completion_only_loss"] = trainer.args.completion_only_loss
        return trainer

    monkeypatch.setattr(runner, "_build_trainer", spy)
    advanced = AdvancedSettings(completion_only_loss=False)
    assert run_training(make_config(advanced=advanced), lambda e: None).status == "finished"
    assert seen["completion_only_loss"] is False


@pytest.mark.parametrize(
    ("settings", "key"),
    [
        (AdvancedSettings(optimizer="adamw_8bit"), "training.optimizer_needs_cuda"),
        (AdvancedSettings(optimizer="paged_adamw_8bit"), "training.optimizer_needs_cuda"),
        (AdvancedSettings(attention="flash_attention_2"), "training.flash_attention_needs_cuda"),
    ],
)
def test_settings_this_computer_cant_run_are_refused(
    settings: AdvancedSettings, key: str, make_config: MakeConfig
) -> None:
    with pytest.raises(TunehiveError) as raised:
        check_advanced(settings, "cpu")
    assert raised.value.key == key
    with pytest.raises(TunehiveError):
        run_training(make_config(advanced=settings), lambda e: None)


def test_flash_attention_needs_its_package(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(TunehiveError) as raised:
        check_advanced(AdvancedSettings(attention="flash_attention_2"), "cuda")
    assert raised.value.key == "training.flash_attention_missing"


def test_remote_runs_carry_the_settings(make_config: MakeConfig, tmp_path: Path) -> None:
    from tunehive.core.models.sources import ModelRef

    hf = ModelRef(source="hf", ref="test-org/tiny-gpt2")
    plain = remote_training(make_config(model=hf), SHA)
    assert plain.advanced is None  # older workers still take default jobs
    assert "advanced" not in plain.model_dump(exclude_none=True)

    expert = remote_training(make_config(model=hf, advanced=EXPERT), SHA)
    assert expert.advanced == EXPERT
    again = RemoteTraining.model_validate_json(expert.model_dump_json())
    config = server_training_config(("u", "a", "r"), again, tmp_path, tmp_path / "d.jsonl")
    assert config.advanced == EXPERT
    default = server_training_config(("u", "a", "r"), plain, tmp_path, tmp_path / "d.jsonl")
    assert default.advanced == AdvancedSettings()


class _State:
    def __init__(self, step: int) -> None:
        self.global_step = step


class _Control:
    should_training_stop = False


def test_early_stopping_waits_for_the_patience() -> None:
    callback = EventCallback(
        RunContext("u", "a", "r"),
        lambda e: None,
        total_steps=100,
        throttle=ProgressThrottle(0),
        cancel_requested=lambda: False,
        early_stopping_patience=2,
    )
    control = _Control()
    for step, loss in ((10, 1.0), (20, 0.9), (30, 0.95), (40, 0.91)):
        callback.on_evaluate(None, _State(step), control, {"eval_loss": loss})  # type: ignore[arg-type]
    assert control.should_training_stop is True
    assert callback.stopped_early

    patient = EventCallback(
        RunContext("u", "a", "r"),
        lambda e: None,
        total_steps=100,
        throttle=ProgressThrottle(0),
        cancel_requested=lambda: False,
    )
    control = _Control()
    for step, loss in ((10, 1.0), (20, 1.1), (30, 1.2), (40, 1.3)):
        patient.on_evaluate(None, _State(step), control, {"eval_loss": loss})  # type: ignore[arg-type]
    assert control.should_training_stop is False  # off by default


def test_early_stopping_ends_a_real_run_normally(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from tunehive.core.training import callback as callback_module
    from tunehive.core.training.config import ValidationSettings

    rows = [
        {"instruction": f"What is part {i}?", "output": f"Part {i} is a valve."} for i in range(40)
    ]
    dataset = tmp_path / "parts.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # The validation loss only gets worse, so patience 1 stops after the second pass.
    monkeypatch.setattr(
        callback_module,
        "validation_metrics",
        lambda _metrics, step: {"val_loss": float(step), "perplexity": 1.0, "step": float(step)},
    )
    events: list[Event] = []
    config = make_config(
        dataset_path=dataset,
        max_steps=40,
        validation=ValidationSettings(passes=10),
        advanced=AdvancedSettings(early_stopping_patience=1),
    )
    outcome = run_training(config, events.append)
    assert outcome.status == "finished"
    assert isinstance(events[-1], TrainingFinished)
    assert read_run_record(config.output_dir).completed_steps == 8  # passes at steps 4 and 8
