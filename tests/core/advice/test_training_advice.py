from dataclasses import replace

from tunehive.core.advice import AdviceAction
from tunehive.core.advice.training import (
    TrainingPlan,
    few_examples_advice,
    learning_rate_advice,
    memory_advice,
    overfitting_advice,
    run_advice,
    settings_advice,
)
from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.datasets.preview import DatasetPreview
from tunehive.core.models.vram import GIB, MemoryEstimate
from tunehive.core.training.history import RunHistory
from tunehive.protocol.events import TrainingStartedPayload

PLAN = TrainingPlan(
    method="qlora",
    num_epochs=2.0,
    learning_rate=2e-4,
    lora_r=16,
    batch_size=4,
    max_length=512,
    gradient_checkpointing=True,
)


def keys(advice: list) -> list[str]:  # type: ignore[type-arg]
    return [a.key for a in advice]


def estimate(total_gib: float, available_gib: float | None = 4.0) -> MemoryEstimate:
    return MemoryEstimate(
        weights_bytes=int(total_gib * GIB),
        lora_bytes=0,
        activations_bytes=0,
        logits_bytes=0,
        overhead_bytes=0,
        available_bytes=int(available_gib * GIB) if available_gib is not None else None,
    )


def preview(num_rows: int, train_rows: int, dropped: int = 0) -> DatasetPreview:
    return DatasetPreview(
        name="d",
        format="instruction",
        num_rows=num_rows,
        version_id="v",
        sample=[],
        train_rows=train_rows,
        validation_rows=num_rows - dropped - train_rows,
        dropped_duplicates=dropped,
        warnings=[],
    )


# --- few examples ---------------------------------------------------------------------


def test_few_rows_with_many_epochs_suggests_three_epochs() -> None:
    advice = few_examples_advice(60, replace(PLAN, num_epochs=8.0))
    assert keys(advice) == ["advice.few_rows_many_epochs"]
    assert advice[0].actions == [AdviceAction(kind="set_epochs", value=3.0)]
    assert advice[0].params == {"rows": 60, "epochs": 8.0}


def test_few_rows_stay_quiet_with_early_stopping_or_enough_data() -> None:
    assert few_examples_advice(60, replace(PLAN, num_epochs=8.0, early_stopping=True)) == []
    assert few_examples_advice(500, replace(PLAN, num_epochs=8.0)) == []
    assert few_examples_advice(60, replace(PLAN, num_epochs=4.0)) == []


def test_large_rank_on_little_data_suggests_a_smaller_one() -> None:
    advice = few_examples_advice(150, replace(PLAN, lora_r=64))
    assert keys(advice) == ["advice.few_rows_large_rank"]
    assert advice[0].actions == [AdviceAction(kind="set_lora_rank", value=16)]
    assert few_examples_advice(150, replace(PLAN, lora_r=32)) == []


# --- learning rate --------------------------------------------------------------------


def test_learning_rate_far_outside_the_usual_range() -> None:
    high = learning_rate_advice(replace(PLAN, learning_rate=5e-3))
    assert keys(high) == ["advice.learning_rate_high"]
    assert high[0].params == {"learning_rate": 0.005, "suggested": 0.0002}
    assert keys(learning_rate_advice(replace(PLAN, learning_rate=1e-6))) == [
        "advice.learning_rate_low"
    ]


def test_usual_learning_rates_are_left_alone() -> None:
    for rate in (1e-5, 5e-5, 2e-4, 1e-3):
        assert learning_rate_advice(replace(PLAN, learning_rate=rate)) == []


# --- memory ---------------------------------------------------------------------------


def test_tight_memory_offers_the_changes_that_apply() -> None:
    plan = replace(PLAN, method="lora", gradient_checkpointing=False, batch_size=4)
    lengths = LengthStats(totals=[100] * 20, prompts=[50] * 20)
    advice = memory_advice(estimate(3.6), plan, lengths)
    assert keys(advice) == ["advice.memory_tight"]
    assert advice[0].params == {"percent": 90}
    assert advice[0].actions == [
        AdviceAction(kind="set_method", value="qlora"),
        AdviceAction(kind="enable_checkpointing"),
        AdviceAction(kind="set_batch_size", value=2),
        AdviceAction(kind="set_max_length", value=128),
    ]


def test_too_large_memory_without_cuda_or_shorter_length() -> None:
    plan = replace(PLAN, method="lora", batch_size=1)
    advice = memory_advice(estimate(5.0), plan, cuda=False)
    assert keys(advice) == ["advice.memory_too_large"]
    assert advice[0].actions == []


def test_memory_that_fits_or_is_unknown_gives_no_advice() -> None:
    assert memory_advice(estimate(1.0), PLAN) == []
    assert memory_advice(estimate(9.0, None), PLAN) == []
    assert memory_advice(None, PLAN) == []


# --- all settings ---------------------------------------------------------------------


def test_settings_advice_puts_memory_first_and_reads_the_dataset() -> None:
    plan = replace(PLAN, learning_rate=0.01, num_epochs=10.0)
    advice = settings_advice(plan, preview(100, 50, dropped=40), estimate(5.0))
    assert keys(advice) == [
        "advice.memory_too_large",
        "advice.learning_rate_high",
        "advice.few_rows_many_epochs",
        "advice.many_duplicates",
    ]


def test_default_settings_give_no_advice() -> None:
    assert settings_advice(PLAN, preview(1000, 900), estimate(1.0)) == []
    assert settings_advice(PLAN, None) == []


# --- overfitting ----------------------------------------------------------------------

TRAIN = [(step, 2.0 - step / 100) for step in range(10, 101, 10)]
RISING = [(20, 1.5), (40, 1.2), (60, 1.3), (80, 1.4), (100, 1.5)]


def test_rising_validation_loss_suggests_the_best_epoch_count() -> None:
    advice = overfitting_advice(TRAIN, RISING, total_steps=100, num_epochs=5.0)
    assert keys(advice) == ["advice.overfitting_epochs"]
    assert advice[0].params == {"rise": 25, "passes": 3, "epochs": 2.0}
    assert advice[0].actions == [AdviceAction(kind="set_epochs", value=2.0)]


def test_rising_validation_loss_without_known_epochs() -> None:
    advice = overfitting_advice(TRAIN, RISING)
    assert keys(advice) == ["advice.overfitting"]
    assert advice[0].actions == []


def test_no_overfitting_advice_for_noise_or_short_curves() -> None:
    falling = [(20, 1.5), (40, 1.2), (60, 1.1), (80, 1.0), (100, 0.9)]
    wiggle = [(20, 1.5), (40, 1.2), (60, 1.22), (80, 1.21), (100, 1.23)]
    recent = [(20, 1.5), (40, 1.4), (60, 1.2), (80, 1.3), (100, 1.4)]
    assert overfitting_advice(TRAIN, falling) == []
    assert overfitting_advice(TRAIN, wiggle) == []
    assert overfitting_advice(TRAIN, recent) == []  # lowest only two passes ago
    assert overfitting_advice(TRAIN, RISING[:3]) == []


def test_no_overfitting_advice_when_training_loss_rises_too() -> None:
    rising_train = [(step, 1.0 + step / 100) for step in range(10, 101, 10)]
    assert overfitting_advice(rising_train, RISING) == []
    assert overfitting_advice([], RISING) == []


def test_run_advice_reads_the_runs_epochs() -> None:
    history = RunHistory("r1")
    history.train_loss, history.validation_loss = TRAIN, RISING
    history.started = TrainingStartedPayload(
        base_model_id="m/x",
        method="qlora",
        dataset_version_id="v",
        total_steps=100,
        hyperparameters={"num_epochs": 5.0},
    )
    assert keys(run_advice(history)) == ["advice.overfitting_epochs"]
    history.started = history.started.model_copy(
        update={"hyperparameters": {"num_epochs": 5.0, "max_steps": 100}}
    )
    assert keys(run_advice(history)) == ["advice.overfitting"]
