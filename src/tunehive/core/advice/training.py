"""Advice on training settings before a run, and on its loss curves during and after it."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tunehive.core.advice.data import duplicates_advice, personal_data_advice
from tunehive.core.advice.types import Advice, AdviceAction
from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.datasets.preview import DatasetPreview
from tunehive.core.models.vram import MemoryEstimate
from tunehive.core.training.history import RunHistory

FEW_ROWS = 100
"""Below this many training examples, many epochs mostly teach the examples by heart."""
MAX_EPOCHS_FOR_FEW_ROWS = 4.0
SUGGESTED_EPOCHS = 3.0
RANK_ROWS = 200
"""Below this many training examples, a large LoRA rank is room to memorize."""
LARGE_RANK = 64
SUGGESTED_RANK = 16
LOWEST_LEARNING_RATE = 1e-5
HIGHEST_LEARNING_RATE = 1e-3
SUGGESTED_LEARNING_RATE = 2e-4
LENGTH_STEP = 64
OVERFIT_PATIENCE = 3
"""Validation passes since the lowest validation loss before it counts as rising."""
OVERFIT_RISE = 0.05
"""How far (as a share) the latest validation loss must be above the lowest."""

Point = tuple[int, float]
"""(step, loss)."""


@dataclass(frozen=True)
class TrainingPlan:
    """The settings an advisor looks at; Studio builds it from the run being set up."""

    method: Literal["lora", "qlora"]
    num_epochs: float
    learning_rate: float
    lora_r: int
    batch_size: int
    max_length: int
    gradient_checkpointing: bool
    early_stopping: bool = False
    """Early stopping is on (and there is validation data for it to watch)."""


def few_examples_advice(train_rows: int, plan: TrainingPlan) -> list[Advice]:
    """Few training examples with many epochs or a large LoRA rank: likely memorization.

    Fewer than ``FEW_ROWS`` (100) examples seen more than ``MAX_EPOCHS_FOR_FEW_ROWS`` (4)
    times each, without early stopping to catch it, usually makes the model repeat its
    training answers instead of generalizing. Separately, a rank of ``LARGE_RANK`` (64)
    or more on fewer than ``RANK_ROWS`` (200) examples gives the adapter room to store
    them; ranks 8 to 16 are plenty for so little data. The presets stay below both lines.
    """
    advice: list[Advice] = []
    many_epochs = plan.num_epochs > MAX_EPOCHS_FOR_FEW_ROWS and not plan.early_stopping
    if 0 < train_rows < FEW_ROWS and many_epochs:
        advice.append(
            Advice(
                key="advice.few_rows_many_epochs",
                params={"rows": train_rows, "epochs": plan.num_epochs},
                actions=[AdviceAction(kind="set_epochs", value=SUGGESTED_EPOCHS)],
            )
        )
    if 0 < train_rows < RANK_ROWS and plan.lora_r >= LARGE_RANK:
        advice.append(
            Advice(
                key="advice.few_rows_large_rank",
                params={"rows": train_rows, "rank": plan.lora_r},
                actions=[AdviceAction(kind="set_lora_rank", value=SUGGESTED_RANK)],
            )
        )
    return advice


def learning_rate_advice(plan: TrainingPlan) -> list[Advice]:
    """A learning rate far outside what LoRA and QLoRA usually need.

    LoRA adapters usually train well between 5e-5 and 3e-4 (2e-4 is the common default).
    Above ``HIGHEST_LEARNING_RATE`` (1e-3) the loss tends to jump or diverge; below
    ``LOWEST_LEARNING_RATE`` (1e-5) the adapter barely changes in a normal run. Values
    in between are left alone: they can be deliberate.
    """
    rate = plan.learning_rate
    if rate > HIGHEST_LEARNING_RATE:
        key = "advice.learning_rate_high"
    elif rate < LOWEST_LEARNING_RATE:
        key = "advice.learning_rate_low"
    else:
        return []
    return [
        Advice(
            key=key,
            params={"learning_rate": rate, "suggested": SUGGESTED_LEARNING_RATE},
            actions=[AdviceAction(kind="set_learning_rate", value=SUGGESTED_LEARNING_RATE)],
        )
    ]


def memory_advice(
    estimate: MemoryEstimate | None,
    plan: TrainingPlan,
    lengths: LengthStats | None = None,
    cuda: bool = True,
) -> list[Advice]:
    """The memory estimate is close to (or over) the GPU's limit: what would lower it.

    Fires when the estimate's verdict is ``tight`` (above 85% of the usable memory) or
    ``too_large``. Offers only changes that apply: QLoRA (on CUDA, if LoRA is chosen),
    gradient checkpointing (if off), half the batch (if above 1), and a max length that
    still keeps 95% of the examples whole (if token counts are known and it is shorter).
    """
    if estimate is None or estimate.available_bytes is None:
        return []
    if estimate.verdict not in ("tight", "too_large"):
        return []
    actions: list[AdviceAction] = []
    if plan.method == "lora" and cuda:
        actions.append(AdviceAction(kind="set_method", value="qlora"))
    if not plan.gradient_checkpointing:
        actions.append(AdviceAction(kind="enable_checkpointing"))
    if plan.batch_size > 1:
        actions.append(AdviceAction(kind="set_batch_size", value=plan.batch_size // 2))
    if lengths is not None and lengths.count:
        needed = math.ceil(lengths.needed_for(0.95) / LENGTH_STEP) * LENGTH_STEP
        if 0 < needed < plan.max_length:
            actions.append(AdviceAction(kind="set_max_length", value=needed))
    percent = round(100 * estimate.total_bytes / estimate.available_bytes)
    key = "advice.memory_too_large" if estimate.verdict == "too_large" else "advice.memory_tight"
    return [Advice(key=key, params={"percent": percent}, actions=actions)]


def overfitting_advice(
    train_loss: Sequence[Point],
    validation_loss: Sequence[Point],
    *,
    total_steps: int | None = None,
    num_epochs: float | None = None,
) -> list[Advice]:
    """Validation loss rising for several passes while training loss keeps falling.

    Fires when the lowest validation loss is at least ``OVERFIT_PATIENCE`` (3) passes
    old, the latest is at least ``OVERFIT_RISE`` (5%) above it, and the training loss
    is lower now than it was at that point: the model is learning the training examples
    rather than the task. Suggests the epoch count where validation loss was lowest
    (rounded up to half an epoch) when the run's length in epochs is known. Runs keep
    no intermediate checkpoints, so fewer epochs (or early stopping) is the remedy.
    """
    if len(validation_loss) <= OVERFIT_PATIENCE:
        return []
    best = min(range(len(validation_loss)), key=lambda i: validation_loss[i][1])
    if len(validation_loss) - 1 - best < OVERFIT_PATIENCE:
        return []
    best_step, best_loss = validation_loss[best]
    latest_loss = validation_loss[-1][1]
    if latest_loss < best_loss * (1 + OVERFIT_RISE):
        return []
    if not _training_loss_fell(train_loss, best_step):
        return []
    params: dict[str, str | int | float] = {
        "rise": round(100 * (latest_loss - best_loss) / max(best_loss, 1e-9)),
        "passes": len(validation_loss) - 1 - best,
    }
    if total_steps and num_epochs:
        suggested = max(0.5, math.ceil(2 * num_epochs * best_step / total_steps) / 2)
        if suggested < num_epochs:
            params["epochs"] = suggested
            return [
                Advice(
                    key="advice.overfitting_epochs",
                    params=params,
                    actions=[AdviceAction(kind="set_epochs", value=suggested)],
                )
            ]
    return [Advice(key="advice.overfitting", params=params)]


def settings_advice(
    plan: TrainingPlan,
    preview: DatasetPreview | None,
    estimate: MemoryEstimate | None = None,
    lengths: LengthStats | None = None,
    cuda: bool = True,
) -> list[Advice]:
    """Everything worth saying about a run's settings before it starts, most serious first."""
    advice = memory_advice(estimate, plan, lengths, cuda) + learning_rate_advice(plan)
    if preview is not None:
        advice += few_examples_advice(preview.train_rows, plan)
        advice += duplicates_advice(preview.num_rows, preview.dropped_duplicates)
        advice += personal_data_advice(preview.personal_data)
    return advice


def run_advice(history: RunHistory) -> list[Advice]:
    """Advice on a run's curves, live or finished (see :func:`overfitting_advice`)."""
    total, epochs = history.total_steps, None
    if history.started is not None:
        values = history.started.hyperparameters
        number = values.get("num_epochs")
        if "max_steps" not in values and isinstance(number, (int, float)):
            epochs = float(number)
    return overfitting_advice(
        history.train_loss, history.validation_loss, total_steps=total, num_epochs=epochs
    )


def _training_loss_fell(train_loss: Sequence[Point], step: int) -> bool:
    if not train_loss:
        return False
    before = [loss for s, loss in train_loss if s <= step]
    return bool(before) and train_loss[-1][1] < before[-1]
