"""The advice an advisor gives: how serious, what to say, and what could be changed."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.errors import render_message

Severity = Literal["info", "warning"]
"""``warning``: likely to spoil the run or waste it. ``info``: worth knowing."""

ActionKind = Literal[
    "set_method",
    "set_epochs",
    "set_learning_rate",
    "set_lora_rank",
    "set_batch_size",
    "set_max_length",
    "enable_checkpointing",
]
"""A change to the training settings that a UI can apply with one click."""


class AdviceAction(BaseModel):
    """One concrete change to the run's settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ActionKind
    value: str | int | float | bool = True


class Advice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    """Message key in :data:`tunehive.core.errors.MESSAGES`."""
    severity: Severity = "warning"
    params: dict[str, str | int | float] = Field(default_factory=dict)
    actions: list[AdviceAction] = Field(default_factory=list)

    @property
    def message(self) -> str:
        """The English text; UIs translate ``key`` instead."""
        return render_message(self.key, self.params)
