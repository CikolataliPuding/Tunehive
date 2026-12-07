"""Typed events shared by Studio, the training subprocess and the Hub.

Every event is an envelope with common metadata plus a type-specific payload.
Payloads carry metadata only: never dataset rows, prompts, generated text or
file paths. All models reject unknown fields (allow-list validation).
"""

import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

SCHEMA_VERSION: Literal[1] = 1

_LOCAL_PATH = re.compile(r"^(?:[A-Za-z]:|[/~.])|\\")


def _reject_local_path(value: str) -> str:
    """Refuse values that look like local file paths, which may leak user names."""
    if _LOCAL_PATH.search(value):
        raise ValueError("must be a name, not a local file path")
    return value


Id = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_][A-Za-z0-9._:-]*$"),
]
"""Stable identifier: user IDs, assistant/run/version IDs, hashes like 'sha256:...'."""

ModelId = Annotated[
    str,
    Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_][A-Za-z0-9._/-]*$"),
    AfterValidator(_reject_local_path),
]
"""Model identifier such as 'Qwen/Qwen2.5-0.5B-Instruct'. Never a local path."""

Name = Annotated[str, Field(min_length=1, max_length=200), AfterValidator(_reject_local_path)]
"""Human-readable name (dataset name, assistant name). Never a local path."""

DisplayName = Annotated[str, Field(min_length=1, max_length=64)]

MessageKey = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[a-z0-9_]+(?:\.[a-z0-9_]+)*$"),
]
"""Translatable message key, e.g. 'training.out_of_memory'."""

MetricName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:/-]+$")]

HyperparameterValue = bool | int | float | Annotated[str, Field(max_length=200)]

NonNegativeFloat = Annotated[float, Field(ge=0)]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _EventBase(_Model):
    """Envelope fields shared by every event."""

    required_ids: ClassVar[tuple[str, ...]] = ()

    schema_version: Literal[1] = SCHEMA_VERSION
    event_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    actor: Id
    """Stable user ID. The Hub overwrites it from the authenticated token."""
    assistant_id: Id | None = None
    version_id: Id | None = None
    run_id: Id | None = None
    timestamp: AwareDatetime = Field(default_factory=_utcnow)
    """Client clock. Not trusted for ordering; the Hub adds its own receive time."""

    @model_validator(mode="after")
    def _check_required_ids(self) -> Self:
        missing = [name for name in self.required_ids if getattr(self, name) is None]
        if missing:
            raise ValueError(f"{type(self).__name__} requires {', '.join(missing)}")
        return self


# --- user -----------------------------------------------------------------------------


class UserOnlinePayload(_Model):
    display_name: DisplayName


class UserOnline(_EventBase):
    type: Literal["user.online"] = "user.online"
    payload: UserOnlinePayload


class EmptyPayload(_Model):
    pass


class UserOffline(_EventBase):
    type: Literal["user.offline"] = "user.offline"
    payload: EmptyPayload = Field(default_factory=EmptyPayload)


# --- assistant and dataset ------------------------------------------------------------


class AssistantCreatedPayload(_Model):
    name: Name


class AssistantCreated(_EventBase):
    required_ids = ("assistant_id",)
    type: Literal["assistant.created"] = "assistant.created"
    payload: AssistantCreatedPayload


class DatasetLoadedPayload(_Model):
    dataset_version_id: Id
    dataset_name: Name | None = None
    num_rows: int = Field(ge=0)
    format: Literal["instruction", "chat"]


class DatasetLoaded(_EventBase):
    required_ids = ("assistant_id",)
    type: Literal["dataset.loaded"] = "dataset.loaded"
    payload: DatasetLoadedPayload


MaskedKind = Literal["email", "url", "iban", "card", "id_number", "ip", "phone", "custom"]


class DatasetMaskedPayload(_Model):
    masking_id: Id
    profile_sha256: Id
    rows_in: int = Field(ge=0)
    rows_out: int = Field(ge=0)
    masked: dict[MaskedKind, int] = Field(default_factory=dict)
    """Values masked per kind; a profile's own detectors are added up as ``custom``."""
    removed_rows: dict[MaskedKind, int] = Field(default_factory=dict)


class DatasetMasked(_EventBase):
    """A masked copy of a dataset was written. Counts only: never the values, the file
    names or the profile's own patterns and word lists."""

    required_ids = ("assistant_id",)
    type: Literal["dataset.masked"] = "dataset.masked"
    payload: DatasetMaskedPayload


# --- training -------------------------------------------------------------------------


class TrainingStartedPayload(_Model):
    base_model_id: ModelId
    base_model_revision: Id | None = None
    base_model_license: Id | None = None
    method: Literal["lora", "qlora"]
    dataset_version_id: Id
    dataset_name: Name | None = None
    total_steps: int = Field(ge=1)
    hyperparameters: dict[MetricName, HyperparameterValue] = Field(default_factory=dict)


class TrainingStarted(_EventBase):
    required_ids = ("assistant_id", "run_id")
    type: Literal["training.started"] = "training.started"
    payload: TrainingStartedPayload


class TrainingProgressPayload(_Model):
    step: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    loss: float | None = None
    """None when the loss is not available or not finite (NaN/inf)."""
    learning_rate: NonNegativeFloat | None = None
    epoch: NonNegativeFloat | None = None
    eta_seconds: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _step_within_total(self) -> Self:
        if self.step > self.total_steps:
            raise ValueError("step cannot exceed total_steps")
        return self


class TrainingProgress(_EventBase):
    required_ids = ("assistant_id", "run_id")
    type: Literal["training.progress"] = "training.progress"
    payload: TrainingProgressPayload


class TrainingFinishedPayload(_Model):
    total_steps: int = Field(ge=1)
    final_loss: float | None = None
    duration_seconds: NonNegativeFloat


class TrainingFinished(_EventBase):
    required_ids = ("assistant_id", "run_id")
    type: Literal["training.finished"] = "training.finished"
    payload: TrainingFinishedPayload


class TrainingFailedPayload(_Model):
    error_code: MessageKey
    """Translatable key only. Free-form error text may contain paths or data."""
    step: int | None = Field(default=None, ge=0)


class TrainingFailed(_EventBase):
    required_ids = ("assistant_id", "run_id")
    type: Literal["training.failed"] = "training.failed"
    payload: TrainingFailedPayload


class TrainingCancelledPayload(_Model):
    step: int = Field(ge=0)


class TrainingCancelled(_EventBase):
    required_ids = ("assistant_id", "run_id")
    type: Literal["training.cancelled"] = "training.cancelled"
    payload: TrainingCancelledPayload


# --- evaluation and versions ----------------------------------------------------------


class EvaluationDonePayload(_Model):
    eval_set_hash: Id | None = None
    metrics: dict[MetricName, float]


class EvaluationDone(_EventBase):
    required_ids = ("assistant_id",)
    type: Literal["evaluation.done"] = "evaluation.done"
    payload: EvaluationDonePayload


VersionKind = Literal["trained", "documents"]
"""``trained``: a run's adapter on its base model. ``documents``: a base model without
training that answers only from the assistant's documents (RAG)."""


class VersionCreatedPayload(_Model):
    kind: VersionKind = "trained"
    dataset_version_id: Id | None = None
    """The training data; None for a documents-only version."""
    knowledge_version_id: Id | None = None
    eval_set_hash: Id | None = None

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        if self.kind == "trained" and self.dataset_version_id is None:
            raise ValueError("a trained version needs dataset_version_id")
        if self.kind == "documents" and (
            self.knowledge_version_id is None or self.dataset_version_id is not None
        ):
            raise ValueError("a documents-only version has documents and no dataset")
        return self


class VersionCreated(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.created"] = "version.created"
    payload: VersionCreatedPayload

    @model_validator(mode="after")
    def _check_run(self) -> Self:
        if (self.run_id is None) != (self.payload.kind == "documents"):
            raise ValueError("a trained version has a run; a documents-only version has none")
        return self


# --- the registry (Phase 2): a version's way to publication -------------------------
# These are written by the Hub when a team member acts on a version; the actor is that
# member. Review notes stay in the registry, never in events.


class VersionSubmittedPayload(_Model):
    number: int = Field(ge=1)
    kind: VersionKind = "trained"
    dataset_version_id: Id | None = None
    """None for a documents-only version."""
    knowledge_version_id: Id | None = None
    eval_set_hash: Id | None = None
    improved: int = Field(ge=0)
    regressed: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        if (self.dataset_version_id is None) != (self.kind == "documents"):
            raise ValueError("a trained version has a dataset; a documents-only one has none")
        return self


class VersionSubmitted(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.submitted"] = "version.submitted"
    payload: VersionSubmittedPayload


class VersionApprovedPayload(_Model):
    self_approved: bool = False
    """An admin approved their own submission (no second person looked at it)."""


class VersionApproved(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.approved"] = "version.approved"
    payload: VersionApprovedPayload


class VersionRejected(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.rejected"] = "version.rejected"
    payload: EmptyPayload = Field(default_factory=EmptyPayload)


class VersionPublishedPayload(_Model):
    previous_version_id: Id | None = None
    """The version that was published before, now retired."""


class VersionPublished(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.published"] = "version.published"
    payload: VersionPublishedPayload


class VersionRolledBackPayload(_Model):
    from_version_id: Id
    """The version taken out of service; ``version_id`` is the one published again."""


class VersionRolledBack(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["version.rolled_back"] = "version.rolled_back"
    payload: VersionRolledBackPayload


# --- knowledge (Phase 3) -----------------------------------------------------------------


class KnowledgeIndexedPayload(_Model):
    knowledge_version_id: Id
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)


class KnowledgeIndexed(_EventBase):
    """An assistant's documents were indexed for search. Counts only: never names or text."""

    required_ids = ("assistant_id",)
    type: Literal["knowledge.indexed"] = "knowledge.indexed"
    payload: KnowledgeIndexedPayload


class QuestionsGeneratedPayload(_Model):
    generation_id: Id
    model_id: ModelId
    passages: int = Field(ge=0)
    """Passages the model was asked about."""
    generated: int = Field(ge=0)
    kept_train: int = Field(ge=0)
    kept_eval: int = Field(ge=0)
    """Pairs that passed the checks; a person still reviews them before use."""


class QuestionsGenerated(_EventBase):
    """A local model wrote question and answer pairs from the documents. Counts only:
    never the questions, answers or document names."""

    required_ids = ("assistant_id",)
    type: Literal["questions.generated"] = "questions.generated"
    payload: QuestionsGeneratedPayload


# --- feedback from chat users (Phase 2) -------------------------------------------------


class FeedbackReceivedPayload(_Model):
    rating: Literal["up", "down"]
    has_comment: bool = False
    """Whether the user wrote a comment; the comment itself stays on the Hub."""


class FeedbackReceived(_EventBase):
    required_ids = ("assistant_id", "version_id")
    type: Literal["feedback.received"] = "feedback.received"
    payload: FeedbackReceivedPayload


# --- union, parsing and Hub-side records ----------------------------------------------

Event = Annotated[
    UserOnline
    | UserOffline
    | AssistantCreated
    | DatasetLoaded
    | DatasetMasked
    | TrainingStarted
    | TrainingProgress
    | TrainingFinished
    | TrainingFailed
    | TrainingCancelled
    | EvaluationDone
    | VersionCreated
    | VersionSubmitted
    | VersionApproved
    | VersionRejected
    | VersionPublished
    | VersionRolledBack
    | FeedbackReceived
    | KnowledgeIndexed
    | QuestionsGenerated,
    Field(discriminator="type"),
]

_EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)


def parse_event(data: str | bytes) -> Event:
    """Parse one JSON-encoded event. Raises ``pydantic.ValidationError`` if invalid."""
    return _EVENT_ADAPTER.validate_json(data)


def event_from_dict(data: Mapping[str, object]) -> Event:
    """Validate an already-decoded event. Raises ``pydantic.ValidationError`` if invalid."""
    return _EVENT_ADAPTER.validate_python(data)


def dump_event(event: Event) -> str:
    """Serialize an event to a single line of JSON."""
    return event.model_dump_json()


class ReceivedEvent(_Model):
    """An event as stored by the Hub: the Hub's receive time and order, not the client's."""

    event: Event
    received_at: AwareDatetime
    seq: int = Field(ge=1)
