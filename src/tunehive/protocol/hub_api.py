"""Request and response schemas of the Hub's HTTP API (``/api/v1``).

Shared by the Hub and its clients (Studio, the CLI). Like events, every model rejects
unknown fields. Responses never contain tokens, except the one-time token returned
when an admin creates a user.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.protocol.events import DisplayName, Event, Id, ReceivedEvent
from tunehive.protocol.registry import Role

API_PREFIX = "/api/v1"
MAX_EVENTS_PER_BATCH = 500
MAX_REQUEST_BYTES = 2 * 1024 * 1024


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Health(_Model):
    status: Literal["ok"] = "ok"
    api_version: Literal[1] = 1
    event_schema_versions: list[int]


class Me(_Model):
    user_id: Id
    display_name: DisplayName
    is_admin: bool
    role: Role = "builder"


class UpdateMe(_Model):
    display_name: DisplayName


class EventBatch(_Model):
    events: Annotated[list[Event], Field(max_length=MAX_EVENTS_PER_BATCH)]


class BatchResult(_Model):
    accepted: int
    """Events stored by this request."""
    duplicates: int
    """Events the Hub already had (same event ID): sending twice is harmless."""
    last_seq: int | None


class EventPage(_Model):
    events: list[ReceivedEvent]
    next_after: int | None
    """Pass as ``after`` to get the next page; None when there are no more events."""


class Heartbeat(_Model):
    client: Literal["studio", "cli"] = "studio"


TrainingState = Literal["preparing", "running"]


class CurrentRun(_Model):
    """What a team member is training right now, from their latest training events."""

    assistant_id: Id
    assistant_name: str | None = None
    """From the assistant's ``assistant.created`` event, if the Hub has it."""
    run_id: Id
    state: TrainingState
    base_model_id: str | None
    step: int | None
    total_steps: int | None
    loss: float | None
    eta_seconds: float | None
    updated_at: AwareDatetime
    worker_name: DisplayName | None = None
    """The training server of a remote job; None when it runs on the member's own computer."""


class TeamMember(_Model):
    user_id: Id
    display_name: DisplayName
    online: bool
    last_seen: AwareDatetime | None
    current_run: CurrentRun | None


class Team(_Model):
    members: list[TeamMember]
    server_time: datetime


class NewUser(_Model):
    display_name: DisplayName
    is_admin: bool = False
    role: Role | None = None


class CreatedUser(_Model):
    user_id: Id
    display_name: DisplayName
    is_admin: bool
    role: Role = "builder"
    token: str
    """Shown once. The Hub stores only its hash."""


class ErrorBody(_Model):
    """Every error response: a message key (translatable) and English default text."""

    key: str
    message: str
