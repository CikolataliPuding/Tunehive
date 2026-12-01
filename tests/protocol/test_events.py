import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from tunehive.protocol import (
    AssistantCreated,
    AssistantCreatedPayload,
    DatasetLoaded,
    DatasetLoadedPayload,
    EvaluationDone,
    EvaluationDonePayload,
    Event,
    ReceivedEvent,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingFinished,
    TrainingFinishedPayload,
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
    UserOffline,
    UserOnline,
    UserOnlinePayload,
    VersionCreated,
    VersionCreatedPayload,
    dump_event,
    event_from_dict,
    parse_event,
)

IDS: dict[str, Any] = {"actor": "u_7f3a2c", "assistant_id": "maint-assistant", "run_id": "a1b2c3"}


def progress_dict(**payload_overrides: Any) -> dict[str, Any]:
    payload = {"step": 120, "total_steps": 900, "loss": 1.42}
    payload.update(payload_overrides)
    return {
        "schema_version": 1,
        "type": "training.progress",
        "event_id": "6f1c2a52-8d4e-4b8e-9a51-0c1f3e0b7d21",
        "timestamp": "2026-12-01T10:55:00Z",
        "payload": payload,
        **IDS,
    }


ALL_EVENTS: list[Event] = [
    UserOnline(actor="u_7f3a2c", payload=UserOnlinePayload(display_name="Ayşe")),
    UserOffline(actor="u_7f3a2c"),
    AssistantCreated(
        actor="u_7f3a2c",
        assistant_id="maint-assistant",
        payload=AssistantCreatedPayload(name="Bakım el kitabı asistanı"),
    ),
    DatasetLoaded(
        actor="u_7f3a2c",
        assistant_id="maint-assistant",
        payload=DatasetLoadedPayload(
            dataset_version_id="sha256:ab12",
            dataset_name="tatsu-lab/alpaca",
            num_rows=52002,
            format="instruction",
        ),
    ),
    TrainingStarted(
        **IDS,
        payload=TrainingStartedPayload(
            base_model_id="Qwen/Qwen2.5-0.5B-Instruct",
            base_model_revision="7ae557604adf67be50417f59c2c2f167def9a775",
            base_model_license="apache-2.0",
            method="qlora",
            dataset_version_id="sha256:ab12",
            total_steps=900,
            hyperparameters={"lora_r": 16, "learning_rate": 2e-4, "packing": False, "seed": 42},
        ),
    ),
    TrainingProgress(**IDS, payload=TrainingProgressPayload(step=120, total_steps=900, loss=1.42)),
    TrainingFinished(
        **IDS,
        payload=TrainingFinishedPayload(total_steps=900, final_loss=0.9, duration_seconds=3600),
    ),
    TrainingFailed(
        **IDS, payload=TrainingFailedPayload(error_code="training.out_of_memory", step=10)
    ),
    TrainingCancelled(**IDS, payload=TrainingCancelledPayload(step=300)),
    EvaluationDone(
        actor="u_7f3a2c",
        assistant_id="maint-assistant",
        payload=EvaluationDonePayload(metrics={"val_loss": 0.95, "perplexity": 2.58}),
    ),
    VersionCreated(
        **IDS, version_id="v1", payload=VersionCreatedPayload(dataset_version_id="sha256:ab12")
    ),
]


@pytest.mark.parametrize("event", ALL_EVENTS, ids=lambda e: e.type)
def test_every_event_type_round_trips_through_json(event: Event) -> None:
    line = dump_event(event)
    assert "\n" not in line
    assert parse_event(line) == event


def test_parses_the_documented_envelope() -> None:
    event = event_from_dict(progress_dict())
    assert isinstance(event, TrainingProgress)
    assert event.payload.step == 120
    assert event.timestamp == datetime(2026, 12, 1, 10, 55, tzinfo=UTC)


def test_defaults_fill_event_id_and_aware_timestamp() -> None:
    a = TrainingCancelled(**IDS, payload=TrainingCancelledPayload(step=1))
    b = TrainingCancelled(**IDS, payload=TrainingCancelledPayload(step=1))
    assert a.event_id != b.event_id
    assert a.timestamp.tzinfo is not None


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.update(type="training.exploded"), id="unknown-type"),
        pytest.param(lambda d: d.update(schema_version=2), id="unknown-schema-version"),
        pytest.param(lambda d: d.update(extra_field="x"), id="extra-envelope-field"),
        pytest.param(lambda d: d["payload"].update(prompt="secret"), id="extra-payload-field"),
        pytest.param(lambda d: d.update(timestamp="2026-12-01T10:55:00"), id="naive-timestamp"),
        pytest.param(lambda d: d.pop("run_id"), id="missing-run-id"),
        pytest.param(lambda d: d.update(actor="ayse yilmaz"), id="actor-not-an-id"),
        pytest.param(lambda d: d["payload"].update(step=901), id="step-beyond-total"),
    ],
)
def test_rejects_invalid_events(mutate: Any) -> None:
    data = progress_dict()
    mutate(data)
    with pytest.raises(ValidationError):
        event_from_dict(data)


def test_rejects_non_finite_loss() -> None:
    line = json.dumps(progress_dict()).replace("1.42", "NaN")
    with pytest.raises(ValidationError):
        parse_event(line)


@pytest.mark.parametrize(
    "name", ["C:\\Users\\someone\\data.jsonl", "/home/someone/data.jsonl", "~/data", "./data"]
)
def test_dataset_name_must_not_be_a_local_path(name: str) -> None:
    with pytest.raises(ValidationError):
        DatasetLoadedPayload(
            dataset_version_id="sha256:ab12", dataset_name=name, num_rows=1, format="chat"
        )


def test_dataset_name_is_optional() -> None:
    payload = DatasetLoadedPayload(dataset_version_id="sha256:ab12", num_rows=1, format="chat")
    assert payload.dataset_name is None


def test_base_model_id_must_not_be_a_local_path() -> None:
    with pytest.raises(ValidationError):
        TrainingStartedPayload(
            base_model_id="C:\\models\\llama",
            method="lora",
            dataset_version_id="sha256:ab12",
            total_steps=10,
        )


def test_failed_event_carries_message_key_not_free_text() -> None:
    with pytest.raises(ValidationError):
        TrainingFailedPayload(error_code="CUDA out of memory at C:\\Users\\someone")


def test_version_created_requires_version_id() -> None:
    with pytest.raises(ValidationError):
        VersionCreated(**IDS, payload=VersionCreatedPayload(dataset_version_id="sha256:ab12"))


def test_events_are_immutable() -> None:
    event = ALL_EVENTS[0]
    with pytest.raises(ValidationError):
        event.actor = "someone_else"  # type: ignore[misc]


def test_received_event_wraps_any_event_type() -> None:
    stored = ReceivedEvent(event=ALL_EVENTS[5], received_at=datetime.now(UTC), seq=1)
    restored = ReceivedEvent.model_validate_json(stored.model_dump_json())
    assert restored == stored
