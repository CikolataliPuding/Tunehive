"""The Hub API with FastAPI's test client and an in-memory database."""

import importlib.util
import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tunehive.hub.app import create_app
from tunehive.hub.cli import main as hub_main
from tunehive.hub.store import HubStore
from tunehive.protocol.events import (
    AssistantCreated,
    AssistantCreatedPayload,
    Event,
    TrainingFinished,
    TrainingFinishedPayload,
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
    dump_event,
)

API = "/api/v1"
T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store() -> Iterator[HubStore]:
    with HubStore(":memory:") as store:
        yield store


@pytest.fixture
def client(store: HubStore, clock: Clock) -> TestClient:
    return TestClient(create_app(store, clock))


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def body(*events: Event) -> dict[str, Any]:
    return {"events": [json.loads(dump_event(e)) for e in events]}


def started(run_id: str = "r1", actor: str = "u_whoever") -> TrainingStarted:
    return TrainingStarted(
        actor=actor,
        assistant_id="support",
        run_id=run_id,
        payload=TrainingStartedPayload(
            base_model_id="Qwen/Qwen2.5-0.5B-Instruct",
            method="qlora",
            dataset_version_id="sha256:abc",
            total_steps=100,
        ),
    )


def progress(step: int, run_id: str = "r1") -> TrainingProgress:
    return TrainingProgress(
        actor="u_whoever",
        assistant_id="support",
        run_id=run_id,
        payload=TrainingProgressPayload(step=step, total_steps=100, loss=1.25, eta_seconds=90),
    )


def test_health_needs_no_token(client: TestClient) -> None:
    response = client.get(f"{API}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "api_version": 1, "event_schema_versions": [1]}
    assert client.get("/docs").status_code == 404  # no interactive docs
    assert client.get("/openapi.json").status_code == 404


def test_requests_without_a_valid_token_are_refused(client: TestClient, store: HubStore) -> None:
    for headers in ({}, auth("thub_wrong"), auth("not-even-a-hub-token"), {"Authorization": "x"}):
        response = client.get(f"{API}/me", headers=headers)
        assert response.status_code == 401
        assert response.json()["key"] == "hub.unauthorized"

    user = store.create_user("Ayşe")
    assert client.get(f"{API}/me", headers=auth(user.token)).json() == {
        "user_id": user.user_id,
        "display_name": "Ayşe",
        "is_admin": False,
        "role": "builder",
    }
    store.set_disabled(user.user_id, True)
    assert client.get(f"{API}/me", headers=auth(user.token)).status_code == 401


def test_tokens_are_stored_only_as_hashes(tmp_path: Path) -> None:
    db = tmp_path / "hub.sqlite"
    with HubStore(db) as store:
        user = store.create_user("Ayşe")
        new = store.reset_token(user.user_id)
        assert new is not None and store.user_for_token(user.token) is None  # old one revoked
        assert store.user_for_token(new) is not None
    raw = db.read_bytes() + b"".join(p.read_bytes() for p in tmp_path.glob("hub.sqlite-*"))
    assert user.token.encode() not in raw and new.encode() not in raw


def test_events_get_the_actor_from_the_token(client: TestClient, store: HubStore) -> None:
    user = store.create_user("Ayşe")
    event = started(actor="u_someone_else")
    response = client.post(f"{API}/events", json=body(event), headers=auth(user.token))
    assert response.status_code == 200
    assert response.json() == {"accepted": 1, "duplicates": 0, "last_seq": 1}

    # Sending the same batch again (after a lost response) is harmless.
    again = client.post(f"{API}/events", json=body(event), headers=auth(user.token))
    assert again.json() == {"accepted": 0, "duplicates": 1, "last_seq": None}

    page = client.get(f"{API}/events", headers=auth(user.token)).json()
    assert page["next_after"] is None
    [stored] = page["events"]
    assert stored["seq"] == 1 and stored["received_at"] == T0.isoformat().replace("+00:00", "Z")
    assert stored["event"]["actor"] == user.user_id
    assert stored["event"]["event_id"] == str(event.event_id)


def test_activity_log_pages(client: TestClient, store: HubStore) -> None:
    token = store.create_user("Ayşe").token
    events = [
        AssistantCreated(
            actor="x", assistant_id=f"a{i}", payload=AssistantCreatedPayload(name=f"A {i}")
        )
        for i in range(5)
    ]
    client.post(f"{API}/events", json=body(*events), headers=auth(token))
    first = client.get(f"{API}/events?limit=3", headers=auth(token)).json()
    assert [e["seq"] for e in first["events"]] == [1, 2, 3] and first["next_after"] == 3
    rest = client.get(f"{API}/events?after=3&limit=3", headers=auth(token)).json()
    assert [e["seq"] for e in rest["events"]] == [4, 5] and rest["next_after"] is None


def test_activity_log_is_append_only(store: HubStore) -> None:
    store.append([started()], "u_1")
    conn = store._conn
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE events SET actor = 'u_2'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("DELETE FROM events")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e["payload"].update(dataset_name="C:\\Users\\ayse\\data.jsonl"),  # a path
        lambda e: e.update(type="training.exploded"),  # not an event type
        lambda e: e.update(extra_field=1),  # unknown fields are refused
        lambda e: e.update(schema_version=99),
        lambda e: e["payload"].update(total_steps=-1),
    ],
)
def test_invalid_events_are_refused_without_echo(
    client: TestClient, store: HubStore, mutate: Any
) -> None:
    token = store.create_user("Ayşe").token
    data = body(started())
    mutate(data["events"][0])
    response = client.post(f"{API}/events", json=data, headers=auth(token))
    assert response.status_code == 422
    assert response.json() == {
        "key": "hub.invalid_request",
        "message": "The team server could not read the request.",
    }
    assert client.get(f"{API}/events", headers=auth(token)).json()["events"] == []


def test_batch_and_body_limits(client: TestClient, store: HubStore) -> None:
    token = store.create_user("Ayşe").token
    too_many = body(*[progress(i % 100) for i in range(501)])
    assert client.post(f"{API}/events", json=too_many, headers=auth(token)).status_code == 422

    huge = b'{"events": [' + b" " * (3 * 1024 * 1024) + b"]}"
    response = client.post(
        f"{API}/events",
        content=huge,
        headers={**auth(token), "Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["key"] == "hub.request_too_large"


def test_presence_and_the_team_panel(client: TestClient, store: HubStore, clock: Clock) -> None:
    ayse = store.create_user("Ayşe")
    mehmet = store.create_user("Mehmet")

    team = client.post(f"{API}/presence", json={}, headers=auth(ayse.token)).json()
    assert [(m["display_name"], m["online"]) for m in team["members"]] == [
        ("Ayşe", True),
        ("Mehmet", False),
    ]

    named = AssistantCreated(
        actor="x", assistant_id="support", payload=AssistantCreatedPayload(name="Destek")
    )
    client.post(
        f"{API}/events", json=body(named, started(), progress(40)), headers=auth(ayse.token)
    )
    clock.now += timedelta(seconds=10)
    client.post(f"{API}/presence", json={}, headers=auth(ayse.token))  # still online: no event
    run = client.get(f"{API}/team", headers=auth(mehmet.token)).json()["members"][0]["current_run"]
    assert run["run_id"] == "r1" and run["state"] == "running"
    assert run["assistant_name"] == "Destek"
    assert (run["step"], run["total_steps"], run["loss"]) == (40, 100, 1.25)
    assert run["base_model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert run["worker_name"] is None  # on the member's own computer

    finished = TrainingFinished(
        actor="x",
        assistant_id="support",
        run_id="r1",
        payload=TrainingFinishedPayload(final_loss=1.0, duration_seconds=60, total_steps=100),
    )
    client.post(f"{API}/events", json=body(finished), headers=auth(ayse.token))
    team = client.get(f"{API}/team", headers=auth(mehmet.token)).json()
    assert team["members"][0]["current_run"] is None

    # Missing heartbeats make a member offline; saying goodbye does it at once.
    clock.now += timedelta(minutes=2)
    assert not client.get(f"{API}/team", headers=auth(mehmet.token)).json()["members"][1]["online"]
    client.post(f"{API}/presence", json={}, headers=auth(mehmet.token))
    assert client.delete(f"{API}/presence", headers=auth(mehmet.token)).status_code == 204
    types = [
        e["event"]["type"]
        for e in client.get(f"{API}/events", headers=auth(ayse.token)).json()["events"]
    ]
    assert types.count("user.online") == 2 and types[-1] == "user.offline"


def test_a_crashed_run_of_an_offline_member_goes_stale(
    client: TestClient, store: HubStore, clock: Clock
) -> None:
    ayse = store.create_user("Ayşe")
    client.post(f"{API}/events", json=body(started()), headers=auth(ayse.token))
    member = client.get(f"{API}/team", headers=auth(ayse.token)).json()["members"][0]
    assert member["current_run"]["state"] == "preparing"
    clock.now += timedelta(minutes=11)
    member = client.get(f"{API}/team", headers=auth(ayse.token)).json()["members"][0]
    assert member["current_run"] is None


def test_display_names_and_admin_endpoints(client: TestClient, store: HubStore) -> None:
    admin = store.create_user("Admin", is_admin=True)
    user = store.create_user("Ayşe")
    response = client.patch(f"{API}/me", json={"display_name": "Ayşe Y."}, headers=auth(user.token))
    assert response.json()["display_name"] == "Ayşe Y."
    too_long = client.patch(f"{API}/me", json={"display_name": "x" * 65}, headers=auth(user.token))
    assert too_long.status_code == 422

    assert client.get(f"{API}/users", headers=auth(user.token)).status_code == 403
    created = client.post(
        f"{API}/users", json={"display_name": "Mehmet"}, headers=auth(admin.token)
    ).json()
    assert created["token"].startswith("thub_")
    assert client.get(f"{API}/me", headers=auth(created["token"])).status_code == 200
    names = [
        u["display_name"] for u in client.get(f"{API}/users", headers=auth(admin.token)).json()
    ]
    assert names == ["Admin", "Ayşe Y.", "Mehmet"]


def test_hub_cli_manages_users(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "hub.sqlite"
    assert hub_main(["--db", str(db), "user", "add", "Ayşe Yılmaz", "--admin"]) == 0
    out = capsys.readouterr().out
    token = out.strip().splitlines()[-1]
    assert token.startswith("thub_")
    with HubStore(db) as store:
        user = store.user_for_token(token)
        assert user is not None and user.is_admin and user.display_name == "Ayşe Yılmaz"
    assert hub_main(["--db", str(db), "user", "list"]) == 0
    listed = capsys.readouterr().out
    assert "Ayşe Yılmaz [admin]" in listed and token not in listed
    assert hub_main(["--db", str(db), "user", "disable", user.user_id]) == 0
    assert hub_main(["--db", str(db), "user", "disable", "u_nobody"]) == 1


def test_no_telemetry_exporter_is_installed() -> None:
    """FastAPI pulls in the OpenTelemetry *API*, which does nothing on its own. Without
    the SDK and an exporter nothing can be sent; keep it that way (no telemetry)."""
    for module in ("opentelemetry.sdk", "opentelemetry.exporter"):
        assert importlib.util.find_spec(module) is None
