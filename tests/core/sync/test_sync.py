"""The Hub client and the offline queue, against the real Hub app (no network)."""

import os
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.sync.client import HubClient, flush
from tunehive.core.sync.connection import (
    HubConnection,
    forget_connection,
    load_connection,
    save_connection,
)
from tunehive.hub.app import create_app
from tunehive.hub.store import HubStore
from tunehive.protocol.events import AssistantCreated, AssistantCreatedPayload


@pytest.fixture
def store() -> Iterator[HubStore]:
    with HubStore(":memory:") as store:
        yield store


def client_for(store: HubStore, token: str) -> HubClient:
    http = TestClient(create_app(store))
    return HubClient(HubConnection(url="http://testserver", token=token), http=http)


def created(i: int) -> AssistantCreated:
    return AssistantCreated(
        actor="u_local", assistant_id=f"a{i}", payload=AssistantCreatedPayload(name=f"A{i}")
    )


def test_connection_is_validated_and_saved_privately(tmp_path: Path) -> None:
    connection = HubConnection(url=" https://hub.example.test/tunehive/ ", token="thub_secret123")
    assert connection.url == "https://hub.example.test/tunehive"
    assert "thub_secret123" not in repr(connection)
    assert connection.masked_token() == "thub_secr…"
    for bad in ("ftp://hub", "hub.local:8765", "http://user:pw@hub", "http://hub/?token=x"):
        with pytest.raises(ValueError):
            HubConnection(url=bad, token="thub_secret123")

    assert load_connection(tmp_path) is None
    save_connection(connection, tmp_path)
    assert load_connection(tmp_path) == connection
    if sys.platform != "win32":
        mode = stat.S_IMODE(os.stat(tmp_path / "hub.json").st_mode)
        assert mode & 0o077 == 0  # not readable by group or others
    forget_connection(tmp_path)
    assert load_connection(tmp_path) is None


def test_client_talks_to_the_hub(store: HubStore) -> None:
    user = store.create_user("Ayşe")
    client = client_for(store, user.token)
    assert client.health().status == "ok"
    assert client.me().display_name == "Ayşe"
    assert client.set_display_name("Ayşe Y.").display_name == "Ayşe Y."
    team = client.heartbeat()
    assert [(m.display_name, m.online) for m in team.members] == [("Ayşe Y.", True)]
    client.goodbye()
    assert not client.team().members[0].online


def test_client_errors_are_message_keys(store: HubStore) -> None:
    with pytest.raises(TunehiveError) as info:
        client_for(store, "thub_wrong_token").me()
    assert info.value.key == "hub.unauthorized"

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    offline = HubClient(
        HubConnection(url="http://hub.test", token="thub_whatever1"),
        http=httpx2.Client(base_url="http://hub.test", transport=httpx2.MockTransport(refuse)),
    )
    with pytest.raises(TunehiveError) as info:
        offline.heartbeat()
    assert info.value.key == "hub.unreachable"
    assert "thub_whatever1" not in str(info.value)


def test_flush_sends_the_offline_queue_once(store: HubStore, tmp_path: Path) -> None:
    user = store.create_user("Ayşe")
    client = client_for(store, user.token)
    with EventLog(tmp_path / "events.sqlite") as log:
        for i in range(7):
            log.append(created(i))
        assert flush(log, client, batch_size=3) == 7
        assert log.unsynced() == []
        assert flush(log, client) == 0  # nothing left
        log.append(created(7))
        assert flush(log, client) == 1

    stored = store.events_after(0, 100)
    assert [e.event.assistant_id for e in stored] == [f"a{i}" for i in range(8)]
    assert {e.event.actor for e in stored} == {user.user_id}  # the Hub's ID, not the local one


def test_failed_flush_keeps_events_queued(store: HubStore, tmp_path: Path) -> None:
    with EventLog(tmp_path / "events.sqlite") as log:
        log.append(created(0))
        with pytest.raises(TunehiveError):
            flush(log, client_for(store, "thub_wrong_token"))
        assert len(log.unsynced()) == 1
