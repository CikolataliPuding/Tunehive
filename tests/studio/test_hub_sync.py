"""Studio and the Hub: syncing, the team panel and the connection dialog."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.identity import LocalIdentity, tunehive_home
from tunehive.core.sync import client as client_module
from tunehive.core.sync.connection import (
    CA_FILE,
    HubConnection,
    load_connection,
    save_connection,
)
from tunehive.hub.app import create_app
from tunehive.hub.limits import HubLimits, Rate
from tunehive.hub.store import HubStore
from tunehive.protocol.hub_api import CurrentRun, TeamMember
from tunehive.studio.chrome import TeamPanel
from tunehive.studio.hub_dialog import HubDialog
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.sync import SyncClient

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
URL = "http://hub.test:8765"


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[HubStore]:
    """An in-memory Hub that every HubClient talks to (no network)."""
    with HubStore(":memory:") as store:
        app = create_app(store)
        monkeypatch.setattr(
            client_module, "open_http", lambda url, timeout: TestClient(app, base_url=url)
        )
        yield store


def test_sync_client_flushes_and_reports_the_team(
    qtbot: QtBot, store: HubStore, tmp_path: Path
) -> None:
    user = store.create_user("Ayşe")
    project = Project.init(tmp_path / "proj", name="p", actor="u_local")
    with project.event_log() as log:
        project.create_assistant("Bakım", actor="u_local", sink=log.record)

    sync = SyncClient(None)
    assert sync.state == "off"
    sync.set_event_log(project.event_log_path)
    with qtbot.waitSignal(sync.team_changed, timeout=10_000) as changed:
        sync.set_connection(HubConnection(url=URL, token=user.token))
    team = changed.args[0]
    assert team is not None and team.members[0].online
    assert (sync.state, sync.user_id) == ("connected", user.user_id)
    assert [e.event.type for e in store.events_after(0, 10)] == [
        "user.online",
        "assistant.created",
    ]
    with project.event_log() as log:
        assert log.unsynced() == []

    sync.stop()  # says goodbye
    assert not store.team().members[0].online
    sync.set_connection(None)
    assert sync.state == "off"


def test_sync_client_reports_errors(qtbot: QtBot, store: HubStore) -> None:
    sync = SyncClient(None)
    with qtbot.waitSignal(sync.status_changed, timeout=10_000) as changed:
        sync.set_connection(HubConnection(url=URL, token="thub_not_a_user"))
    assert changed.args == ["error", "hub.unauthorized"]


def test_team_panel_shows_members_and_runs(qtbot: QtBot) -> None:
    panel = TeamPanel()
    qtbot.addWidget(panel)
    assert panel.status.text() == "Offline" and not panel.members_title.isVisibleTo(panel)

    now = datetime.now(UTC)
    members = [
        TeamMember(
            user_id="u_1",
            display_name="Ayşe",
            online=True,
            last_seen=now,
            current_run=CurrentRun(
                assistant_id="support",
                run_id="a1b2c3d4e5f6",
                state="running",
                base_model_id="Qwen/Qwen2.5-0.5B-Instruct",
                step=40,
                total_steps=100,
                loss=1.25,
                eta_seconds=120,
                updated_at=now,
            ),
        ),
        TeamMember(
            user_id="u_2", display_name="Mehmet", online=False, last_seen=None, current_run=None
        ),
    ]
    panel.me = "u_1"
    panel.set_team(members, "connected")
    assert panel.status.text() == "Online" and panel.members_title.isVisibleTo(panel)
    texts = [
        w.text()
        for i in range(panel._members.count())
        if (item := panel._members.itemAt(i)) is not None and (row := item.widget()) is not None
        for w in row.findChildren(type(panel.status))
    ]
    assert texts[0].endswith("Ayşe (you)")
    assert texts[1] == "Training support #a1b2c3 · 40% · loss 1.25 · 2 min left"
    assert texts[2].endswith("Mehmet") and texts[3] == "Not seen yet"

    panel.set_team(None, "error", "hub.unreachable")
    assert panel.description.text().startswith("The team server can't be reached.")
    assert not panel.members_title.isVisibleTo(panel)


def test_hub_dialog_checks_before_saving(qtbot: QtBot, store: HubStore) -> None:
    user = store.create_user("Ayşe")
    dialog = HubDialog(None)
    qtbot.addWidget(dialog)
    dialog.url.setText("hub.test")  # no scheme
    dialog.token.setText(user.token)
    dialog.try_connect()
    assert "http://" in dialog.status.text()

    dialog.url.setText(URL)
    dialog.token.setText("thub_wrong_token")
    dialog.try_connect()
    qtbot.waitUntil(lambda: dialog.connect_button.isEnabled(), timeout=10_000)
    assert "did not accept the token" in dialog.status.text()
    assert load_connection() is None

    dialog.token.setText(user.token)
    with qtbot.waitSignal(dialog.accepted, timeout=10_000):
        dialog.try_connect()
    assert dialog.changed and dialog.me is not None and dialog.me.user_id == user.user_id
    assert load_connection() == HubConnection(url=URL, token=user.token)

    # Reopened: the token stays hidden; leaving it empty keeps the saved one.
    again = HubDialog(load_connection())
    qtbot.addWidget(again)
    assert again.token.text() == "" and user.token not in again.token.placeholderText()
    with qtbot.waitSignal(again.accepted, timeout=10_000):
        again.try_connect()
    again2 = HubDialog(load_connection())
    qtbot.addWidget(again2)
    again2.disconnect_button.click()
    assert again2.connection is None and load_connection() is None


def test_studio_shares_activity_with_the_team(
    qtbot: QtBot, store: HubStore, tmp_path: Path
) -> None:
    user = store.create_user("Ayşe")
    save_connection(HubConnection(url=URL, token=user.token))
    project = Project.init(tmp_path / "proj", name="p", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Bakım", actor=IDENTITY.user_id, sink=log.record)

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.sync.state == "connected", timeout=10_000)
    assert window.top_bar.hub.text() == "● Connected to team server"
    assert window.team.status.text() == "Online"

    window.open_project(project.root)
    window.sync.tick()
    qtbot.waitUntil(
        lambda: any(e.event.type == "assistant.created" for e in store.events_after(0, 10)),
        timeout=10_000,
    )
    created = next(e for e in store.events_after(0, 10) if e.event.type == "assistant.created")
    assert created.event.actor == user.user_id  # the Hub's ID, not "u_local"

    window.close()
    assert not store.team().members[0].online


def test_unreachable_hub_keeps_events_local(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    monkeypatch.setattr(
        client_module,
        "open_http",
        lambda url, timeout: httpx2.Client(base_url=url, transport=httpx2.MockTransport(refuse)),
    )
    save_connection(HubConnection(url=URL, token="thub_whatever1"))
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.sync.state == "error", timeout=10_000)
    assert window.top_bar.hub.text() == "● Team server unreachable"
    assert "sent when the connection is back" in window.team.description.text()


def test_a_rate_limited_hub_postpones_events_without_an_error(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with HubStore(":memory:") as store:
        app = create_app(store, limits=HubLimits(events=Rate(per_minute=1, burst=1)))
        monkeypatch.setattr(
            client_module, "open_http", lambda url, timeout: TestClient(app, base_url=url)
        )
        user = store.create_user("Ayşe")
        http = TestClient(app)
        auth = {"Authorization": f"Bearer {user.token}"}
        assert http.post("/api/v1/events", json={"events": []}, headers=auth).status_code == 200
        project = Project.init(tmp_path / "proj", name="p", actor="u_local")
        with project.event_log() as log:
            project.create_assistant("Bakım", actor="u_local", sink=log.record)

        sync = SyncClient(None)
        errors: list[tuple[str, str]] = []
        sync.status_changed.connect(lambda state, key: errors.append((state, key)))
        sync.set_event_log(project.event_log_path)
        with qtbot.waitSignal(sync.team_changed, timeout=10_000):
            sync.set_connection(HubConnection(url=URL, token=user.token))
        assert sync.state == "connected"
        assert ("error", "hub.rate_limited") not in errors
        with project.event_log() as log:
            assert len(log.unsynced()) == 1  # still queued
        assert sync._flush_after > 0  # waits for the Hub's Retry-After
        sync.set_connection(None)


def test_the_hub_dialog_keeps_a_ca_next_to_the_token(
    qtbot: QtBot, store: HubStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca = Path(__file__).parents[1] / "fixtures" / "tls" / "test-ca.pem"
    user = store.create_user("Ayşe")
    trusted: list[object] = []

    def trusting(url: str, timeout: float, context: object) -> TestClient:
        trusted.append(context)
        return client_module.open_http(url, timeout)  # type: ignore[return-value]

    monkeypatch.setattr(client_module, "open_http_trusting", trusting)
    dialog = HubDialog(None)
    qtbot.addWidget(dialog)
    dialog.url.setText("https://hub.test")
    dialog.token.setText(user.token)
    dialog.ca_bundle.setText(str(ca))
    with qtbot.waitSignal(dialog.accepted, timeout=10_000):
        dialog.try_connect()
    assert trusted
    saved = load_connection()
    assert saved is not None
    assert saved.ca_bundle == str(tunehive_home() / CA_FILE)

    broken = Path(saved.ca_bundle).with_name("broken.pem")
    broken.write_text("not a certificate", encoding="utf-8")
    again = HubDialog(saved)
    qtbot.addWidget(again)
    assert again.ca_bundle.text() == saved.ca_bundle
    again.ca_bundle.setText(str(broken))
    again.try_connect()
    qtbot.waitUntil(lambda: again.connect_button.isEnabled(), timeout=10_000)
    assert "CA certificate" in again.status.text()
