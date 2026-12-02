"""The publish step: submitting, reviewing and publishing versions from Studio."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.identity import LocalIdentity
from tunehive.core.sync import client as client_module
from tunehive.core.sync.connection import HubConnection
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.store import HubStore
from tunehive.protocol.registry import RegistryAssistant, RegistryVersion
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.publish import PublishRow, allowed_actions, publish_rows

URL = "http://hub.test:8765"
MakeVersion = Callable[..., str]


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def remote(version_id: str, state: str, submitted_by: str = "u_a") -> RegistryVersion:
    return RegistryVersion.model_validate(
        {
            "assistant_id": "destek",
            "version_id": version_id,
            "number": int(version_id[1:]),
            "state": state,
            "run_id": "r",
            "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_model_revision": None,
            "base_model_license": None,
            "method": "qlora",
            "dataset_name": None,
            "dataset_version_id": "sha256:x",
            "eval_set_name": None,
            "eval_set_hash": None,
            "improved": 3,
            "regressed": 0,
            "unchanged": 1,
            "created_by": submitted_by,
            "submitted_by": submitted_by,
            "submitted_at": datetime(2026, 12, 2, tzinfo=UTC),
            "reviewed_by": None,
            "reviewed_at": None,
            "review_note": None,
            "self_approved": False,
            "published_by": None,
            "published_at": None,
            "package_sha256": "0" * 64,
            "package_bytes": 1,
        }
    )


def test_actions_follow_role_state_and_authorship() -> None:
    submitted = PublishRow("v2", 2, None, remote("v2", "submitted", submitted_by="u_a"))
    assert allowed_actions(submitted, "u_a", "builder", None) == set()
    assert allowed_actions(submitted, "u_a", "reviewer", None) == {"reject"}  # own version
    assert allowed_actions(submitted, "u_b", "reviewer", None) == {"approve", "reject"}
    assert allowed_actions(submitted, "u_a", "admin", None) == {"approve", "reject"}
    approved = PublishRow("v2", 2, None, remote("v2", "approved"))
    assert allowed_actions(approved, "u_b", "reviewer", None) == {"publish"}
    retired = PublishRow("v1", 1, None, remote("v1", "retired"))
    assert allowed_actions(retired, "u_b", "reviewer", "v2") == {"rollback"}
    assert allowed_actions(retired, "u_b", "member", "v2") == set()
    assert allowed_actions(submitted, None, None, None) == set()


def test_rows_join_this_project_and_the_team_server() -> None:
    registry = RegistryAssistant(
        assistant_id="destek",
        name="Destek",
        project_id="p_1",
        published_version_id=None,
        versions=[remote("v1", "submitted")],
    )
    rows = publish_rows([], registry)
    assert [(r.version_id, r.state) for r in rows] == [("v1", "submitted")]
    assert publish_rows([], None) == []


class Team:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.store = HubStore(":memory:")
        app = create_app(self.store, files=FileStore(tmp_path / "files"))
        monkeypatch.setattr(
            client_module, "open_http", lambda url, timeout: TestClient(app, base_url=url)
        )
        self.ayse = self.store.create_user("Ayşe", role="builder")
        self.rev = self.store.create_user("Rıza", role="reviewer")
        self.project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
        with self.project.event_log() as log:
            self.project.create_assistant("Destek", actor="u_local", sink=log.record)
        self.tmp = tmp_path

    def window(self, qtbot: QtBot, token: str, name: str) -> MainWindow:
        settings = QSettings(str(self.tmp / f"{name}.ini"), QSettings.Format.IniFormat)
        window = MainWindow(LocalIdentity(user_id="u_local", display_name=name), settings, False)
        qtbot.addWidget(window)
        window.confirm = lambda title, question: True  # type: ignore[method-assign]
        window.sync.set_connection(HubConnection(url=URL, token=token))
        window.open_project(self.project.root)
        qtbot.waitUntil(lambda: window.assistant_id == "destek", timeout=10_000)
        qtbot.waitUntil(lambda: window.sync.role is not None, timeout=10_000)
        return window


@pytest.fixture
def team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Team]:
    team = Team(tmp_path, monkeypatch)
    yield team
    team.store.close()


def page_state(window: MainWindow, version_id: str) -> str:
    row = next(r for r in window.publish_page.rows if r.version_id == version_id)
    return row.state


def test_submit_review_and_publish_from_studio(
    qtbot: QtBot, team: Team, make_version: MakeVersion
) -> None:
    make_version(team.project, "destek", 1, b"weights")
    ayse = team.window(qtbot, team.ayse.token, "Ayşe")
    ayse.show_step("publish")
    page = ayse.publish_page
    qtbot.waitUntil(lambda: len(page.rows) == 1, timeout=10_000)
    assert page_state(ayse, "v1") == "local"
    assert page.buttons["submit"].isVisible() or not page.buttons["submit"].isHidden()
    assert page.buttons["approve"].isHidden()

    page.buttons["submit"].click()
    qtbot.waitUntil(lambda: page_state(ayse, "v1") == "submitted", timeout=10_000)
    assert page.buttons["approve"].isHidden()  # a builder can't approve
    assert "Waiting for a reviewer" in page.hint.text()

    reviewer = team.window(qtbot, team.rev.token, "Rıza")
    reviewer.show_step("publish")
    review = reviewer.publish_page
    qtbot.waitUntil(lambda: len(review.rows) == 1, timeout=10_000)
    assert not review.buttons["approve"].isHidden()
    review.note.setText("Gerileme yok.")
    review.buttons["approve"].click()
    qtbot.waitUntil(lambda: page_state(reviewer, "v1") == "approved", timeout=10_000)
    review.buttons["publish"].click()
    qtbot.waitUntil(lambda: page_state(reviewer, "v1") == "published", timeout=10_000)
    assert review.published == "v1"
    assert "Published: v1" in review.summary.text()

    types = [e.event.type for e in team.store.events_after(0, 100)]
    assert [t for t in types if t.startswith("version.")] == [
        "version.submitted",
        "version.approved",
        "version.published",
    ]
    ayse.sync.stop()
    reviewer.sync.stop()


def test_publish_step_without_a_team_server(qtbot: QtBot, tmp_path: Path) -> None:
    project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
    with project.event_log() as log:
        project.create_assistant("Destek", actor="u_local", sink=log.record)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(LocalIdentity(user_id="u_local", display_name="A"), settings, False)
    qtbot.addWidget(window)
    window.sync.set_connection(None)
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id == "destek", timeout=10_000)
    window.show_step("publish")
    qtbot.waitUntil(lambda: not window.publish_page.offline.isHidden(), timeout=10_000)
    assert window.publish_page.content.isHidden()
