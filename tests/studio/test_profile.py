"""The profile behind the avatar: display name and avatar color, here and on the Hub."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.identity import LocalIdentity, load_or_create_identity
from tunehive.core.sync import client as client_module
from tunehive.core.sync.connection import HubConnection
from tunehive.hub.app import create_app
from tunehive.hub.store import HubStore
from tunehive.studio.chrome import TopBar
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import AVATAR_COLOR_KEY, MainWindow
from tunehive.studio.profile import ProfileDialog, avatar_colors
from tunehive.studio.theme import COLORS

URL = "http://hub.test:8765"


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[HubStore]:
    with HubStore(":memory:") as store:
        app = create_app(store)
        monkeypatch.setattr(
            client_module, "open_http", lambda url, timeout: TestClient(app, base_url=url)
        )
        yield store


def test_the_dialog_changes_name_and_color(qtbot: QtBot) -> None:
    identity = LocalIdentity(user_id="u_local", display_name="Ayşe Yılmaz")
    dialog = ProfileDialog(identity, "amber", None, None)
    qtbot.addWidget(dialog)
    assert dialog.preview.text() == "AY"
    assert "Not connected" in dialog.server.text()
    assert dialog.user_id.text() == "Your ID: u_local"

    dialog.name.setText("   ")
    assert not dialog.save.isEnabled()
    dialog.name.setText("  Ayşe   Demir ")
    assert dialog.preview.text() == "AD"
    teal = next(b for b in dialog.buttons() if b.property("avatar_color") == "teal")
    teal.click()
    assert dialog.color == "teal"
    assert avatar_colors("teal")[0] in dialog.preview.styleSheet()
    with qtbot.waitSignal(dialog.saved) as saved:
        dialog.save.click()
    assert saved.args == ["Ayşe Demir", "teal"]


def test_the_avatar_opens_the_profile(qtbot: QtBot) -> None:
    bar = TopBar()
    qtbot.addWidget(bar)
    bar.set_user(LocalIdentity(user_id="u_local", display_name="Ayşe Yılmaz"), "rose")
    assert bar.avatar.text() == "AY"
    assert "your profile" in bar.avatar.toolTip()
    with qtbot.waitSignal(bar.profile_requested, timeout=1_000):
        bar.avatar.click()


def test_unknown_colors_fall_back_to_amber() -> None:
    assert avatar_colors("plaid") == (COLORS["avatar"], COLORS["on_avatar"])


def test_saving_updates_the_avatar_the_identity_and_the_hub(
    qtbot: QtBot, store: HubStore, tmp_path: Path
) -> None:
    user = store.create_user("Ayşe", role="reviewer")
    identity = load_or_create_identity()
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(identity, settings, detect_hardware=False)
    qtbot.addWidget(window)
    with qtbot.waitSignal(window.sync.team_changed, timeout=10_000):
        window.sync.set_connection(HubConnection(url=URL, token=user.token))

    dialog = ProfileDialog(window.identity, window.avatar_color(), URL, window.sync.role)
    qtbot.addWidget(dialog)
    assert "as reviewer" in dialog.server.text()

    window.save_profile("Ayşe Demir", "violet")
    assert window.top_bar.avatar.text() == "AD"
    assert avatar_colors("violet")[0] in window.top_bar.avatar.styleSheet()
    assert settings.value(AVATAR_COLOR_KEY) == "violet"
    assert load_or_create_identity().display_name == "Ayşe Demir"
    assert load_or_create_identity().user_id == identity.user_id  # the ID never changes
    qtbot.waitUntil(lambda: store.team().members[0].display_name == "Ayşe Demir", timeout=10_000)
    window.sync.stop()

    again = MainWindow(load_or_create_identity(), settings, detect_hardware=False)
    qtbot.addWidget(again)
    assert again.top_bar.avatar.text() == "AD"
    assert avatar_colors("violet")[0] in again.top_bar.avatar.styleSheet()
