"""System info's Tunehive version card: check for updates only on a button press."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core import updates
from tunehive.core.errors import TunehiveError
from tunehive.core.identity import LocalIdentity
from tunehive.core.updates import Change, InstallInfo, UpdateCheck
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.system_info import SystemInfoDialog

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
INFO = InstallInfo(
    source="C:/src/Tunehive",
    commit="a" * 40,
    version="0.1.0",
    installed_at=datetime(2026, 12, 9, 10, 0, tzinfo=UTC),
)
NEWER = UpdateCheck(
    current="a" * 40,
    latest="b" * 40,
    behind=3,
    changes=[Change(title="Fix a typo"), Change(title="Profile menu", pull_request=53)],
)


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    return window


def dialog_for(qtbot: QtBot, window: MainWindow) -> SystemInfoDialog:
    dialog = SystemInfoDialog([], window, load=False)
    qtbot.addWidget(dialog)
    window._wire_updates(dialog)
    return dialog


def test_a_studio_run_from_source_cannot_update_itself(
    qtbot: QtBot, window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(updates, "load_install_info", lambda: None)
    card = dialog_for(qtbot, window).updates
    assert not card.check_button.isEnabled()
    assert "git pull" in card.version.text()


def test_check_then_update_and_restart(
    qtbot: QtBot, window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[InstallInfo] = []
    started: list[Any] = []
    monkeypatch.setattr(updates, "load_install_info", lambda: INFO)

    def check(info: InstallInfo) -> UpdateCheck:
        checked.append(info)
        return NEWER

    monkeypatch.setattr(updates, "check_for_update", check)
    monkeypatch.setattr(
        updates, "start_update", lambda info, check, pid: started.append((info, check, pid))
    )
    dialog = dialog_for(qtbot, window)
    card = dialog.updates
    assert card.version.text().startswith("Version 0.1.0 · aaaaaaa · installed")
    assert checked == []  # nothing is fetched until the button is pressed

    card.check_button.click()
    qtbot.waitUntil(lambda: card.update_button.isVisibleTo(card), timeout=5_000)
    assert checked == [INFO]
    assert "A new version is ready: 3 changes." in card.result.text()
    assert "• #53 Profile menu" in card.result.text()

    card.update_button.click()
    assert started and started[0][:2] == (INFO, NEWER)
    assert "Studio closes now" in card.result.text()


def test_up_to_date_and_errors_are_said_plainly(
    qtbot: QtBot, window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(updates, "load_install_info", lambda: INFO)
    results: list[UpdateCheck | Exception] = [
        NEWER.model_copy(update={"behind": 0, "changes": []}),
        TunehiveError("update.fetch_failed"),
    ]

    def check(_info: InstallInfo) -> UpdateCheck:
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(updates, "check_for_update", check)
    card = dialog_for(qtbot, window).updates
    card.check_button.click()
    qtbot.waitUntil(lambda: card.result.text() == "Studio is up to date.", timeout=5_000)
    assert not card.update_button.isVisibleTo(card)
    card.check_button.click()
    qtbot.waitUntil(lambda: "Could not reach GitHub" in card.result.text(), timeout=5_000)
    assert card.check_button.isEnabled()


def test_no_update_while_a_job_runs(
    qtbot: QtBot, window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(updates, "start_update", lambda *args: started.append(args))
    monkeypatch.setattr(window, "busy_job", lambda: "training")
    dialog = dialog_for(qtbot, window)
    window.update_studio(INFO, NEWER, dialog.updates, dialog)
    assert started == []
    assert "Wait until the running job finishes" in dialog.updates.result.text()
