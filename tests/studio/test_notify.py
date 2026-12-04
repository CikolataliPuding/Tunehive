"""Desktop notifications when a long job ends, and Studio's own taskbar entry."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QWidget
from pytestqt.qtbot import QtBot

from tunehive.studio import app as studio_app
from tunehive.studio.i18n import install_language
from tunehive.studio.notify import Notifier


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)


def test_a_notice_is_sent_while_studio_is_not_the_active_window(
    qtbot: QtBot, settings: QSettings
) -> None:
    window = QWidget()
    qtbot.addWidget(window)
    notifier = Notifier(window, settings)
    assert notifier.enabled
    notifier.notify("Run a1b2c3 finished", "Train loss 1.2.", "success")
    assert [n.title for n in notifier.sent] == ["Run a1b2c3 finished"]
    notifier.close()


def test_notifications_can_be_turned_off_and_stay_off(qtbot: QtBot, settings: QSettings) -> None:
    window = QWidget()
    qtbot.addWidget(window)
    notifier = Notifier(window, settings)
    notifier.set_enabled(False)
    notifier.notify("Run finished", "", "success")
    assert notifier.sent == []
    assert not Notifier(window, settings).enabled  # saved


def test_the_taskbar_entry_is_studios_own(monkeypatch: pytest.MonkeyPatch) -> None:
    # Off Windows nothing happens; on Windows the call must not raise.
    studio_app.use_own_taskbar_entry()
    monkeypatch.setattr(studio_app.sys, "platform", "linux")
    studio_app.use_own_taskbar_entry()
