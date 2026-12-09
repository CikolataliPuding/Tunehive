"""Studio fits on a laptop screen with display scaling (1920 x 1080 at 125% or 150%)."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QWidget
from pytestqt.qtbot import QtBot

from tunehive.core.identity import LocalIdentity
from tunehive.studio.main_window import GEOMETRY_KEY, MainWindow
from tunehive.studio.widgets import fit_to_screen

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
SCALED_150_WIDTH = 1280
"""A 1920 pixel wide screen at 150% scaling has this many logical pixels."""


def test_a_window_never_opens_larger_than_the_screen(qtbot: QtBot, qapp: QApplication) -> None:
    widget = QWidget()
    qtbot.addWidget(widget)
    screen = qapp.primaryScreen()
    assert screen is not None
    free = screen.availableGeometry()
    fit_to_screen(widget, 10_000, 10_000)
    assert widget.width() <= free.width()
    assert widget.height() <= free.height()
    fit_to_screen(widget, 300, 200)
    assert (widget.width(), widget.height()) == (300, 200)


def test_the_main_window_fits_at_150_percent_and_keeps_its_size(
    qtbot: QtBot, tmp_path: Path
) -> None:
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    # Every page counts: a stack of pages is as wide as its widest page.
    assert window.minimumSizeHint().width() <= SCALED_150_WIDTH
    window.resize(window.minimumSizeHint().width() + 40, 456)
    window.close()
    assert settings.value(GEOMETRY_KEY) is not None

    # The test screen is smaller than the window, so Qt narrows it to fit; the height
    # shows the saved size came back.
    again = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(again)
    assert again.height() == 456
