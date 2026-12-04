"""The command palette (Ctrl+K), keyboard shortcuts, and the two workflow screens."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel
from pytestqt.qtbot import QtBot

from tunehive.core.identity import LocalIdentity
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import SHORTCUTS, MainWindow
from tunehive.studio.palette import Command, CommandPalette, filter_commands, fold
from tunehive.studio.screens import Screen

IDENTITY = LocalIdentity(user_id="u_test", display_name="Egemen Korkmaz")


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def noop() -> None:
    return None


COMMANDS = [
    Command("New run", noop, "Ctrl+N", "Run"),
    Command("Try the latest finished run", noop, "Ctrl+T", "Run"),
    Command("Eğitim ayarları", noop, "", "Git"),
    Command("Compare runs", noop, "", "Run"),
]


def test_search_ignores_case_accents_and_word_order() -> None:
    assert fold("EĞİTİM ılık") == "egitim ilik"
    assert [c.title for c in filter_commands("egitim", COMMANDS)] == ["Eğitim ayarları"]
    assert [c.title for c in filter_commands("run latest", COMMANDS)] == [
        "Try the latest finished run"
    ]
    # Titles that start with the query come first.
    assert filter_commands("run", COMMANDS)[0].title == "New run"
    assert filter_commands("compare", COMMANDS)[0].title == "Compare runs"
    assert len(filter_commands("", COMMANDS)) == len(COMMANDS)


def test_the_palette_runs_the_chosen_command(qtbot: QtBot) -> None:
    ran: list[str] = []
    commands = [
        Command("New run", lambda: ran.append("new"), "Ctrl+N"),
        Command("Compare runs", lambda: ran.append("compare")),
    ]
    palette = CommandPalette(commands)
    qtbot.addWidget(palette)
    palette.search.setText("comp")
    assert palette.visible_titles() == ["Compare runs"]
    QTest.keyClick(palette.search, Qt.Key.Key_Return)
    assert palette.chosen is not None
    palette.chosen.action()
    assert ran == ["compare"]


def test_screen_tabs(qtbot: QtBot) -> None:
    first, second = QLabel("a"), QLabel("b")
    screen = Screen([("one", "One", first), ("two", "Two", second)])
    qtbot.addWidget(screen)
    assert screen.current_tab() == "one"
    with qtbot.waitSignal(screen.tab_selected) as selected:
        screen.buttons["two"].click()
    assert selected.args == ["two"]
    screen.show_tab("two")
    assert screen.stack.currentWidget() is second
    screen.set_done("one", True)
    assert screen.buttons["one"].text().endswith("✓")
    screen.set_done("one", False)
    assert screen.buttons["one"].text() == "One"


def test_window_commands_and_shortcuts(qtbot: QtBot, tmp_path: Path) -> None:
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    # Without a project: only project and theme commands.
    titles = [c.title for c in window.commands()]
    assert "Open project…" in titles and "New run" not in titles
    assert set(window.shortcuts) == set(SHORTCUTS)
    assert window.shortcuts["palette"].key().toString() == "Ctrl+K"
    window.shortcuts["results"].activated.emit()  # ignored without a project
    assert window.pages.currentWidget() is window.welcome

    window.create_project(tmp_path / "p", "Lab")
    titles = [c.title for c in window.commands()]
    for expected in ("New run", "Compare runs", "Results", "Connect a server…"):
        assert expected in titles
    assert "Turn off desktop notifications" in titles
    toggle = next(c for c in window.commands() if c.title == "Turn off desktop notifications")
    toggle.action()
    assert not window.notifier.enabled
    window.shortcuts["prepare"].activated.emit()
    assert window.pages.currentWidget() is window.prepare
    window.show_tab("evaluation")
    assert window.current_step() == "evaluation"
    assert window.sidebar.buttons["results"].isChecked()
