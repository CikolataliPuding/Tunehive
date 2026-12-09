"""Studio M1: theme, background tasks, translations and the main window."""

import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication, QPushButton
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project, RunSummary
from tunehive.core.identity import LocalIdentity
from tunehive.core.templates import TemplateRef
from tunehive.protocol.events import AssistantCreated, AssistantCreatedPayload
from tunehive.studio import text
from tunehive.studio.chrome import Sidebar
from tunehive.studio.data import AssistantSnapshot, load_assistant
from tunehive.studio.i18n import choose_language, install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.pages import NewAssistantDialog, OverviewPage
from tunehive.studio.profile import initials
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import apply_theme

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = LocalIdentity(user_id="u_test", display_name="Egemen Korkmaz")


@pytest.fixture
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield
    install_language(qapp, "en")


@pytest.fixture
def turkish(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "tr")
    yield
    install_language(qapp, "en")


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant(
            "Kompresör bakım asistanı", actor=IDENTITY.user_id, sink=log.record
        )
    return project


# --- helpers --------------------------------------------------------------------------


def test_apply_theme(qapp: QApplication) -> None:
    apply_theme(qapp)
    assert "QFrame#Card" in qapp.styleSheet()


def test_themes_define_the_same_colors(qapp: QApplication) -> None:
    import re

    from tunehive.studio import theme

    assert theme.DARK.keys() == theme.LIGHT.keys()
    try:
        for name in theme.THEMES:
            apply_theme(qapp, name)
            sheet = qapp.styleSheet()
            assert theme.COLORS["canvas"] in sheet
            assert theme.STATUS_COLORS["finished"] == (
                theme.COLORS["success"],
                theme.COLORS["success_soft"],
            )
            # Every color in the stylesheet comes from the active palette.
            used = set(re.findall(r"#[0-9A-Fa-f]{6}\b", sheet))
            assert used <= set(theme.COLORS.values())
    finally:
        apply_theme(qapp, "light")


def test_choose_theme(monkeypatch: pytest.MonkeyPatch) -> None:
    from tunehive.studio.theme import THEME_ENV, choose_theme

    monkeypatch.delenv(THEME_ENV, raising=False)
    assert choose_theme(None) == "dark"
    assert choose_theme("light") == "light"
    assert choose_theme("pink") == "dark"
    monkeypatch.setenv(THEME_ENV, "light")
    assert choose_theme("dark") == "light"


def test_the_theme_button_switches_at_once_and_is_kept(
    qtbot: QtBot, settings: QSettings, english: None, qapp: QApplication
) -> None:
    from tunehive.studio import theme
    from tunehive.studio.theme import THEME_KEY, current_theme

    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    start = current_theme()
    other = "light" if start == "dark" else "dark"
    chart = window.training_step.view.chart
    try:
        window.top_bar.theme.click()
        assert settings.value(THEME_KEY) == other
        assert current_theme() == other  # no restart needed
        assert theme.PALETTES[other]["canvas"] in qapp.styleSheet()
        assert chart.plot.backgroundBrush().color().name().lower() == theme.COLORS["card"].lower()
        assert theme.COLORS["accent"] in chart.train_legend.text()
        window.top_bar.theme.click()
        assert settings.value(THEME_KEY) == start
        assert current_theme() == start
    finally:
        theme.apply_theme(qapp, start)


def test_initials() -> None:
    assert initials("Egemen Korkmaz") == "EK"
    assert initials("ayse") == "A"
    assert initials("") == "?"


def test_relative_time_and_events(english: None) -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    assert text.relative_time(now - timedelta(seconds=20), now) == "just now"
    assert text.relative_time(now - timedelta(minutes=3), now) == "3 min ago"
    assert text.relative_time(now - timedelta(hours=5), now) == "5 h ago"
    event = AssistantCreated(
        actor="u_1", assistant_id="a", payload=AssistantCreatedPayload(name="Support")
    )
    assert text.describe_event(event, {"a": "Support"}) == "Created assistant Support"


def test_background_task_result_arrives_on_the_ui_thread(qtbot: QtBot) -> None:
    import threading

    results: list[tuple[int, int]] = []
    run_in_background(lambda: 6 * 7, lambda value: results.append((value, threading.get_ident())))
    qtbot.waitUntil(lambda: bool(results), timeout=5000)
    assert results == [(42, threading.get_ident())]

    errors: list[Exception] = []
    run_in_background(lambda: 1 / 0, lambda _: None, errors.append)
    qtbot.waitUntil(lambda: bool(errors), timeout=5000)
    assert isinstance(errors[0], ZeroDivisionError)


# --- translations ---------------------------------------------------------------------


def test_language_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUNEHIVE_LANG", raising=False)
    assert choose_language("tr_TR") == "tr"
    assert choose_language("de") in ("en", "tr")  # falls back to the system language
    monkeypatch.setenv("TUNEHIVE_LANG", "tr")
    assert choose_language("en") == "tr"


def test_turkish_ui_text_and_numbers(turkish: None, qtbot: QtBot) -> None:
    assert QCoreApplication.translate("StudioText", "just now") == "az önce"
    assert text.number(1.18) == "1,18"
    sidebar = Sidebar()
    qtbot.addWidget(sidebar)
    assert sidebar.buttons["prepare"].text() == "1  Hazırla"


def test_english_numbers(english: None) -> None:
    assert text.number(1.18) == "1.18"


def test_every_ui_string_is_translated() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "update_translations.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# --- pages ----------------------------------------------------------------------------


def test_overview_shows_runs(english: None, qtbot: QtBot, project: Project) -> None:
    page = OverviewPage()
    qtbot.addWidget(page)
    snapshot = load_assistant(project, "kompresor-bakim-asistani")
    run = RunSummary(
        run_id="a1b2c3",
        status="finished",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        method="qlora",
        started_at=datetime.now(UTC),
        completed_steps=72,
        total_steps=72,
        final_loss=0.1157,
    )
    page.set_snapshot(AssistantSnapshot(snapshot.assistant, versions=[], runs=[run]))

    assert page.title.text() == "Kompresör bakım asistanı"
    assert page.runs.rowCount() == 1
    cells = [page.runs.item(0, column) for column in (0, 6)]
    assert [cell.text() if cell else None for cell in cells] == ["#a1b2c3", "0.1157"]
    assert page.run_count.value.text() == "1"
    assert page.versions_empty.isVisibleTo(page)
    assert not page.runs_empty.isVisibleTo(page)

    with qtbot.waitSignal(page.run_opened) as opened:
        page.runs.cellDoubleClicked.emit(0, 0)
    assert opened.args == ["a1b2c3"]

    sidebar = Sidebar()
    qtbot.addWidget(sidebar)
    sidebar.set_recent_runs([run])
    entry = sidebar.findChild(QPushButton, "RecentRun")
    assert entry is not None and entry.text() == "#a1b2c3 · loss 0.12"
    with qtbot.waitSignal(sidebar.run_opened) as clicked:
        entry.click()
    assert clicked.args == ["a1b2c3"]


def test_new_assistant_dialog(english: None, qtbot: QtBot, project: Project) -> None:
    def create(name: str, description: str, template: TemplateRef | None):  # type: ignore[no-untyped-def]
        with project.event_log() as log:
            return project.create_assistant(
                name, actor="u_test", sink=log.record, description=description, template=template
            )

    dialog = NewAssistantDialog(create)
    qtbot.addWidget(dialog)
    dialog.create_button.click()
    assert dialog.error.text() == "Enter a name for the assistant."
    assert dialog.created is None

    dialog.name.setText("SOC triage")
    dialog.description.setPlainText("Sorts alerts.")
    dialog.create_button.click()
    assert dialog.created is not None
    assert project.get_assistant("soc-triage").description == "Sorts alerts."


# --- main window ----------------------------------------------------------------------


def test_window_without_project_shows_welcome(
    english: None, qtbot: QtBot, settings: QSettings
) -> None:
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    assert window.pages.currentWidget() is window.welcome
    assert not window.sidebar.buttons["overview"].isEnabled()
    assert window.top_bar.avatar.text() == "EK"


def test_window_opens_project_and_remembers_it(
    english: None, qtbot: QtBot, settings: QSettings, project: Project
) -> None:
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root / "assistants")  # any folder inside the project

    qtbot.waitUntil(
        lambda: window.overview.title.text() == "Kompresör bakım asistanı", timeout=5000
    )
    assert window.pages.currentWidget() is window.overview
    assert window.top_bar.selector.count() == 1
    assert window.top_bar.project.text() == "Project: Bakım"
    assert settings.value("last_project") == str(project.root)

    activity = window.team.findChildren(type(window.top_bar.project))
    assert any("Created assistant Kompresör bakım asistanı" in w.text() for w in activity)

    window.show_step("training")
    assert window.current_step() == "settings"  # no run yet: the training settings
    assert window.pages.currentWidget() is window.prepare
    assert window.sidebar.buttons["prepare"].isChecked()
    window.show_step("results")
    assert window.current_step() == "training"
    assert window.sidebar.buttons["results"].isChecked()

    again = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(again)
    again.restore_last_project()
    qtbot.waitUntil(lambda: again.top_bar.selector.count() == 1, timeout=5000)


def test_open_folder_without_project_shows_error(
    english: None, qtbot: QtBot, settings: QSettings, tmp_path: Path
) -> None:
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(tmp_path)
    assert "tunehive init" in window.welcome.error.text()
    assert window.pages.currentWidget() is window.welcome


def test_core_messages_are_listed_for_translation() -> None:
    import ast

    from tunehive.core.errors import MESSAGES

    source = (ROOT / "src" / "tunehive" / "studio" / "core_messages.py").read_text("utf-8")
    listed = {
        node.args[1].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "QT_TRANSLATE_NOOP"
        and isinstance(node.args[1], ast.Constant)
    }
    assert listed == set(MESSAGES.values()), (
        "run: uv run python scripts/update_translations.py --sync-core"
    )


def test_core_errors_in_turkish_keep_their_details(turkish: None) -> None:
    message = text.error_message("dataset.missing_column", {"column": "output", "count": 2})
    assert message == "'output' sütunu 2 satırda eksik ya da boş."


def test_chart_ticks_follow_the_ui_locale(turkish: None) -> None:
    from tunehive.studio.charts import LocaleAxis

    axis = LocaleAxis("left")
    assert axis.tickStrings([0.5, 1.0], 1.0, 0.5) == ["0,5", "1,0"]
    assert axis.tickStrings([100.0, 200.0], 1.0, 100.0) == ["100", "200"]
