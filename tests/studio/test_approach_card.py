"""The overview's advice card: documents only, fine-tuning or both."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.advice.approach import ApproachFacts, recommend
from tunehive.core.assistants.project import Project
from tunehive.core.identity import LocalIdentity
from tunehive.studio.approach import ApproachCard
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_test", display_name="Test")
ASSISTANT = "Bakım asistanı"


@pytest.fixture
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield
    install_language(qapp, "en")


def test_card_shows_the_advice_and_asks_for_the_next_tab(english: None, qtbot: QtBot) -> None:
    card = ApproachCard()
    qtbot.addWidget(card)
    card.set_recommendation(recommend(ApproachFacts()))
    assert card.headline.text() == "Add documents or training data first"
    assert "no documents and no training data" in card.reasons.text()
    assert card.open.text() == "Open Documents"
    with qtbot.waitSignal(card.step_requested) as blocker:
        card.open.click()
    assert blocker.args == ["knowledge", "approach.next.add_documents"]


def test_a_saved_goal_is_shown_without_reporting_a_change(english: None, qtbot: QtBot) -> None:
    card = ApproachCard()
    qtbot.addWidget(card)
    changes: list[str] = []
    card.goal_changed.connect(changes.append)
    card.set_goal("style")
    assert card.goal.currentData() == "style"
    card.goal.setCurrentIndex(card.goal.findData("facts"))
    assert changes == ["facts"]


def test_window_loads_the_advice_and_keeps_the_goal(
    english: None, qtbot: QtBot, tmp_path: Path
) -> None:
    project = Project.init(tmp_path / "proj", name="Test", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant(ASSISTANT, actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root)
    card = window.overview.approach
    qtbot.waitUntil(lambda: card.recommendation is not None, timeout=5000)
    assert card.recommendation is not None
    assert card.recommendation.approach == "add_data"

    card.goal.setCurrentIndex(card.goal.findData("style"))
    qtbot.waitUntil(
        lambda: card.recommendation is not None and card.recommendation.approach == "fine_tune",
        timeout=5000,
    )
    assert card.open.text() == "Open Dataset"
    stored = [key for key in settings.allKeys() if key.startswith("advice/goal/")]
    assert [settings.value(key) for key in stored] == ["style"]

    card.open.click()
    assert window.current_step() == "dataset"
