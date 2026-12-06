"""Task templates in Studio: chosen in the new-assistant dialog, shown on the overview,
and used as advice when setting up training."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Assistant, Project
from tunehive.core.models.catalog import inspect_model
from tunehive.core.models.sources import ModelRef
from tunehive.core.templates import TemplateRef, all_templates, latest_template
from tunehive.studio.data import AssistantSnapshot
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.pages import NewAssistantDialog, OverviewPage
from tunehive.studio.wizard import TrainingSetup

ROOT = Path(__file__).resolve().parents[2]
ACTOR = "u_test"
SOC = TemplateRef(template_id="soc-assistant", version=1)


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
def project(tmp_path: Path) -> Project:
    return Project.init(tmp_path / "proj", name="test", actor=ACTOR)


def dialog_for(project: Project, qtbot: QtBot) -> NewAssistantDialog:
    def create(name: str, description: str, template: TemplateRef | None) -> Assistant:
        return project.create_assistant(
            name, actor=ACTOR, sink=lambda e: None, description=description, template=template
        )

    dialog = NewAssistantDialog(create)
    qtbot.addWidget(dialog)
    return dialog


def test_template_texts_are_listed_for_translation() -> None:
    source = (ROOT / "src" / "tunehive" / "studio" / "template_texts.py").read_text("utf-8")
    listed = {
        node.args[1].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "QT_TRANSLATE_NOOP"
        and isinstance(node.args[1], ast.Constant)
    }
    texts = {text for template in all_templates() for text in template.user_texts()}
    assert listed == texts, "run: uv run python scripts/update_translations.py --sync-core"


def test_the_dialog_offers_the_templates(english: None, qtbot: QtBot, project: Project) -> None:
    dialog = dialog_for(project, qtbot)
    titles = [dialog.template.itemText(i) for i in range(dialog.template.count())]
    assert titles == [
        "General Q&A over documents",
        "Maintenance manual assistant",
        "Security operations (SOC) assistant",
        "Course assistant",
        "No template",
    ]
    assert "Suggested base models: 0.5B to 8B parameters" in dialog.template_summary.text()

    dialog.template.setCurrentIndex(dialog.template.findData("soc-assistant"))
    assert "3B to 14B" in dialog.template_summary.text()
    assert "Best quality" in dialog.template_summary.text()
    dialog.name.setText("SOC")
    dialog.create_button.click()
    assert dialog.created is not None
    assert project.get_assistant("soc").template == SOC


def test_an_assistant_can_start_without_a_template(
    english: None, qtbot: QtBot, project: Project
) -> None:
    dialog = dialog_for(project, qtbot)
    dialog.template.setCurrentIndex(dialog.template.count() - 1)
    assert dialog.chosen_template() is None
    assert "Start empty" in dialog.template_summary.text()
    dialog.name.setText("Plain")
    dialog.create_button.click()
    assert project.get_assistant("plain").template is None


def test_the_overview_shows_the_templates_guide(
    english: None, qtbot: QtBot, project: Project
) -> None:
    page = OverviewPage()
    qtbot.addWidget(page)
    soc = project.create_assistant("SOC", actor=ACTOR, sink=lambda e: None, template=SOC)
    page.set_snapshot(AssistantSnapshot(soc, versions=[], runs=[]))
    card = page.template_card
    assert card.isVisibleTo(page)
    assert card.title.text() == "Task template: Security operations (SOC) assistant"
    assert card.guide.text().startswith("Add incident response runbooks")
    assert "phishing" in card.examples.text()

    plain = project.create_assistant("Plain", actor=ACTOR, sink=lambda e: None)
    page.set_snapshot(AssistantSnapshot(plain, versions=[], runs=[]))
    assert not card.isVisibleTo(page)


def test_a_template_from_a_newer_tunehive_is_explained(
    english: None, qtbot: QtBot, project: Project
) -> None:
    page = OverviewPage()
    qtbot.addWidget(page)
    newer = TemplateRef(template_id="soc-assistant", version=99)
    assistant = project.create_assistant("New", actor=ACTOR, sink=lambda e: None, template=newer)
    page.set_snapshot(AssistantSnapshot(assistant, versions=[], runs=[]))
    assert "Update Tunehive" in page.template_card.guide.text()


def test_training_starts_from_the_templates_preset(
    english: None, qtbot: QtBot, instructions_jsonl: Path, tiny_model_dir: Path
) -> None:
    ref = ModelRef(source="local", ref=str(tiny_model_dir))
    draft = RunDraft(dataset_path=instructions_jsonl, model_ref=ref, model=inspect_model(ref))
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    setup.set_developer_mode(False)
    before = draft.preset
    setup.set_template(latest_template("soc-assistant"))
    assert (before, draft.preset) == ("balanced", "best")
    assert setup.preset_buttons["best"].isChecked()
    note = setup.template_note.text()
    assert "suggests base models of 3B to 14B parameters" in note
    assert "outside this range" in note  # the tiny test model

    setup.preset_buttons["fast"].click()
    setup.set_template(latest_template("soc-assistant"))  # the assistant loaded again
    assert draft.preset == "fast"

    setup.set_template(None)
    assert setup.template_note.isHidden()


def test_template_texts_are_translated(turkish: None, qtbot: QtBot, project: Project) -> None:
    dialog = dialog_for(project, qtbot)
    assert dialog.template.itemText(1) == "Bakım el kitabı asistanı"
