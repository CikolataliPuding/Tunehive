"""Comparing runs, and starting a new run from an old one's settings."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.sources import ModelRef
from tunehive.core.training.config import AdvancedSettings, LoraSettings, TrainingConfig
from tunehive.core.training.runner import run_training
from tunehive.studio.compare_dialog import CompareDialog
from tunehive.studio.data import load_run
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
ASSISTANT = "destek"


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def project(tmp_path: Path, tiny_model_dir: Path, instructions_jsonl: Path) -> Project:
    """A project with two finished tiny runs that differ in learning rate and optimizer."""
    project = Project.init(tmp_path / "proj", name="Bakım", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Destek", actor=IDENTITY.user_id, sink=log.record)
        for run_id, rate, advanced in (
            ("run-a", 2e-4, AdvancedSettings()),
            ("run-b", 5e-4, AdvancedSettings(optimizer="adafactor", lr_scheduler="cosine")),
        ):
            config = TrainingConfig(
                actor=IDENTITY.user_id,
                assistant_id=ASSISTANT,
                run_id=run_id,
                model=ModelRef(source="local", ref=str(tiny_model_dir)),
                dataset_path=instructions_jsonl,
                output_dir=project.runs_dir(ASSISTANT) / run_id,
                device="cpu",
                lora=LoraSettings(r=4, alpha=8, target_modules=["c_attn"]),
                max_steps=4,
                batch_size=4,
                max_length=64,
                learning_rate=rate,
                advanced=advanced,
                progress_interval_seconds=0.0,
            )
            config.output_dir.mkdir(parents=True)
            (config.output_dir / "config.json").write_text(
                config.model_dump_json(), encoding="utf-8"
            )
            run_training(config, log.record)
    return project


def row_names(dialog: CompareDialog) -> list[str]:
    items = [dialog.table.item(row, 0) for row in range(dialog.table.rowCount())]
    return [item.text() for item in items if item is not None]


def test_the_compare_window(qtbot: QtBot, project: Project) -> None:
    runs = [load_run(project, ASSISTANT, run_id) for run_id in ("run-b", "run-a")]
    dialog = CompareDialog(runs)
    qtbot.addWidget(dialog)
    assert dialog.choice.count() == 2
    assert len(dialog.chosen()) == 2
    names = row_names(dialog)
    assert "learning_rate" in names
    assert "optimizer" in names
    assert "lr_scheduler" in names
    assert "base_model" not in names  # the same in both: hidden by default
    assert "final_loss" in names  # results are always shown

    dialog.only_differences.setChecked(False)
    names = row_names(dialog)
    assert "base_model" in names

    dialog.choice.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert len(dialog.chosen()) == 1
    assert dialog.table.columnCount() == 2


def test_run_again_with_the_same_settings(
    qtbot: QtBot, project: Project, tmp_path: Path, instructions_jsonl: Path
) -> None:
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id == ASSISTANT, timeout=10_000)
    qtbot.waitUntil(lambda: not window.sidebar.compare.isHidden(), timeout=10_000)

    window.training_step.setup.set_developer_mode(False)  # reusing switches it back on
    window.reuse_run("run-b")
    draft = window.draft
    assert draft.learning_rate == 5e-4
    assert draft.advanced.optimizer == "adafactor"
    assert draft.lora_r == 4
    assert draft.preset is None
    assert window.training_step.setup.developer.isChecked()
    qtbot.waitUntil(lambda: draft.preview is not None and draft.model is not None, timeout=20_000)
    assert draft.dataset_path == instructions_jsonl
    assert "run-b"[:6] in window.statusBar().currentMessage() or "loaded" in (
        window.statusBar().currentMessage()
    )
