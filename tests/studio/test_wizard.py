"""Studio M2: the new-run wizard, the training view, and runs started from Studio."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.catalog import inspect_model
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef
from tunehive.core.training.history import RunHistory
from tunehive.protocol.events import TrainingFailed, TrainingFailedPayload
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow
from tunehive.studio.wizard import DatasetStep, ModelStep, TrainingSetup, TrainingView

IDENTITY = LocalIdentity(user_id="u_test", display_name="Test User")
GPU_4GB = HardwareInfo(device="cuda", total_memory_bytes=4 * 1024**3, bf16_supported=True)


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


@pytest.fixture
def ready_draft(instructions_jsonl: Path, tiny_model_dir: Path) -> RunDraft:
    ref = ModelRef(source="local", ref=str(tiny_model_dir))
    return RunDraft(
        dataset_path=instructions_jsonl,
        preview=preview_dataset(instructions_jsonl),
        model_ref=ref,
        model=inspect_model(ref),
    )


# --- draft ----------------------------------------------------------------------------


def test_draft_needs_dataset_and_model(ready_draft: RunDraft) -> None:
    assert RunDraft().missing() == ["dataset", "model"]
    assert ready_draft.missing() == []
    recipe = ready_draft.recipe()
    assert recipe["dataset_format"] == "instruction"
    assert recipe["lora"] == {"r": 16, "alpha": 32}
    assert Path(recipe["dataset_path"]).is_absolute()


def test_draft_falls_back_to_lora_without_cuda(ready_draft: RunDraft) -> None:
    ready_draft.adapt_to(HardwareInfo(device="cpu"))
    assert ready_draft.method == "lora"
    assert ready_draft.estimate(HardwareInfo(device="cpu")) is not None
    assert ready_draft.estimate(None) is None


# --- steps ----------------------------------------------------------------------------


def test_dataset_step_previews_a_file(qtbot: QtBot, instructions_jsonl: Path) -> None:
    draft = RunDraft()
    step = DatasetStep(draft)
    qtbot.addWidget(step)
    with qtbot.waitSignal(step.changed, timeout=10_000):
        step.load(instructions_jsonl)
    assert draft.preview is not None and draft.dataset_path == instructions_jsonl
    assert step.rows.value.text() == "12"
    assert step.split.value.text() == "12 / 0"
    assert "too few for a validation split" in step.split.detail.text()
    assert step.sample.rowCount() == 12
    assert step.next.isVisibleTo(step)


def test_dataset_step_shows_plain_errors(qtbot: QtBot, tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"instruction": "a"}\n{"instruction": "b"}\n', encoding="utf-8")
    draft = RunDraft()
    step = DatasetStep(draft)
    qtbot.addWidget(step)
    with qtbot.waitSignal(step.changed, timeout=10_000):
        step.load(bad)
    assert draft.preview is None
    assert step.status.text() == (
        "The 'output' column is missing or empty in 2 rows. "
        "Use Review and fix to correct these rows."
    )
    assert not step.review.isHidden()  # the editor can open the broken file
    assert not step.next.isVisibleTo(step)


def test_model_step_checks_a_local_model(qtbot: QtBot, tiny_model_dir: Path) -> None:
    draft = RunDraft()
    step = ModelStep(draft)
    qtbot.addWidget(step)
    step.set_hardware(GPU_4GB)
    with qtbot.waitSignal(step.changed, timeout=10_000):
        step.check(ModelRef(source="local", ref=str(tiny_model_dir)))
    assert draft.model is not None
    assert step.license.value.text() == "mit"
    assert step.memory.verdict.text().endswith("Should fit.</span>")


def test_training_setup_reflects_and_updates_the_draft(qtbot: QtBot, ready_draft: RunDraft) -> None:
    empty = TrainingSetup(RunDraft())
    qtbot.addWidget(empty)
    assert not empty.start.isEnabled()
    assert empty.missing.text() == "Before you start: choose a dataset, choose a base model."

    setup = TrainingSetup(ready_draft)
    qtbot.addWidget(setup)
    setup.set_hardware(GPU_4GB)
    assert setup.start.isEnabled()
    assert setup.dataset.value.text() == "instructions"
    setup.batch.setValue(8)
    setup.method.setCurrentIndex(setup.method.findData("lora"))
    assert (ready_draft.batch_size, ready_draft.method) == (8, "lora")


def test_training_setup_needs_an_assistant(qtbot: QtBot, ready_draft: RunDraft) -> None:
    setup = TrainingSetup(ready_draft)
    qtbot.addWidget(setup)
    setup.set_has_assistant(False)
    assert not setup.start.isEnabled()
    assert setup.missing.text() == "Before you start: create an assistant."
    setup.set_has_assistant(True)
    assert setup.start.isEnabled()


def test_training_setup_warns_when_examples_are_cut(qtbot: QtBot, ready_draft: RunDraft) -> None:
    from tunehive.core.datasets.lengths import LengthStats

    setup = TrainingSetup(ready_draft)
    qtbot.addWidget(setup)
    assert setup.length_note.isHidden()

    ready_draft.lengths_state = "measuring"
    setup.refresh()
    assert "Counting" in setup.length_note.text()

    ready_draft.lengths = LengthStats(totals=[100, 300, 600, 900], prompts=[50, 250, 550, 700])
    ready_draft.lengths_state = "ready"
    ready_draft.max_length = 512
    setup.refresh()
    note = setup.length_note.text()
    assert "2 of 4 examples (50%) are longer than 512 tokens" in note
    assert "In 2 of them the question alone fills the limit" in note
    assert "900 tokens would keep 95% of the examples whole" in note
    assert setup.length_note.objectName() == "WarningText"

    setup.max_length.setValue(1024)  # the note follows the setting at once
    assert setup.length_note.text() == "All 4 examples fit in 1,024 tokens."
    assert setup.length_note.objectName() == "Secondary"


def test_main_window_measures_the_chosen_dataset(qtbot: QtBot, window: MainWindow) -> None:
    window.draft.lengths_for = None
    window.measure_lengths()
    assert window.draft.lengths_state == "measuring"
    qtbot.waitUntil(lambda: window.draft.lengths_state == "ready", timeout=30_000)
    lengths = window.draft.lengths
    assert lengths is not None and lengths.count > 0
    assert not window.training_step.setup.length_note.isHidden()


def test_training_view_shows_a_finished_run(qtbot: QtBot, make_run_events: Any) -> None:
    view = TrainingView()
    qtbot.addWidget(view)
    view.show_run(
        RunHistory.from_events("r1", make_run_events()), live=False, memory=("1.2 GB", "")
    )
    assert view.percent.text() == "100%"
    assert view.step.text() == "Step 10 / 10"
    assert view.eta.text() == "Took 1 min"
    assert view.banner.text().endswith("Training finished.")
    assert not view.cancel.isVisibleTo(view) and view.new_run.isVisibleTo(view)
    assert len(view.chart.train.getData()[0]) == 2
    assert len(view.chart.validation.getData()[0]) == 2


def test_training_view_live_and_failed(qtbot: QtBot, make_run_events: Any) -> None:
    view = TrainingView()
    qtbot.addWidget(view)
    history = RunHistory.from_events("r1", make_run_events()[:3])
    view.show_run(history, live=True, memory=("—", ""))
    assert view.percent.text() == "50%"
    assert view.cancel.isVisibleTo(view)
    history.add(
        TrainingFailed(
            actor="u_1",
            assistant_id="a",
            run_id="r1",
            payload=TrainingFailedPayload(error_code="training.out_of_memory"),
        )
    )
    view.refresh()
    assert "The device ran out of memory" in view.banner.text()
    assert not view.cancel.isVisibleTo(view)


# --- runs from the main window ----------------------------------------------------------


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, ready_draft: RunDraft) -> Iterator[MainWindow]:
    project = Project.init(tmp_path / "proj", name="test", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Support", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id == "support", timeout=10_000)
    for name, value in vars(ready_draft).items():
        setattr(window.draft, name, value)
    window.draft.device = "cpu"
    window.draft.method = "lora"
    window.draft.batch_size = 4
    window.draft.max_length = 64
    window.draft.lora_r = 4
    yield window
    window.stop_jobs(timeout_seconds=30)


@pytest.mark.slow
def test_run_started_from_studio_finishes_and_is_listed(qtbot: QtBot, window: MainWindow) -> None:
    window.draft.num_epochs = 1  # 12 rows, batch 4: 3 steps
    window.start_run()
    assert window.active is not None
    assert window.current_step() == "training"
    history = window.active.history
    qtbot.waitUntil(lambda: window.active is None, timeout=300_000)

    assert history.state == "finished", window.statusBar().currentMessage()
    assert history.total_steps == 3
    qtbot.waitUntil(lambda: window.overview.runs.rowCount() == 1, timeout=10_000)
    assert window.training_step.view.banner.text().endswith("Training finished.")
    # The run ended while Studio was not the active window: a desktop notification.
    assert any("finished" in n.title for n in window.notifier.sent)
    # The home page shows it as the latest run, with what to do next.
    card = window.overview.latest_run
    qtbot.waitUntil(lambda: card.summary is not None, timeout=10_000)
    assert card.summary is not None and card.summary.run_id == history.run_id
    assert not card.try_it.isHidden() and not card.evaluate.isHidden()

    # Reopening it from the overview rebuilds the same history from the event log.
    window.open_run(history.run_id)
    qtbot.waitUntil(lambda: window.training_step.view.history is not history, timeout=10_000)
    reopened = window.training_step.view.history
    assert reopened is not None and reopened.state == "finished"
    assert reopened.dataset is not None and reopened.dataset.num_rows == 12


@pytest.mark.slow
def test_closing_studio_cancels_the_run(qtbot: QtBot, window: MainWindow) -> None:
    window.draft.num_epochs = 50
    window.start_run()
    assert window.active is not None
    history = window.active.history
    qtbot.waitUntil(lambda: history.progress is not None, timeout=300_000)
    window.stop_active_run(timeout_seconds=60)
    assert window.active is None
    assert history.state == "cancelled"


# --- other dataset sources -----------------------------------------------------------------


def test_dataset_step_reads_csv_and_reports_mapped_columns(qtbot: QtBot, tmp_path: Path) -> None:
    path = tmp_path / "qa.csv"
    path.write_text(
        "question,answer\n" + "".join(f"Soru {i}?,Cevap {i}.\n" for i in range(30)),
        encoding="utf-8",
    )
    draft = RunDraft()
    step = DatasetStep(draft)
    qtbot.addWidget(step)
    with qtbot.waitSignal(step.changed, timeout=10_000):
        step.load(path)
    assert step.rows.value.text() == "30"
    assert "Columns were mapped" in step.split.detail.text()
    assert "question → instruction" in step.split.detail.text()
    assert draft.preview is not None and draft.preview.format == "instruction"


def test_hub_dataset_dialog_validates_the_reference(qtbot: QtBot) -> None:
    from tunehive.studio.wizard import HubDatasetDialog

    dialog = HubDatasetDialog()
    qtbot.addWidget(dialog)
    dialog.repo.setText("org/bakim-qa")
    dialog.split.setText("train[:10%]")  # slicing syntax is not a split name
    dialog.submit()
    assert dialog.ref is None and dialog.error.isVisibleTo(dialog)
    dialog.split.setText("validation")
    dialog.config.setText("tr")
    with qtbot.waitSignal(dialog.accepted):
        dialog.submit()
    assert dialog.ref is not None
    assert (dialog.ref.source, dialog.ref.ref, dialog.ref.split, dialog.ref.config) == (
        "hf",
        "org/bakim-qa",
        "validation",
        "tr",
    )


def test_fetching_from_the_hub_previews_the_local_copy(
    qtbot: QtBot, window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from datasets import Dataset

    from tunehive.core.datasets import sources
    from tunehive.core.datasets.sources import DatasetRef
    from tunehive.studio import main_window

    def fake_fetch(ref: DatasetRef, data_dir: Path) -> Path:
        return sources.fetch_dataset(
            ref,
            data_dir,
            loader=lambda _ref: Dataset.from_list(
                [{"prompt": f"Soru {i}?", "response": f"Cevap {i}."} for i in range(25)]
            ),
            info=lambda _repo, _rev: ("abc123", "cc-by-4.0"),
        )

    monkeypatch.setattr(main_window, "fetch_dataset", fake_fetch)
    step = window.dataset_step
    with qtbot.waitSignal(step.changed, timeout=10_000):
        step.fetch_requested.emit(DatasetRef(source="hf", ref="org/bakim-qa"))
    assert step.rows.value.text() == "25"
    assert step.format.detail.text() == "From Hugging Face: org/bakim-qa (train), license cc-by-4.0"
    assert window.draft.dataset_path is not None
    assert window.draft.dataset_path.parent.name == "data"
    assert step.from_hub.isEnabled()
