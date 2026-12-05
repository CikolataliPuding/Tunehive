"""Studio shows the rule-based advisors' notes where the user decides."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QPushButton
from pytestqt.qtbot import QtBot

from tunehive.core.advice import Advice, AdviceAction
from tunehive.core.datasets.preview import preview_dataset
from tunehive.core.models.catalog import inspect_model
from tunehive.core.models.sources import ModelRef
from tunehive.core.synthetic.questions import QuestionSettings
from tunehive.core.synthetic.run import GenerationRecord
from tunehive.core.training.history import RunHistory
from tunehive.core.training.record import BaseModelRecord
from tunehive.protocol.events import TrainingStartedPayload
from tunehive.studio.advice import AdviceList, advice_message
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.questions import QuestionsPage, QuestionsSnapshot
from tunehive.studio.wizard import TrainingSetup, TrainingView

TRAIN = [(step, 2.0 - step / 100) for step in range(10, 101, 10)]
RISING = [(20, 1.5), (40, 1.2), (60, 1.3), (80, 1.4), (100, 1.5)]


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield
    install_language(qapp, "en")


@pytest.fixture
def draft(instructions_jsonl: Path, tiny_model_dir: Path) -> RunDraft:
    ref = ModelRef(source="local", ref=str(tiny_model_dir))
    return RunDraft(
        dataset_path=instructions_jsonl,
        preview=preview_dataset(instructions_jsonl),
        model_ref=ref,
        model=inspect_model(ref),
    )


def buttons(widget: AdviceList) -> list[str]:
    return [b.text() for b in widget.findChildren(QPushButton)]


def overfitting_history(state: str) -> RunHistory:
    history = RunHistory("r1")
    history.train_loss, history.validation_loss = TRAIN, RISING
    history.started = TrainingStartedPayload(
        base_model_id="m/x",
        method="qlora",
        dataset_version_id="v",
        total_steps=100,
        hyperparameters={"num_epochs": 5.0},
    )
    history.state = "finished" if state == "finished" else "running"
    return history


# --- the draft ------------------------------------------------------------------------


def test_draft_advice_and_actions(draft: RunDraft) -> None:
    assert draft.advice(None) == []
    draft.num_epochs = 8.0  # 12 examples, each seen 8 times
    advice = draft.advice(None)
    assert [a.key for a in advice] == ["advice.few_rows_many_epochs"]
    draft.apply(advice[0].actions[0])
    assert draft.num_epochs == 3.0


def test_draft_applies_every_kind_of_action() -> None:
    draft = RunDraft(method="lora", gradient_checkpointing=False)
    for action in (
        AdviceAction(kind="set_method", value="qlora"),
        AdviceAction(kind="set_learning_rate", value=1e-4),
        AdviceAction(kind="set_lora_rank", value=8),
        AdviceAction(kind="set_batch_size", value=2),
        AdviceAction(kind="set_max_length", value=256),
        AdviceAction(kind="enable_checkpointing"),
    ):
        draft.apply(action)
    settings = (draft.method, draft.learning_rate, draft.lora_r, draft.batch_size)
    assert settings == ("qlora", 1e-4, 8, 2)
    assert (draft.max_length, draft.gradient_checkpointing) == (256, True)


def test_early_stopping_needs_validation_data(draft: RunDraft) -> None:
    draft.advanced = draft.advanced.model_copy(update={"early_stopping_patience": 3})
    assert not draft.plan().early_stopping  # 12 examples: no validation split


# --- the settings step ----------------------------------------------------------------


def test_settings_step_shows_advice_and_applies_its_change(qtbot: QtBot, draft: RunDraft) -> None:
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    assert setup.advice.isHidden()
    setup.epochs.setValue(8.0)
    assert not setup.advice.isHidden()
    assert buttons(setup.advice) == ["Use 3 epochs"]
    setup.advice.findChildren(QPushButton)[0].click()
    assert (draft.num_epochs, setup.epochs.value()) == (3.0, 3.0)
    assert setup.advice.isHidden()


def test_advice_without_actions_has_no_buttons(qtbot: QtBot) -> None:
    widget = AdviceList()
    qtbot.addWidget(widget)
    advice = Advice(
        key="advice.learning_rate_high",
        params={"learning_rate": 0.005, "suggested": 0.0002},
        actions=[AdviceAction(kind="set_learning_rate", value=0.0002)],
    )
    widget.set_advice([advice], actions=False)
    assert buttons(widget) == []
    widget.set_advice([advice])
    assert buttons(widget) == ["Use learning rate 0.0002"]


# --- the training view ----------------------------------------------------------------


def test_finished_run_offers_a_shorter_rerun(qtbot: QtBot) -> None:
    view = TrainingView()
    qtbot.addWidget(view)
    view.show_run(overfitting_history("finished"), live=False, memory=("—", ""))
    assert not view.advice.isHidden()
    assert buttons(view.advice) == ["Run again with 2 epochs"]
    with qtbot.waitSignal(view.rerun_requested) as signal:
        view.advice.findChildren(QPushButton)[0].click()
    assert signal.args == ["r1", 2.0]


def test_live_run_shows_the_advice_without_a_rerun_button(qtbot: QtBot) -> None:
    view = TrainingView()
    qtbot.addWidget(view)
    view.show_run(overfitting_history("running"), live=True, memory=("—", ""))
    assert "Validation loss has risen for 3 validation passes" in advice_text(view.advice)
    assert buttons(view.advice) == []


def advice_text(widget: AdviceList) -> str:
    return " ".join(advice_message(a) for a in widget.shown[0])


# --- the questions page ---------------------------------------------------------------


def test_questions_page_suggests_a_larger_model(qtbot: QtBot) -> None:
    now = datetime(2026, 12, 5, tzinfo=UTC)
    record = GenerationRecord(
        generation_id="q1",
        assistant_id="lab",
        status="finished",
        created_at=now,
        finished_at=now,
        created_by="u_test",
        model=BaseModelRecord(model_id="test/small", source="hf", revision="r", license="mit"),
        prompt_id="qa-v2",
        settings=QuestionSettings(),
        document_hashes=["a"],
        passages_available=10,
        passages_asked=10,
        unreadable_replies=2,
        generated=20,
        kept={"train": 6},
        rejected={"not_in_passage": 14},
    )
    page = QuestionsPage()
    qtbot.addWidget(page)
    page.set_snapshot(QuestionsSnapshot(documents=1, generations=[record], generation_id="q1"))
    assert "kept out 73% of what test/small wrote" in advice_text(page.advice)


# --- translation ----------------------------------------------------------------------


def test_advice_is_translated_with_local_numbers(qapp: QApplication) -> None:
    install_language(qapp, "tr")
    advice = Advice(key="advice.small_eval_set", params={"count": 20, "points": 5.5})
    message = advice_message(advice)
    assert "20" in message
    assert "5,5" in message
    assert "questions" not in message
