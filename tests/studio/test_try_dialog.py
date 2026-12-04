"""The "Try it" window."""

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel
from pytestqt.qtbot import QtBot

from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.trying import TriedAnswer, TryJob, TryResult
from tunehive.studio import try_dialog
from tunehive.studio.i18n import install_language
from tunehive.studio.try_dialog import TryDialog


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


class FakeProcess:
    jobs: ClassVar[list[TryJob]] = []

    def __init__(self, job: TryJob) -> None:
        self.job = job
        FakeProcess.jobs.append(job)

    def run(self) -> TryResult:
        return TryResult(
            run_id="run-a",
            answers=[
                TriedAnswer(question=q, base="<b>base</b>", trained=f"trained: {q}")
                for q in self.job.questions
            ],
            settings=self.job.settings,
        )

    def cancel(self) -> None:
        return None


def test_questions_are_one_per_line(qtbot: QtBot, tmp_path: Path) -> None:
    dialog = TryDialog(tmp_path, "run-a")
    qtbot.addWidget(dialog)
    dialog.questions.setPlainText("first?\n\n  second?  \n")
    assert dialog.asked() == ["first?", "second?"]
    dialog.questions.setPlainText("   ")
    dialog.start()
    assert "at least one question" in dialog.status.text()


def test_answers_are_shown_side_by_side_as_plain_text(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(try_dialog, "TryProcess", FakeProcess)
    dialog = TryDialog(tmp_path, "run-a")
    qtbot.addWidget(dialog)
    dialog.questions.setPlainText("What does <i>this</i> mean?")
    dialog.max_new_tokens.setValue(128)
    dialog.start()
    qtbot.waitUntil(lambda: dialog.generate.isEnabled(), timeout=10_000)
    assert FakeProcess.jobs[-1].settings == GenerationSettings(max_new_tokens=128)
    assert FakeProcess.jobs[-1].run_dir == tmp_path
    labels = [w for w in dialog.results.findChildren(QLabel)]
    texts = {w.text() for w in labels}
    assert "<b>base</b>" in texts  # shown as typed, not as bold HTML
    assert "trained: What does <i>this</i> mean?" in texts
    assert all(
        w.textFormat() == Qt.TextFormat.PlainText
        for w in labels
        if w.text() in ("<b>base</b>", "What does <i>this</i> mean?")
    )
    assert "Answered in" in dialog.status.text()
