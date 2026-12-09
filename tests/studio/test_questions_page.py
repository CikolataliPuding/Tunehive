"""The questions step: write pairs from the documents, review them, use the approved ones.

The job is replaced by an in-process stand-in that runs the real generation code with
a stand-in model, so nothing is downloaded or loaded.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.identity import LocalIdentity
from tunehive.core.jobs.child import JobResult
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.models.sources import ModelRef, ResolvedModel
from tunehive.core.synthetic.process import PROGRESS_PREFIX, QuestionJob
from tunehive.core.synthetic.run import generate_questions
from tunehive.protocol.events import Event
from tunehive.studio import main_window as main_window_module
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_local", display_name="Ayşe")
PASSAGE = (
    "Deney 4'te kuru piknometrenin kütlesi 24,16 g olarak ölçüldü. Su ile dolu "
    "piknometrenin kütlesi 49,32 g idi ve sıcaklık 22 °C olarak kaydedildi. Ölçümler "
    "üç kez tekrarlandı ve ortalama değer rapora yazıldı."
)


@contextmanager
def stand_in_model(
    resolved: ResolvedModel,
    device: str,
    settings: GenerationSettings,
    cancel_requested: Callable[[], bool],
) -> Iterator[Callable[[Sequence[EvalItem]], list[str]]]:
    def ask(items: Sequence[EvalItem]) -> list[str]:
        return [
            json.dumps(
                [
                    {
                        "question": f"Soru {item.id[:6]}: kuru piknometre kaç gram?",
                        "answer": "24,16 g",
                    },
                    {"question": f"Soru {item.id[:6]}: bu deneyin amacı ne?", "answer": "Ölçmek."},
                ],
                ensure_ascii=False,
            )
            for item in items
        ]

    yield ask


class InProcessJob:
    """Runs the generation right away, on the calling thread, like the worker would."""

    def __init__(
        self,
        job: QuestionJob,
        on_event: Callable[[Event], None],
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.job = job
        self.job_dir = job.folder(Project.open(job.project_root))
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.on_event, self.on_log = on_event, on_log or (lambda line: None)
        self.running = False

    def start(self) -> None:
        model = ResolvedModel(
            source="hf", load_from="test/m", model_id="test/m", revision="r", license="mit"
        )
        assert self.job.model == ModelRef(source="hf", ref="test/m")
        generate_questions(
            Project.open(self.job.project_root),
            self.job.assistant_id,
            model,
            actor=self.job.actor,
            sink=self.on_event,
            settings=self.job.settings,
            generation_id=self.job.generation_id,
            load_model=stand_in_model,
            progress=lambda *p: self.on_log(PROGRESS_PREFIX + " ".join(map(str, p))),
        )

    def wait(self, timeout: float | None = None) -> JobResult:
        return JobResult(status="finished")

    def cancel(self, grace_seconds: float = 30.0) -> None:
        pass

    def kill(self) -> None:
        pass


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> None:
    install_language(qapp, "en")


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    monkeypatch.setattr(main_window_module, "QuestionProcess", InProcessJob)
    project = Project.init(tmp_path / "proj", name="Lab", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Lab asistanı", actor=IDENTITY.user_id, sink=log.record)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    window.confirm = lambda title, question: True  # type: ignore[method-assign]
    window.open_project(project.root)
    qtbot.waitUntil(lambda: window.assistant_id is not None, timeout=10_000)
    return window


def add_reports(window: MainWindow, tmp_path: Path) -> None:
    assert window.project is not None
    assert window.assistant_id is not None
    base = KnowledgeBase(knowledge_folder(window.project.assistant_dir(window.assistant_id)))
    for n in range(8):
        path = tmp_path / f"rapor{n}.txt"
        notes = " ".join(f"not{n}x{j}" for j in range(40))
        path.write_text(f"EXPERIMENT NUMBER: {n}\n\n{PASSAGE} {notes}", encoding="utf-8")
        base.add(path, IDENTITY.user_id)


def test_write_review_and_use_questions(qtbot: QtBot, window: MainWindow, tmp_path: Path) -> None:
    page = window.questions_page
    window.show_step("questions")
    qtbot.waitUntil(lambda: page.snapshot.documents == 0 and not page.empty.isHidden())

    add_reports(window, tmp_path)
    window.show_step("questions")
    qtbot.waitUntil(lambda: page.snapshot.documents == 8, timeout=10_000)
    assert page.generate.isEnabled()
    assert page.review_card.isHidden()

    page.model.setText("test/m")
    page.count.setValue(4)
    page.generate.click()
    qtbot.waitUntil(lambda: bool(page.snapshot.candidates), timeout=10_000)
    assert "Review the questions" in page.status.text()
    assert window.settings.value("questions/model") == "test/m"
    candidates = page.snapshot.candidates
    kept = [c for c in candidates if c.rejected is None]
    assert len(kept) >= 4
    assert any(c.rejected == "needs_context" for c in candidates)
    assert page.table.rowCount() == len(kept)  # what the checks kept out is hidden...
    page.show_kept_out.setChecked(True)
    assert page.table.rowCount() == len(candidates)  # ...until asked for
    reason = page.table.item(1, 0)
    assert reason is not None
    assert reason.text() == "Kept out: unclear without its passage"
    page.show_kept_out.setChecked(False)
    assert not page.export.isEnabled()  # nothing approved yet

    train = next(c for c in kept if c.split == "train")
    evaluation = next((c for c in kept if c.split == "eval"), None)
    page.review_requested.emit([c.id for c in kept], "approved")
    qtbot.waitUntil(lambda: page.export.isEnabled(), timeout=10_000)
    page.review_requested.emit([kept[-1].id], "rejected")
    qtbot.waitUntil(
        lambda: any(c.review == "rejected" for c in page.snapshot.candidates), timeout=10_000
    )
    assert page.counts.text().startswith(f"{len(kept) - 1} approved, 1 rejected")

    row = next(
        r
        for r in range(page.table.rowCount())
        if page.table.item(r, 2).text() == train.question  # type: ignore[union-attr]
    )
    page.table.selectRow(row)
    assert page.question.text() == train.question
    assert page.save_edit.isEnabled()
    page.question.setText("Deney 4'te kuru piknometre kaç gramdı?")
    page.save_edit.click()
    qtbot.waitUntil(lambda: not page.original.isHidden(), timeout=10_000)
    assert page.original.text().startswith(f"The model wrote: {train.question}")

    page.export.click()
    assert not page.export.isEnabled()  # working on it, and it says so beside the button
    assert page.export_status.text() == "Saving the approved pairs…"
    qtbot.waitUntil(lambda: "Saved" in page.export_status.text(), timeout=10_000)
    assert page.export.isEnabled()
    assert page.open_dataset.isVisibleTo(page)
    page.open_dataset.click()
    assert window.current_step() == "dataset"
    assert window.project is not None
    data = window.project.root / "data"
    train_file = next(data.glob("*-train.jsonl"))
    assert {"instruction": "Deney 4'te kuru piknometre kaç gramdı?", "output": "24,16 g"} in (
        read_jsonl(train_file)
    )
    assert window.dataset_step.last_path == train_file
    if evaluation is not None and evaluation.id != kept[-1].id:
        assert window.evaluation_page.eval_set_path == next(data.glob("*-eval.jsonl"))
        qtbot.waitUntil(lambda: window.evaluation_page.eval_set is not None, timeout=10_000)


def test_one_job_at_a_time(qtbot: QtBot, window: MainWindow, tmp_path: Path) -> None:
    add_reports(window, tmp_path)
    page = window.questions_page
    window.show_step("questions")
    qtbot.waitUntil(lambda: page.snapshot.documents == 8, timeout=10_000)
    window.exporting = object()  # type: ignore[assignment]
    page.generate.click()
    assert "export is running" in page.status.text()
    window.exporting = None
