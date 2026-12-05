"""Studio M3: evaluating runs and creating versions."""

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.advice.data import eval_set_advice
from tunehive.core.assistants.project import Project, RunSummary
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.report import (
    EvalReport,
    ItemResult,
    VariantResult,
    compare,
    summarize,
)
from tunehive.core.identity import LocalIdentity
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.training.record import BaseModelRecord
from tunehive.core.training.runner import run_training
from tunehive.studio.data import DOCUMENTS_ONLY, EvaluationDetails, load_evaluation
from tunehive.studio.evaluation import EvaluationPage
from tunehive.studio.i18n import install_language
from tunehive.studio.main_window import MainWindow

IDENTITY = LocalIdentity(user_id="u_test", display_name="Test User")


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def _result(answer: str, score: float, passed: bool | None) -> VariantResult:
    return VariantResult(answer=answer, score=score, passed=passed)


def make_report(previous: str | None = "v1", overlap: int = 0) -> EvalReport:
    before = "previous" if previous else "base"
    rows = [
        ("q1", "exact", _result("12", 1, True), _result("13", 0, False)),  # regressed
        ("q2", "json", _result("nope", 0, False), _result("{}", 1, True)),  # improved
        ("q3", "rouge_l", _result("ten bar", 0.5, None), _result("10 bar max", 0.52, None)),
    ]
    items = []
    for item_id, check, old, new in rows:
        results = {"base": old, "candidate": new}
        if previous:
            results["previous"] = old
        items.append(
            ItemResult(
                item_id=item_id,
                check=check,
                prompt=f"Question {item_id}?",
                reference="10 bar" if check == "rouge_l" else "",
                results=results,
                change=compare(check, new, results[before]),
            )
        )
    return EvalReport(
        assistant_id="support",
        run_id="r2",
        created_at=datetime.now(UTC),
        eval_set_name="evals",
        eval_set_hash="sha256:x",
        generation=GenerationSettings(),
        semantic_model=None,
        semantic_model_revision=None,
        previous_version_id=previous,
        training_overlap=overlap,
        items=items,
        summary=summarize(items, "previous" if previous else "base"),
    )


def cell(page: EvaluationPage, row: int, column: int) -> str:
    item = page.table.item(row, column)
    assert item is not None
    return item.text()


def finished_run(run_id: str) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        status="finished",
        base_model="tiny",
        method="lora",
        started_at=datetime.now(UTC),
        completed_steps=2,
        total_steps=2,
        final_loss=1.5,
    )


def test_page_lists_only_finished_runs(qtbot: QtBot) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    assert page.no_runs.isVisibleTo(page) and not page.setup.isVisibleTo(page)

    failed = finished_run("bbbbbb").model_copy(update={"status": "failed"})
    with qtbot.waitSignal(page.run_selected) as selected:
        page.set_runs([finished_run("aaaaaa"), failed], [])
    assert selected.args == ["aaaaaa"]
    assert page.runs.count() == 1
    assert "base model" in page.compare_note.text()
    assert not page.evaluate.isEnabled()  # no eval set yet


def test_page_checks_the_eval_set(qtbot: QtBot, tmp_path: Path) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    page.set_runs([finished_run("aaaaaa")], [])

    good = tmp_path / "evals.jsonl"
    rows = [
        {"prompt": "a", "reference": "b", "check": "exact"},
        {"prompt": "c", "reference": "d", "check": "rouge_l"},
        {"prompt": "e", "reference": "f", "check": "rouge_l"},
    ]
    good.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    page.set_eval_set(good)
    qtbot.waitUntil(lambda: page.eval_set is not None, timeout=10_000)
    assert page.eval_info.text() == "3 questions · ROUGE-L 2, Exact 1"
    assert page.evaluate.isEnabled()

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"prompt": "a", "check": "exact"}\n', encoding="utf-8")
    page.set_eval_set(bad)
    qtbot.waitUntil(lambda: page.eval_info.objectName() == "ErrorText", timeout=10_000)
    assert "1 row" in page.eval_info.text() or "row 1" in page.eval_info.text()
    assert not page.evaluate.isEnabled()


def test_page_shows_a_report_question_by_question(qtbot: QtBot) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    page.set_runs([finished_run("r2")], [])
    details = EvaluationDetails(
        run_id="r2",
        report=make_report(overlap=1),
        version_id=None,
        latest_version_id="v1",
        next_version_id="v2",
        advice=eval_set_advice(3),
    )
    page.show_details(details)

    assert page.results.isVisibleTo(page)
    assert (page.improved.value.text(), page.regressed.value.text()) == ("1", "1")
    assert page.unchanged.value.text() == "1"
    assert page.pass_rate.value.text() == "50% → 50%"
    assert page.scores.value.text() == "ROUGE-L 0.50 → 0.52"
    banners = " ".join(
        w.text()
        for i in range(page.banner_layout.count())
        if (item := page.banner_layout.itemAt(i)) is not None
        and (w := item.widget()) is not None
        and hasattr(w, "text")
    )
    assert "also appear in the training data" in banners
    assert "With 3 questions, each one is worth 33.3% of the pass rate" in banners

    # Regressions come first; the first question is selected and compared.
    assert cell(page, 0, 0) == "q1"
    assert cell(page, 0, 4) == "pass" and cell(page, 0, 5) == "fail"
    assert page.answers["previous"].title.text() == "v1"
    assert page.answers["candidate"].answer.text() == "13"
    assert "Failed" in page.answers["candidate"].result.text()

    page.filter.setCurrentIndex(page.filter.findData("improved"))
    assert page.table.rowCount() == 1 and cell(page, 0, 0) == "q2"

    assert page.create_version.text() == "Create version v2"
    assert page.create_version.isEnabled()
    assert page.version_note.text().startswith("1 questions regressed")


def test_outdated_and_versioned_reports_cannot_become_versions(qtbot: QtBot) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    page.set_runs([finished_run("r2")], [])
    outdated = EvaluationDetails(
        run_id="r2",
        report=make_report(previous=None),
        version_id=None,
        latest_version_id="v1",
        next_version_id="v2",
    )
    assert outdated.outdated
    page.show_details(outdated)
    assert not page.create_version.isEnabled()
    assert page.version_note.text() == "Evaluate again to compare with the latest version."
    assert page.evaluate.text() == "Evaluate again"

    versioned = EvaluationDetails(
        run_id="r2",
        report=make_report(),
        version_id="v2",
        latest_version_id="v2",
        next_version_id="v3",
    )
    page.show_details(versioned)
    assert not versioned.outdated
    assert not page.create_version.isVisibleTo(page)


# --- from the main window ----------------------------------------------------------------


@pytest.mark.slow
def test_evaluate_and_version_a_run_from_studio(
    qtbot: QtBot,
    tmp_path: Path,
    tiny_model_dir: Path,
    instructions_jsonl: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = Project.init(tmp_path / "proj", name="test", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Support", actor=IDENTITY.user_id, sink=log.record)
        config = project.prepare_run(
            {
                "model": {"source": "local", "ref": str(tiny_model_dir)},
                "dataset_path": str(instructions_jsonl),
                "device": "cpu",
                "method": "lora",
                "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
                "max_steps": 2,
                "batch_size": 4,
                "max_length": 64,
                "run_id": "r1",
            },
            assistant_id="support",
            actor=IDENTITY.user_id,
            recipe_dir=Path("."),
        )
        run_training(config, log.record)
    evals = tmp_path / "evals.jsonl"
    rows = [
        {"prompt": "What does the red warning light mean?", "reference": "x", "check": "rouge_l"},
        {"prompt": "Give the reading as JSON", "check": "json"},
    ]
    evals.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    page = window.evaluation_page
    try:
        window.open_project(project.root)
        qtbot.waitUntil(lambda: page.current_run_id() == "r1", timeout=10_000)
        page.set_eval_set(evals)
        qtbot.waitUntil(page.evaluate.isEnabled, timeout=10_000)
        window.open_evaluation("r1")

        page.evaluate.click()
        assert window.evaluation is not None and page.busy
        qtbot.waitUntil(lambda: window.evaluation is None, timeout=300_000)
        assert "Evaluation finished." in page.status.text(), page.status.text()
        qtbot.waitUntil(lambda: page.results.isVisibleTo(page), timeout=10_000)
        assert page.details is not None and page.details.can_create_version
        assert settings.value("last_eval_set") == str(evals)

        questions: list[str] = []

        def confirm(_title: str, question: str) -> bool:
            questions.append(question)
            return True

        monkeypatch.setattr(window, "confirm", confirm)
        page.create_version.click()
        qtbot.waitUntil(
            lambda: page.details is not None and page.details.version_id == "v1", timeout=10_000
        )
        assert questions and questions[0].startswith("Create v1 from run #r1?")
        assert not page.create_version.isVisibleTo(page)
        qtbot.waitUntil(lambda: window.overview.versions.rowCount() == 1, timeout=10_000)
    finally:
        window.stop_jobs(timeout_seconds=30)


# --- documents only: a base model without training -----------------------------------------


def documents_report() -> EvalReport:
    report = make_report(previous=None)
    return report.model_copy(
        update={
            "run_id": None,
            "knowledge_version_id": "sha256:kn",
            "base_model": BaseModelRecord(
                model_id="Qwen/Qwen2.5-1.5B-Instruct", source="hf", revision="abc", license=None
            ),
        }
    )


def test_documents_only_is_offered_when_the_assistant_has_documents(
    qtbot: QtBot, tmp_path: Path
) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    page.set_runs([], [], has_documents=False)
    assert page.no_runs.isVisibleTo(page)

    with qtbot.waitSignal(page.run_selected) as selected:
        page.set_runs([], [], has_documents=True)
    assert selected.args == [DOCUMENTS_ONLY]
    assert page.setup.isVisibleTo(page)
    assert not page.no_runs.isVisibleTo(page)
    assert page.base_model.isVisibleTo(page)
    assert "No training needed" in page.compare_note.text()

    evals = tmp_path / "evals.jsonl"
    evals.write_text('{"prompt": "a", "reference": "b", "check": "exact"}\n', encoding="utf-8")
    page.set_eval_set(evals)
    qtbot.waitUntil(lambda: page.eval_set is not None, timeout=10_000)
    assert not page.evaluate.isEnabled()  # no base model yet
    page.base_model.setText("Qwen/Qwen2.5-1.5B-Instruct")
    assert page.evaluate.isEnabled()
    with qtbot.waitSignal(page.evaluate_documents_requested) as requested:
        page.evaluate.click()
    assert requested.args == ["Qwen/Qwen2.5-1.5B-Instruct", evals]

    # With runs too, a run is selected first and the base model field goes away.
    page.set_runs([finished_run("r1")], [], has_documents=True)
    page.select_run("r1")
    assert page.runs.count() == 2
    assert not page.base_model.isVisibleTo(page)


def test_a_documents_only_report_compares_with_and_without_documents(qtbot: QtBot) -> None:
    page = EvaluationPage()
    qtbot.addWidget(page)
    page.set_runs([], [], has_documents=True)
    details = EvaluationDetails(
        run_id=DOCUMENTS_ONLY,
        report=documents_report(),
        version_id=None,
        latest_version_id=None,
        next_version_id="v1",
    )
    assert details.documents_only
    assert details.can_create_version
    page.show_details(details)
    assert page.answers["base"].title.text() == "Without the documents"
    assert page.answers["candidate"].title.text() == "With the documents"
    banners = " ".join(
        w.text()
        for i in range(page.banner_layout.count())
        if (item := page.banner_layout.itemAt(i)) is not None
        and (w := item.widget()) is not None
        and hasattr(w, "text")
    )
    assert "Base model Qwen/Qwen2.5-1.5B-Instruct, no training" in banners
    assert "the base model without the documents" in banners
    assert page.create_version.isEnabled()

    changed = EvaluationDetails(
        run_id=DOCUMENTS_ONLY,
        report=documents_report(),
        version_id=None,
        latest_version_id=None,
        next_version_id="v1",
        knowledge_changed=True,
    )
    assert changed.outdated
    page.show_details(changed)
    assert not page.create_version.isEnabled()
    assert page.version_note.text() == "Evaluate again with the current documents."


def test_load_documents_evaluation_finds_its_version(tmp_path: Path) -> None:
    from tunehive.core.assistants.versions import create_documents_version, documents_eval_dir
    from tunehive.core.evaluation.run import REPORT_FILE
    from tunehive.core.fileio import write_model_json
    from tunehive.studio.data import load_assistant, load_documents_evaluation

    project = Project.init(tmp_path / "proj", name="test", actor=IDENTITY.user_id)
    project.create_assistant("Support", actor=IDENTITY.user_id, sink=lambda e: None)
    assert load_documents_evaluation(project, "support").report is None
    assert not load_assistant(project, "support").has_documents

    base = index_manual(project, tmp_path)
    info = base.index_info()
    assert info is not None
    report = documents_report().model_copy(
        update={"assistant_id": "support", "knowledge_version_id": info.knowledge_version_id}
    )
    write_model_json(documents_eval_dir(project, "support") / REPORT_FILE, report)
    details = load_documents_evaluation(project, "support")
    assert (details.run_id, details.version_id, details.next_version_id) == (
        DOCUMENTS_ONLY,
        None,
        "v1",
    )
    assert details.can_create_version
    assert load_assistant(project, "support").has_documents

    create_documents_version(project, "support", actor=IDENTITY.user_id, sink=lambda e: None)
    assert load_documents_evaluation(project, "support").version_id == "v1"

    more = tmp_path / "more.txt"
    more.write_text("The fan belt is checked weekly.", encoding="utf-8")
    base.add(more, IDENTITY.user_id)
    base.build_index(words, "test/words", "r1")
    evaluation = load_evaluation(project, "support", DOCUMENTS_ONLY)
    assert evaluation.knowledge_changed
    assert evaluation.version_id == "v1"


def words(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for value in texts:
        vector = [0.0] * 32
        for word in re.findall(r"\w+", value.casefold()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
        vectors.append(vector)
    return vectors


def index_manual(project: Project, tmp_path: Path) -> KnowledgeBase:
    manual = tmp_path / "manual.txt"
    manual.write_text("The safety valve opens at 10 bar.", encoding="utf-8")
    base = KnowledgeBase(knowledge_folder(project.assistant_dir("support")))
    base.add(manual, IDENTITY.user_id)
    base.build_index(words, "test/words", "r1")
    return base


def test_version_the_documents_only_assistant_from_studio(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tunehive.core.assistants.versions import documents_eval_dir, get_version
    from tunehive.core.evaluation.run import REPORT_FILE
    from tunehive.core.fileio import write_model_json

    project = Project.init(tmp_path / "proj", name="test", actor=IDENTITY.user_id)
    with project.event_log() as log:
        project.create_assistant("Support", actor=IDENTITY.user_id, sink=log.record)
    info = index_manual(project, tmp_path).index_info()
    assert info is not None
    report = documents_report().model_copy(
        update={"assistant_id": "support", "knowledge_version_id": info.knowledge_version_id}
    )
    write_model_json(documents_eval_dir(project, "support") / REPORT_FILE, report)

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    window = MainWindow(IDENTITY, settings, detect_hardware=False)
    qtbot.addWidget(window)
    page = window.evaluation_page
    try:
        window.open_project(project.root)
        qtbot.waitUntil(lambda: page.current_run_id() == DOCUMENTS_ONLY, timeout=10_000)
        qtbot.waitUntil(
            lambda: page.details is not None and page.details.can_create_version, timeout=10_000
        )
        questions: list[str] = []

        def confirm(_title: str, question: str) -> bool:
            questions.append(question)
            return True

        monkeypatch.setattr(window, "confirm", confirm)
        page.create_version.click()
        qtbot.waitUntil(
            lambda: page.details is not None and page.details.version_id == "v1", timeout=10_000
        )
        assert questions[0].startswith("Create v1 without training?")
        assert "Qwen/Qwen2.5-1.5B-Instruct" in questions[0]
        version = get_version(project, "support", "v1")
        assert (version.kind, version.run_id) == ("documents", None)
        qtbot.waitUntil(lambda: window.overview.versions.rowCount() == 1, timeout=10_000)
        run_cell = window.overview.versions.item(0, 2)
        assert run_cell is not None
        assert run_cell.text() == "Documents only"
        assert window.overview.base_model.detail.text() == "Documents only"
        assert window.export_page.version.count() == 0  # nothing to export without an adapter
    finally:
        window.stop_jobs(timeout_seconds=30)
