"""Reviewing generated pairs and turning the approved ones into a dataset and eval set."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import run_check
from tunehive.core.evaluation.evalset import EvalItem, load_eval_set
from tunehive.core.synthetic.questions import Candidate, QuestionSettings
from tunehive.core.synthetic.review import (
    edit_pair,
    eval_row,
    export_approved,
    load_generation,
    set_review,
)
from tunehive.core.synthetic.run import (
    CANDIDATES_FILE,
    RECORD_FILE,
    GenerationRecord,
    questions_dir,
)
from tunehive.core.training.record import BaseModelRecord

ACTOR = "u_test"


def pair(n: int, split: str, question: str, answer: str, **extra: object) -> Candidate:
    return Candidate.model_validate(
        {
            "id": f"c{n}",
            "split": split,
            "question": question,
            "answer": answer,
            "document": "rapor.docx",
            "page": 1,
            "chunk_id": "x",
            **extra,
        }
    )


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Lab", actor=ACTOR, sink=lambda e: None)
    folder = questions_dir(project, "lab") / "q1"
    folder.mkdir(parents=True)
    candidates = [
        pair(1, "train", "Hess yasası ne der?", "Toplam entalpi adımların toplamıdır."),
        pair(2, "train", "Buz tuzağı ne işe yarar?", "Su buharını yoğuşturur."),
        pair(3, "eval", "Deney 4'te kuru piknometre kaç gram?", "24,16 g"),
        pair(4, "eval", "Kriyoskopik sabit nedir?", "Donma noktası alçalma sabitidir."),
        pair(5, "train", "Bu deneyin amacı ne?", "Kf bulmak.", rejected="needs_context"),
    ]
    with (folder / CANDIDATES_FILE).open("w", encoding="utf-8") as handle:
        handle.writelines(c.model_dump_json() + "\n" for c in candidates)
    now = datetime(2026, 12, 5, tzinfo=UTC)
    record = GenerationRecord(
        generation_id="q1",
        assistant_id="lab",
        status="finished",
        created_at=now,
        finished_at=now,
        created_by=ACTOR,
        model=BaseModelRecord(model_id="test/model", source="hf", revision="r", license="mit"),
        prompt_id="qa-v2",
        settings=QuestionSettings(),
        document_hashes=["a"],
        passages_available=10,
        passages_asked=3,
        unreadable_replies=0,
        generated=5,
        kept={"train": 2, "eval": 2},
        rejected={"needs_context": 1},
    )
    (folder / RECORD_FILE).write_text(record.model_dump_json(), encoding="utf-8")
    return project


def test_reviewing_and_editing_keep_who_and_what_the_model_wrote(project: Project) -> None:
    set_review(project, "lab", "q1", {"c1", "c3", "c5"}, "approved", "u_reviewer")
    set_review(project, "lab", "q1", {"c2"}, "rejected", "u_reviewer")
    edit_pair(project, "lab", "q1", "c4", "Kriyoskopik sabit (Kf) nedir?", " Bir sabit. ", "u_ed")
    _, candidates = load_generation(project, "lab", "q1")
    by_id = {c.id: c for c in candidates}
    assert [by_id[i].review for i in ("c1", "c2", "c3", "c4", "c5")] == [
        "approved", "rejected", "approved", "approved", "approved"
    ]  # fmt: skip
    edited = by_id["c4"]
    assert (edited.question, edited.answer, edited.reviewed_by) == (
        "Kriyoskopik sabit (Kf) nedir?",
        "Bir sabit.",
        "u_ed",
    )
    assert edited.original_question == "Kriyoskopik sabit nedir?"
    assert edited.original_answer == "Donma noktası alçalma sabitidir."
    edit_pair(project, "lab", "q1", "c4", "Kf nedir?", "Bir sabit.", "u_ed")
    _, again = load_generation(project, "lab", "q1")
    assert next(c for c in again if c.id == "c4").original_question == "Kriyoskopik sabit nedir?"
    with pytest.raises(TunehiveError) as empty:
        edit_pair(project, "lab", "q1", "c1", "  ", "x", "u_ed")
    assert empty.value.key == "questions.empty_pair"


def test_only_approved_pairs_are_exported(project: Project) -> None:
    with pytest.raises(TunehiveError) as none:
        export_approved(project, "lab", "q1")
    assert none.value.key == "questions.none_approved"
    set_review(project, "lab", "q1", {"c1", "c3", "c4"}, "approved", ACTOR)
    exported = export_approved(project, "lab", "q1")
    assert (exported.train_rows, exported.eval_rows) == (1, 2)
    assert exported.train_path == project.root / "data" / "lab-q1-train.jsonl"
    assert read_jsonl(exported.train_path) == [
        {"instruction": "Hess yasası ne der?", "output": "Toplam entalpi adımların toplamıdır."}
    ]
    assert exported.eval_path is not None
    eval_set = load_eval_set(exported.eval_path)  # a valid eval set
    assert [i.id for i in eval_set.items] == ["c3", "c4"]

    set_review(project, "lab", "q1", {"c3", "c4"}, "pending", ACTOR)
    again = export_approved(project, "lab", "q1")
    assert again.eval_path is None
    assert not (project.root / "data" / "lab-q1-eval.jsonl").exists()


def test_answers_with_numbers_are_checked_by_their_numbers() -> None:
    row = eval_row(pair(1, "eval", "Kuru piknometre kaç gram?", "24,16 g ve 49.32 g"))
    item = EvalItem.model_validate(row)
    assert item.check == "regex"
    for answer, passed in (
        ("Kuru piknometre 24.16 g, dolu hali 49,32 g geldi.", True),
        ("49.32 g; kuru 24,16 g", True),
        ("Yaklaşık 24.16 g.", False),  # one number missing
        ("124.16 g ve 49.32 g", False),  # not the same number
        ("24.161 g ve 49.32 g", False),
    ):
        assert run_check(item, answer).passed is passed, answer
    words = EvalItem.model_validate(eval_row(pair(2, "eval", "Kf nedir?", "Bir sabit.")))
    assert words.check == "rouge_l"
    assert words.reference == "Bir sabit."


def test_unknown_or_unsafe_generations_are_refused(project: Project) -> None:
    for generation_id in ("q9", "../q1", "q1/../q1"):
        with pytest.raises(TunehiveError) as info:
            load_generation(project, "lab", generation_id)
        assert info.value.key == "questions.not_found"
    assert json.loads((questions_dir(project, "lab") / "q1" / RECORD_FILE).read_text())["kept"]
