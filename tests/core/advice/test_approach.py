"""The rule-based advice on answering from documents, fine-tuning, or both."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from tunehive.core.advice.approach import (
    MIN_TRAINING_ROWS,
    ApproachFacts,
    DatasetFacts,
    DocumentFacts,
    EvalFacts,
    QuestionFacts,
    Recommendation,
    eval_facts,
    gather_facts,
    recommend,
)
from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import documents_eval_dir
from tunehive.core.errors import MESSAGES
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.report import (
    EvalReport,
    EvalSummary,
    ItemResult,
    VariantResult,
    VariantSummary,
)
from tunehive.core.evaluation.run import REPORT_FILE
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.synthetic.questions import Candidate, QuestionSettings
from tunehive.core.synthetic.run import (
    CANDIDATES_FILE,
    RECORD_FILE,
    GenerationRecord,
    questions_dir,
)
from tunehive.core.training.record import BaseModelRecord

ACTOR = "u_test"
NOW = datetime(2026, 12, 5, tzinfo=UTC)
DOCS = DocumentFacts(documents=3, pages=12, passages=40, index="current")
ENOUGH = DatasetFacts(rows=MIN_TRAINING_ROWS, format="instruction")
HELPED = EvalFacts(questions=20, improved=8, regressed=1, pass_rate=0.7)
NO_HELP = EvalFacts(questions=20, improved=2, regressed=3, pass_rate=0.3)


def keys(result: Recommendation) -> list[str]:
    return [reason.key for reason in result.reasons]


# --- which approach -----------------------------------------------------------------


def test_nothing_yet_asks_for_documents_first() -> None:
    result = recommend(ApproachFacts())
    assert result.approach == "add_data"
    assert keys(result) == ["approach.nothing_yet"]
    assert result.next_step == "knowledge"
    assert result.next_key == "approach.next.add_documents"


def test_nothing_yet_with_a_style_goal_asks_for_a_dataset() -> None:
    result = recommend(ApproachFacts(goal="style"))
    assert result.approach == "fine_tune"
    assert result.next_step == "dataset"
    assert result.next_key == "approach.next.add_data"


def test_documents_alone_start_with_documents_only() -> None:
    result = recommend(ApproachFacts(documents=DOCS))
    assert result.approach == "documents"
    assert keys(result) == ["approach.has_documents"]
    assert result.reasons[0].params == {"documents": 3, "pages": 12, "passages": 40}
    assert result.next_key == "approach.next.evaluate_documents"


def test_documents_without_a_current_index_build_it_first() -> None:
    docs = DOCS.model_copy(update={"index": "outdated"})
    result = recommend(ApproachFacts(documents=docs))
    assert result.next_step == "knowledge"
    assert result.next_key == "approach.next.build_index"


def test_documents_and_data_without_evidence_try_documents_first() -> None:
    result = recommend(ApproachFacts(documents=DOCS, dataset=ENOUGH))
    assert result.approach == "documents"
    assert "approach.has_training_data" in keys(result)
    assert keys(result)[-1] == "approach.start_with_documents"


def test_a_dataset_alone_means_fine_tuning() -> None:
    result = recommend(ApproachFacts(dataset=ENOUGH))
    assert result.approach == "fine_tune"
    assert result.next_step == "model"
    assert result.next_key == "approach.next.train"


def test_a_small_dataset_alone_is_not_enough() -> None:
    small = DatasetFacts(rows=10, format="chat")
    result = recommend(ApproachFacts(dataset=small))
    assert result.approach == "add_data"
    assert keys(result) == ["approach.small_training_data"]
    assert result.reasons[0].params == {"rows": 10, "minimum": MIN_TRAINING_ROWS}
    assert result.next_key == "approach.next.add_data"


def test_a_style_goal_with_documents_means_both() -> None:
    result = recommend(ApproachFacts(goal="style", documents=DOCS, dataset=ENOUGH))
    assert result.approach == "both"
    assert "approach.goal_style" in keys(result)
    assert result.next_key == "approach.next.train"


def test_a_style_goal_without_data_asks_for_pairs_from_the_documents() -> None:
    result = recommend(ApproachFacts(goal="style", documents=DOCS))
    assert result.approach == "both"
    assert result.next_step == "questions"
    assert result.next_key == "approach.next.training_pairs"


def test_a_facts_goal_means_documents_even_with_data() -> None:
    result = recommend(ApproachFacts(goal="facts", documents=DOCS, dataset=ENOUGH))
    assert result.approach == "documents"
    assert "approach.goal_facts" in keys(result)


def test_format_checks_point_to_fine_tuning() -> None:
    formats = HELPED.model_copy(update={"format_share": 0.75})
    facts = ApproachFacts(documents=DOCS, dataset=ENOUGH, documents_eval=formats)
    result = recommend(facts)
    assert result.approach == "both"
    reason = next(r for r in result.reasons if r.key == "approach.format_checks")
    assert reason.params == {"share": 75}


# --- evidence from evaluations ------------------------------------------------------


def test_documents_that_helped_lead_to_a_version() -> None:
    result = recommend(ApproachFacts(documents=DOCS, documents_eval=HELPED))
    assert result.approach == "documents"
    assert "approach.documents_helped" in keys(result)
    assert result.next_key == "approach.next.create_documents_version"


def test_a_versioned_documents_evaluation_leads_to_publishing() -> None:
    versioned = HELPED.model_copy(update={"versioned": True})
    result = recommend(ApproachFacts(documents=DOCS, documents_eval=versioned))
    assert result.next_step == "publish"


def test_documents_that_did_not_help_with_data_mean_fine_tuning() -> None:
    result = recommend(ApproachFacts(documents=DOCS, dataset=ENOUGH, documents_eval=NO_HELP))
    assert result.approach == "fine_tune"
    assert "approach.documents_did_not_help" in keys(result)


def test_documents_that_did_not_help_without_data_need_checking() -> None:
    result = recommend(ApproachFacts(documents=DOCS, documents_eval=NO_HELP))
    assert result.approach == "add_data"
    assert result.next_step == "knowledge"
    assert result.next_key == "approach.next.check_documents"


def test_an_outdated_documents_evaluation_is_run_again() -> None:
    outdated = HELPED.model_copy(update={"outdated": True})
    result = recommend(ApproachFacts(documents=DOCS, documents_eval=outdated))
    assert result.approach == "documents"
    assert "approach.documents_eval_outdated" in keys(result)
    assert result.next_key == "approach.next.evaluate_documents"


def test_both_helping_means_both() -> None:
    facts = ApproachFacts(documents=DOCS, documents_eval=HELPED, run_eval=HELPED)
    result = recommend(facts)
    assert result.approach == "both"
    assert result.next_key == "approach.next.create_version"


def test_pass_rates_are_compared_when_both_were_evaluated() -> None:
    facts = ApproachFacts(documents=DOCS, documents_eval=HELPED, run_eval=NO_HELP)
    result = recommend(facts)
    assert result.approach == "documents"
    reason = next(r for r in result.reasons if r.key == "approach.pass_rates")
    assert reason.params == {"documents": 70, "trained": 30}


def test_pass_rates_are_not_compared_with_a_run_that_used_the_documents() -> None:
    with_docs = NO_HELP.model_copy(update={"with_documents": True})
    facts = ApproachFacts(documents=DOCS, documents_eval=HELPED, run_eval=with_docs)
    assert "approach.pass_rates" not in keys(recommend(facts))


def test_a_run_that_did_not_help_asks_for_better_data() -> None:
    result = recommend(ApproachFacts(dataset=ENOUGH, run_eval=NO_HELP))
    assert result.approach == "add_data"
    assert "approach.training_did_not_help" in keys(result)


def test_fine_tuning_that_did_not_help_still_suggests_documents() -> None:
    result = recommend(ApproachFacts(documents=DOCS, dataset=ENOUGH, run_eval=NO_HELP))
    assert result.approach == "documents"


def test_a_finished_run_without_evaluation_is_evaluated_first() -> None:
    result = recommend(ApproachFacts(dataset=ENOUGH, run_eval=HELPED, unevaluated_runs=1))
    assert result.approach == "fine_tune"
    assert result.next_key == "approach.next.evaluate_run"


def test_a_run_that_did_not_help_leads_to_the_dataset() -> None:
    facts = ApproachFacts(goal="style", dataset=ENOUGH, run_eval=NO_HELP)
    result = recommend(facts)
    assert result.next_step == "dataset"
    assert result.next_key == "approach.next.improve_data"


@pytest.mark.parametrize(
    ("improved", "regressed", "helps"),
    [(3, 1, True), (2, 1, False), (0, 0, False), (5, 5, False)],
)
def test_a_gain_must_be_clear(improved: int, regressed: int, helps: bool) -> None:
    facts = EvalFacts(questions=20, improved=improved, regressed=regressed)
    assert facts.helps is helps


# --- generated questions ------------------------------------------------------------


def test_approved_pairs_count_as_training_data() -> None:
    questions = QuestionFacts(approved_train=MIN_TRAINING_ROWS, approved_eval=10)
    result = recommend(ApproachFacts(questions=questions))
    assert result.approach == "fine_tune"
    assert "approach.approved_questions" in keys(result)
    assert result.next_key == "approach.next.choose_dataset"


def test_pending_pairs_are_reviewed_before_evaluating() -> None:
    result = recommend(ApproachFacts(documents=DOCS, questions=QuestionFacts(pending=12)))
    assert "approach.pending_questions" in keys(result)
    assert result.next_step == "questions"
    assert result.next_key == "approach.next.review_questions"


def test_every_key_has_an_english_message() -> None:
    cases = [
        ApproachFacts(),
        ApproachFacts(documents=DOCS, dataset=ENOUGH, documents_eval=HELPED, run_eval=NO_HELP),
        ApproachFacts(goal="style", documents=DOCS, questions=QuestionFacts(pending=1)),
    ]
    used = set()
    for facts in cases:
        result = recommend(facts)
        used.update(keys(result))
        used.add(result.next_key)
    missing = used - set(MESSAGES)
    assert not missing


# --- reading the project ------------------------------------------------------------


def report(check: str, knowledge_id: str | None, improved: int) -> EvalReport:
    answer = VariantResult(answer="a", score=1.0, passed=True)
    items = [
        ItemResult(
            item_id=f"q{n}",
            check=check,
            prompt="p",
            reference="r",
            results={"base": answer, "candidate": answer},
            change="improved" if n < improved else "unchanged",
        )
        for n in range(4)
    ]
    summary = EvalSummary(
        compared_with="base",
        improved=improved,
        regressed=0,
        unchanged=4 - improved,
        variants={"candidate": VariantSummary(pass_rate=0.5, mean_scores={})},
    )
    return EvalReport(
        assistant_id="lab",
        run_id=None,
        created_at=NOW,
        eval_set_name="evals.jsonl",
        eval_set_hash="h",
        generation=GenerationSettings(),
        semantic_model=None,
        semantic_model_revision=None,
        previous_version_id=None,
        training_overlap=0,
        knowledge_version_id=knowledge_id,
        items=items,
        summary=summary,
    )


def test_report_counts_and_outdated_documents() -> None:
    facts = eval_facts(report("json", "k1", improved=3), knowledge_id="k2")
    assert facts.questions == 4
    assert facts.improved == 3
    assert facts.pass_rate == pytest.approx(0.5)
    assert facts.format_share == pytest.approx(1.0)
    assert facts.with_documents
    assert facts.outdated


def candidate(n: int, split: str, review: str, rejected: str | None = None) -> Candidate:
    return Candidate.model_validate(
        {
            "id": f"c{n}",
            "split": split,
            "question": "q",
            "answer": "a",
            "document": "d.txt",
            "page": 1,
            "chunk_id": "x",
            "review": review,
            "rejected": rejected,
        }
    )


def write_generation(project: Project, candidates: list[Candidate]) -> None:
    folder = questions_dir(project, "lab") / "q1"
    folder.mkdir(parents=True)
    with (folder / CANDIDATES_FILE).open("w", encoding="utf-8") as handle:
        handle.writelines(c.model_dump_json() + "\n" for c in candidates)
    record = GenerationRecord(
        generation_id="q1",
        assistant_id="lab",
        status="finished",
        created_at=NOW,
        finished_at=NOW,
        created_by=ACTOR,
        model=BaseModelRecord(model_id="test/model", source="hf", revision="r", license="mit"),
        prompt_id="qa-v2",
        settings=QuestionSettings(),
        document_hashes=["a"],
        passages_available=4,
        passages_asked=4,
        unreadable_replies=0,
        generated=len(candidates),
        kept={},
        rejected={},
    )
    (folder / RECORD_FILE).write_text(record.model_dump_json(), encoding="utf-8")


def test_facts_are_read_from_the_project(tmp_path: Path) -> None:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Lab", actor=ACTOR, sink=lambda e: None)
    document = tmp_path / "notes.txt"
    document.write_text("Hess yasası: toplam entalpi adımların toplamıdır.\n", encoding="utf-8")
    KnowledgeBase(knowledge_folder(project.assistant_dir("lab"))).add(document, ACTOR, NOW)
    write_generation(
        project,
        [
            candidate(1, "train", "approved"),
            candidate(2, "eval", "approved"),
            candidate(3, "train", "pending"),
            candidate(4, "train", "pending", rejected="needs_context"),
            candidate(5, "eval", "rejected"),
        ],
    )
    folder = documents_eval_dir(project, "lab")
    folder.mkdir(parents=True)
    (folder / REPORT_FILE).write_text(
        report("contains", None, improved=2).model_dump_json(), encoding="utf-8"
    )

    facts = gather_facts(project, "lab", dataset=ENOUGH, goal="facts")

    assert facts.documents.documents == 1
    assert facts.documents.index == "none"
    assert facts.questions == QuestionFacts(approved_train=1, approved_eval=1, pending=1)
    assert facts.documents_eval is not None
    assert facts.documents_eval.improved == 2
    assert facts.run_eval is None
    assert facts.dataset == ENOUGH
    assert facts.goal == "facts"
