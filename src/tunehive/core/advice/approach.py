"""Which approach fits an assistant: answering from its documents, fine-tuning, or both.

Rule-based and offline: :func:`recommend` is a pure function of :class:`ApproachFacts`,
which :func:`gather_facts` reads from the project (documents, generated questions,
evaluation reports). Reasons and the next step are message keys in
``tunehive.core.errors.MESSAGES`` with English defaults, so UIs can translate them.

The rules, in short:

* Each side gets a vote. Documents: "yes" when a documents-only evaluation showed they
  help or the user wants exact facts, "no" without documents or when the evaluation
  showed they don't help, else "maybe". Fine-tuning: "yes" when an evaluated run helped,
  the user wants a style, format or behavior, or most test questions check a format;
  "no" when an evaluated run didn't help or there is too little training data; else
  "maybe".
* A "yes" wins over a "maybe"; two "maybe"s start with documents, which need no
  training; two "no"s mean more data is needed first.
* The next step is the first thing the chosen approach still lacks.
"""

import hashlib
from math import ceil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import documents_eval_dir, list_versions
from tunehive.core.evaluation.report import EvalReport
from tunehive.core.evaluation.run import REPORT_FILE, read_report
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.synthetic.review import load_generation
from tunehive.core.synthetic.run import list_generations

Approach = Literal["add_data", "documents", "fine_tune", "both"]
Goal = Literal["unknown", "facts", "style"]
"""What the user said the answers must get right."""
Step = Literal["knowledge", "questions", "dataset", "model", "evaluation", "publish"]
"""The Studio tab where the next step happens."""
IndexState = Literal["none", "current", "outdated"]
Vote = Literal["yes", "maybe", "no"]

MIN_TRAINING_ROWS = 50
"""Below this many examples fine-tuning learns little that is worth a run."""
CLEAR_GAIN = 0.1
"""An evaluation shows a clear gain when improved minus regressed questions is at least
this share of the questions (and at least one)."""
FORMAT_SHARE = 0.5
"""From this share of format checks (JSON, patterns) on, the eval set asks for a format."""
FORMAT_CHECKS = frozenset({"json", "regex"})

KNOWLEDGE: Step = "knowledge"
QUESTIONS: Step = "questions"
DATASET: Step = "dataset"
MODEL: Step = "model"
EVALUATION: Step = "evaluation"
PUBLISH: Step = "publish"


class DocumentFacts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: int = Field(default=0, ge=0)
    pages: int = Field(default=0, ge=0)
    passages: int = Field(default=0, ge=0)
    index: IndexState = "none"


class DatasetFacts(BaseModel):
    """The dataset chosen for training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int = Field(ge=0)
    format: Literal["instruction", "chat"]


class QuestionFacts(BaseModel):
    """Question pairs generated from the documents, by review state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved_train: int = Field(default=0, ge=0)
    approved_eval: int = Field(default=0, ge=0)
    pending: int = Field(default=0, ge=0)


class EvalFacts(BaseModel):
    """The counts of one evaluation report that the rules look at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    questions: int = Field(ge=0)
    improved: int = Field(ge=0)
    regressed: int = Field(ge=0)
    pass_rate: float | None = None
    """Share of binary checks the evaluated answers passed."""
    format_share: float = Field(default=0.0, ge=0.0, le=1.0)
    """Share of questions with a format check (JSON or a pattern)."""
    with_documents: bool = False
    outdated: bool = False
    """The documents changed after the evaluation."""
    versioned: bool = False
    """A version was already made from it."""

    @property
    def helps(self) -> bool:
        gain = self.improved - self.regressed
        return gain >= max(1, ceil(CLEAR_GAIN * self.questions))


class ApproachFacts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    goal: Goal = "unknown"
    documents: DocumentFacts = Field(default_factory=DocumentFacts)
    dataset: DatasetFacts | None = None
    questions: QuestionFacts = Field(default_factory=QuestionFacts)
    documents_eval: EvalFacts | None = None
    """The base model answering from the documents, compared with it without them."""
    run_eval: EvalFacts | None = None
    """The newest evaluated training run."""
    unevaluated_runs: int = Field(default=0, ge=0)
    """Finished runs newer than the newest evaluated one."""

    @property
    def training_rows(self) -> int:
        dataset_rows = self.dataset.rows if self.dataset is not None else 0
        return max(dataset_rows, self.questions.approved_train)


class Reason(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    params: dict[str, int] = Field(default_factory=dict)


class Recommendation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approach: Approach
    reasons: list[Reason]
    next_step: Step
    next_key: str
    """What to do next, as a message key."""


# --- the rules ----------------------------------------------------------------------


def recommend(facts: ApproachFacts) -> Recommendation:
    """The approach that fits, why, and what to do next."""
    reasons: list[Reason] = []
    documents = _documents_vote(facts, reasons)
    training = _training_vote(facts, reasons)
    _compare_pass_rates(facts, reasons)
    _question_reasons(facts.questions, reasons)
    approach = _combine(documents, training)
    if approach == "documents" and training == "maybe":
        reasons.append(Reason(key="approach.start_with_documents"))
    if approach == "add_data" and not facts.documents.documents and not facts.training_rows:
        reasons.insert(0, Reason(key="approach.nothing_yet"))
    step, key = _next_step(approach, facts)
    return Recommendation(approach=approach, reasons=reasons, next_step=step, next_key=key)


def _documents_vote(facts: ApproachFacts, reasons: list[Reason]) -> Vote:
    docs = facts.documents
    if not docs.documents:
        return "no"
    reasons.append(
        Reason(
            key="approach.has_documents",
            params={"documents": docs.documents, "pages": docs.pages, "passages": docs.passages},
        )
    )
    report = facts.documents_eval
    if report is not None and report.outdated:
        reasons.append(Reason(key="approach.documents_eval_outdated"))
    elif report is not None:
        counts = {"improved": report.improved, "regressed": report.regressed}
        if report.helps:
            reasons.append(Reason(key="approach.documents_helped", params=counts))
            return "yes"
        reasons.append(Reason(key="approach.documents_did_not_help", params=counts))
        return "no"
    if facts.goal == "facts":
        reasons.append(Reason(key="approach.goal_facts"))
        return "yes"
    return "maybe"


def _training_vote(facts: ApproachFacts, reasons: list[Reason]) -> Vote:
    report = facts.run_eval
    if report is not None and not report.outdated:
        counts = {"improved": report.improved, "regressed": report.regressed}
        if report.helps:
            reasons.append(Reason(key="approach.training_helped", params=counts))
            return "yes"
        reasons.append(Reason(key="approach.training_did_not_help", params=counts))
        return "no"
    rows = facts.training_rows
    if rows >= MIN_TRAINING_ROWS:
        reasons.append(Reason(key="approach.has_training_data", params={"rows": rows}))
    elif rows:
        reasons.append(
            Reason(
                key="approach.small_training_data",
                params={"rows": rows, "minimum": MIN_TRAINING_ROWS},
            )
        )
    if facts.goal == "style":
        reasons.append(Reason(key="approach.goal_style"))
        return "yes"
    share = _format_share(facts)
    if share >= FORMAT_SHARE:
        reasons.append(Reason(key="approach.format_checks", params={"share": round(share * 100)}))
        return "yes"
    return "maybe" if rows >= MIN_TRAINING_ROWS else "no"


def _format_share(facts: ApproachFacts) -> float:
    reports = [r for r in (facts.documents_eval, facts.run_eval) if r is not None]
    return max((r.format_share for r in reports), default=0.0)


def _compare_pass_rates(facts: ApproachFacts, reasons: list[Reason]) -> None:
    docs, run = facts.documents_eval, facts.run_eval
    if docs is None or run is None or docs.pass_rate is None or run.pass_rate is None:
        return
    if run.with_documents:
        return  # the run answered from the documents too: not one against the other
    reasons.append(
        Reason(
            key="approach.pass_rates",
            params={
                "documents": round(docs.pass_rate * 100),
                "trained": round(run.pass_rate * 100),
            },
        )
    )


def _question_reasons(questions: QuestionFacts, reasons: list[Reason]) -> None:
    if questions.approved_train or questions.approved_eval:
        reasons.append(
            Reason(
                key="approach.approved_questions",
                params={"train": questions.approved_train, "eval": questions.approved_eval},
            )
        )
    if questions.pending:
        count = {"count": questions.pending}
        reasons.append(Reason(key="approach.pending_questions", params=count))


def _combine(documents: Vote, training: Vote) -> Approach:
    if training == "yes":
        return "fine_tune" if documents == "no" else "both"
    if documents != "no":
        return "documents"
    return "fine_tune" if training == "maybe" else "add_data"


# --- the next step ------------------------------------------------------------------


def _next_step(approach: Approach, facts: ApproachFacts) -> tuple[Step, str]:
    if approach == "add_data":
        return _data_step(facts)
    if approach == "documents":
        return _documents_ready_step(facts) or _documents_eval_step(facts)
    if approach == "both":
        return _documents_ready_step(facts) or _training_step(facts)
    return _training_step(facts)


def _data_step(facts: ApproachFacts) -> tuple[Step, str]:
    if facts.documents.documents:
        # There are documents, but neither approach works with what there is yet.
        if facts.documents_eval is not None and not facts.documents_eval.helps:
            return KNOWLEDGE, "approach.next.check_documents"
        return _questions_step(facts.questions, "approach.next.training_pairs")
    if facts.run_eval is not None and not facts.run_eval.helps:
        return DATASET, "approach.next.improve_data"
    if facts.goal == "style" or facts.training_rows:
        return DATASET, "approach.next.add_data"
    return KNOWLEDGE, "approach.next.add_documents"


def _documents_ready_step(facts: ApproachFacts) -> tuple[Step, str] | None:
    docs = facts.documents
    if not docs.documents:
        return KNOWLEDGE, "approach.next.add_documents"
    if docs.index != "current":
        return KNOWLEDGE, "approach.next.build_index"
    return None


def _documents_eval_step(facts: ApproachFacts) -> tuple[Step, str]:
    report = facts.documents_eval
    if report is not None and not report.outdated:
        if report.versioned:
            return PUBLISH, "approach.next.publish"
        return EVALUATION, "approach.next.create_documents_version"
    if not facts.questions.approved_eval and facts.questions.pending:
        return QUESTIONS, "approach.next.review_questions"
    return EVALUATION, "approach.next.evaluate_documents"


def _training_step(facts: ApproachFacts) -> tuple[Step, str]:
    report = facts.run_eval
    if facts.unevaluated_runs:
        return EVALUATION, "approach.next.evaluate_run"
    if report is not None and not report.outdated:
        if not report.helps:
            return DATASET, "approach.next.improve_data"
        if report.versioned:
            return PUBLISH, "approach.next.publish"
        return EVALUATION, "approach.next.create_version"
    if facts.training_rows < MIN_TRAINING_ROWS:
        if facts.documents.documents:
            return _questions_step(facts.questions, "approach.next.training_pairs")
        return DATASET, "approach.next.add_data"
    if facts.dataset is None:
        return DATASET, "approach.next.choose_dataset"
    return MODEL, "approach.next.train"


def _questions_step(questions: QuestionFacts, key: str) -> tuple[Step, str]:
    if questions.pending:
        return QUESTIONS, "approach.next.review_questions"
    return QUESTIONS, key


# --- reading the project ------------------------------------------------------------


def gather_facts(
    project: Project,
    assistant_id: str,
    dataset: DatasetFacts | None = None,
    goal: Goal = "unknown",
) -> ApproachFacts:
    """What the rules look at, read from the project. Reads files: not on a UI thread.

    ``dataset`` is the dataset chosen for training, which lives in the UI, not the project.
    """
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    entries = base.documents()
    info = base.index_info()
    index: IndexState = "none"
    if info is not None and entries:
        current = base.is_current(info.embedding_model_id, info.embedding_model_revision)
        index = "current" if current else "outdated"
    knowledge_id = info.knowledge_version_id if info is not None else None
    documents = DocumentFacts(
        documents=len(entries),
        pages=sum(e.pages for e in entries),
        passages=sum(e.chunks for e in entries),
        index=index,
    )
    versions = list_versions(project, assistant_id)
    version_reports = {v.eval_report_sha256 for v in versions}
    run_eval, unevaluated = _newest_run_eval(project, assistant_id, knowledge_id, version_reports)
    return ApproachFacts(
        goal=goal,
        documents=documents,
        dataset=dataset,
        questions=_question_facts(project, assistant_id),
        documents_eval=_eval_facts(
            documents_eval_dir(project, assistant_id) / REPORT_FILE, knowledge_id, version_reports
        ),
        run_eval=run_eval,
        unevaluated_runs=unevaluated,
    )


def _newest_run_eval(
    project: Project, assistant_id: str, knowledge_id: str | None, version_reports: set[str]
) -> tuple[EvalFacts | None, int]:
    unevaluated = 0
    for run in reversed(project.list_runs(assistant_id)):  # newest first
        if run.status != "finished":
            continue
        path = project.runs_dir(assistant_id) / run.run_id / REPORT_FILE
        facts = _eval_facts(path, knowledge_id, version_reports)
        if facts is not None:
            return facts, unevaluated
        unevaluated += 1
    return None, unevaluated


def _eval_facts(
    path: Path, knowledge_id: str | None, version_reports: set[str]
) -> EvalFacts | None:
    report = read_report(path.parent)
    if report is None:
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return eval_facts(report, knowledge_id, versioned=digest in version_reports)


def eval_facts(report: EvalReport, knowledge_id: str | None, versioned: bool = False) -> EvalFacts:
    """The counts the rules use from a report. ``knowledge_id`` is the current index's."""
    items = report.items
    formats = sum(1 for item in items if item.check in FORMAT_CHECKS)
    candidate = report.summary.variants.get("candidate")
    with_documents = report.knowledge_version_id is not None
    return EvalFacts(
        questions=len(items),
        improved=report.summary.improved,
        regressed=report.summary.regressed,
        pass_rate=candidate.pass_rate if candidate is not None else None,
        format_share=formats / len(items) if items else 0.0,
        with_documents=with_documents,
        outdated=with_documents and report.knowledge_version_id != knowledge_id,
        versioned=versioned,
    )


def _question_facts(project: Project, assistant_id: str) -> QuestionFacts:
    approved_train = approved_eval = pending = 0
    for record in list_generations(project, assistant_id):
        _, candidates = load_generation(project, assistant_id, record.generation_id)
        approved = [c for c in candidates if c.review == "approved"]
        approved_train += sum(1 for c in approved if c.split == "train")
        approved_eval += sum(1 for c in approved if c.split == "eval")
        pending += sum(1 for c in candidates if c.review == "pending" and c.rejected is None)
    return QuestionFacts(
        approved_train=approved_train, approved_eval=approved_eval, pending=pending
    )
