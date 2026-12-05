"""A person's review of generated pairs, and turning the approved ones into data.

Approving, rejecting and editing rewrite the generation's ``candidates.jsonl`` (an
edit keeps what the model wrote and records who changed it). Exporting writes only
approved pairs: training pairs as an instruction dataset, evaluation pairs as an eval
set, both into the project's ``data/`` folder.
"""

import json
import re
from collections.abc import Collection
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.sources import DATA_DIR
from tunehive.core.errors import TunehiveError
from tunehive.core.synthetic.questions import Candidate, Review, numbers
from tunehive.core.synthetic.run import (
    CANDIDATES_FILE,
    GENERATION_ID,
    RECORD_FILE,
    GenerationRecord,
    questions_dir,
    read_generation,
)
from tunehive.core.templates import EvalAdvice, resolve


class ExportedQuestions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    train_path: Path | None
    eval_path: Path | None
    train_rows: int
    eval_rows: int


def generation_folder(project: Project, assistant_id: str, generation_id: str) -> Path:
    folder = questions_dir(project, assistant_id) / generation_id
    if not GENERATION_ID.fullmatch(generation_id) or not (folder / RECORD_FILE).is_file():
        raise TunehiveError("questions.not_found", generation_id=generation_id)
    return folder


def load_generation(
    project: Project, assistant_id: str, generation_id: str
) -> tuple[GenerationRecord, list[Candidate]]:
    return read_generation(generation_folder(project, assistant_id, generation_id))


def set_review(
    project: Project,
    assistant_id: str,
    generation_id: str,
    ids: Collection[str],
    review: Review,
    actor: str,
) -> list[Candidate]:
    """Approve, reject or reset (``pending``) the pairs with these IDs.

    A pair the checks kept out can be approved too: the person has the last word.
    """
    folder = generation_folder(project, assistant_id, generation_id)
    _, candidates = read_generation(folder)
    updated = [
        c.model_copy(update={"review": review, "reviewed_by": actor}) if c.id in ids else c
        for c in candidates
    ]
    _save(folder, updated)
    return updated


def edit_pair(
    project: Project,
    assistant_id: str,
    generation_id: str,
    candidate_id: str,
    question: str,
    answer: str,
    actor: str,
) -> list[Candidate]:
    """Change a pair's wording. It counts as approved: a person wrote it."""
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        raise TunehiveError("questions.empty_pair")
    folder = generation_folder(project, assistant_id, generation_id)
    _, candidates = read_generation(folder)
    if not any(c.id == candidate_id for c in candidates):
        raise TunehiveError("questions.not_found", generation_id=candidate_id)
    updated = []
    for c in candidates:
        if c.id == candidate_id and (c.question, c.answer) != (question, answer):
            c = c.model_copy(
                update={
                    "question": question,
                    "answer": answer,
                    "original_question": c.original_question or c.question,
                    "original_answer": c.original_answer or c.answer,
                    "review": "approved",
                    "reviewed_by": actor,
                }
            )
        updated.append(c)
    _save(folder, updated)
    return updated


def eval_row(candidate: Candidate, advice: EvalAdvice | None = None) -> dict[str, object]:
    """An eval set row. By default an answer with numbers is checked by its numbers (a
    regex that accepts a decimal comma or point), since a model rarely repeats the whole
    sentence; other answers are compared with ROUGE-L. A task template can choose other
    checks (``advice``)."""
    advice = advice or EvalAdvice()
    row: dict[str, object] = {"id": candidate.id, "prompt": candidate.question}
    values = sorted(numbers(candidate.answer), key=len, reverse=True)
    if values and advice.number_check == "regex":
        lookaheads = "".join(
            f"(?=.*?(?<![\\d.,]){re.escape(v).replace(re.escape('.'), '[.,]')}(?![\\d]))"
            for v in values
        )
        row.update(check="regex", pattern=f"(?s){lookaheads}", reference=candidate.answer)
    elif values:
        row.update(check=advice.number_check, reference=candidate.answer)
    else:
        row.update(check=advice.text_check, reference=candidate.answer)
    return row


def export_approved(project: Project, assistant_id: str, generation_id: str) -> ExportedQuestions:
    """Write the approved pairs into ``data/``; returns where and how many.

    Files are named after the assistant and the generation, so exporting again after
    more reviewing replaces them.
    """
    record, candidates = load_generation(project, assistant_id, generation_id)
    template = resolve(record.template)
    approved = [c for c in candidates if c.review == "approved"]
    if not approved:
        raise TunehiveError("questions.none_approved")
    data = project.root / DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    stem = f"{assistant_id}-{generation_id}"
    train: list[dict[str, object]] = [
        {"instruction": c.question, "output": c.answer} for c in approved if c.split == "train"
    ]
    advice = template.evaluation if template is not None else None
    evals = [eval_row(c, advice) for c in approved if c.split == "eval"]
    train_path = _write_jsonl(data / f"{stem}-train.jsonl", train)
    eval_path = _write_jsonl(data / f"{stem}-eval.jsonl", evals)
    return ExportedQuestions(
        train_path=train_path, eval_path=eval_path, train_rows=len(train), eval_rows=len(evals)
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path | None:
    if not rows:
        path.unlink(missing_ok=True)
        return None
    staging = path.with_suffix(".jsonl.new")
    with staging.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(path)
    return path


def _save(folder: Path, candidates: list[Candidate]) -> None:
    staging = folder / f"{CANDIDATES_FILE}.new"
    with staging.open("w", encoding="utf-8", newline="\n") as handle:
        for candidate in candidates:
            handle.write(candidate.model_dump_json() + "\n")
    staging.replace(folder / CANDIDATES_FILE)
