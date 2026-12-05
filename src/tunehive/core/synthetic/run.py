"""Generating question and answer pairs with a local model, and where they are kept.

Layout, inside ``assistants/<id>/questions/<generation_id>/``::

    generation.json     what was asked of which model, and the counts
    candidates.jsonl    every pair, with its passage, side, check result and review

Nothing here leaves the project: the ``questions.generated`` event carries counts only.
"""

import re
import secrets
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.evaluation.generation import GenerationSettings, plain_chat_model
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobCancelledError
from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder
from tunehive.core.knowledge.chunking import Chunk
from tunehive.core.models.sources import ModelRef, ResolvedModel, resolve_model
from tunehive.core.synthetic.questions import (
    Candidate,
    Pair,
    QuestionSettings,
    Split,
    check_pair,
    instructions,
    order_passages,
    parse_pairs,
    remove_overlaps,
    system_message,
)
from tunehive.core.templates import TemplateRef
from tunehive.core.training.record import BaseModelRecord
from tunehive.protocol.events import Event, QuestionsGenerated, QuestionsGeneratedPayload

QUESTIONS_DIR = "questions"
GENERATION_ID = re.compile(r"^\w[\w-]{0,63}$", re.ASCII)
"""Generation IDs that are safe as a folder name (ASCII letters, digits, _ and -)."""
RECORD_FILE = "generation.json"
CANDIDATES_FILE = "candidates.jsonl"

Ask = Callable[[Sequence[EvalItem]], list[str]]
ModelFactory = Callable[
    [ResolvedModel, str, GenerationSettings, Callable[[], bool]], AbstractContextManager[Ask]
]
Progress = Callable[[int, int, int, int], None]
"""``(kept, wanted, passages asked, passages available)``."""


class GenerationRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    generation_id: str
    assistant_id: str
    status: Literal["finished", "cancelled"]
    created_at: AwareDatetime
    finished_at: AwareDatetime
    created_by: str
    model: BaseModelRecord
    prompt_id: str
    settings: QuestionSettings
    document_hashes: list[str]
    passages_available: int
    passages_asked: int
    unreadable_replies: int = Field(ge=0)
    """Replies with no usable pair in them."""
    generated: int
    kept: dict[str, int]
    """Pairs that passed the checks, by side (``train``, ``eval``)."""
    rejected: dict[str, int]
    """Pairs kept out by the checks, by reason."""
    template: TemplateRef | None = None
    """The assistant's task template; its focus rules are in ``settings``."""


def questions_dir(project: Project, assistant_id: str) -> Path:
    return project.assistant_dir(assistant_id) / QUESTIONS_DIR


def new_generation_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    return f"q{stamp}-{secrets.token_hex(2)}"


def generate_questions(
    project: Project,
    assistant_id: str,
    model: ModelRef | ResolvedModel,
    *,
    actor: str,
    sink: Callable[[Event], None],
    settings: QuestionSettings | None = None,
    device: str = "auto",
    generation_id: str | None = None,
    load_model: ModelFactory = plain_chat_model,
    cancel_requested: Callable[[], bool] = lambda: False,
    progress: Progress | None = None,
) -> GenerationRecord:
    """Ask the model about the documents' passages until ``settings.count`` pairs pass
    the checks (or the passages run out); write the pairs and the record.

    If cancelled, what was generated so far is written (status ``cancelled``) and
    ``JobCancelledError`` is raised again.
    """
    settings = settings or QuestionSettings()
    assistant = project.get_assistant(assistant_id)
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    documents = base.documents()
    if not documents:
        raise TunehiveError("knowledge.no_documents")
    passages = order_passages(base.chunks(), settings)
    if not passages:
        raise TunehiveError("questions.no_passages", min_chars=settings.min_passage_chars)
    resolved = resolve_model(model) if isinstance(model, ModelRef) else model
    generation_id = generation_id or new_generation_id()
    started = datetime.now(UTC)
    generation = GenerationSettings(
        max_new_tokens=settings.max_new_tokens, batch_size=settings.batch_size
    )
    candidates: list[Candidate] = []
    asked = unreadable = 0

    def save(status: Literal["finished", "cancelled"]) -> GenerationRecord:
        return _write(
            questions_dir(project, assistant_id) / generation_id,
            GenerationRecord(
                generation_id=generation_id,
                assistant_id=assistant_id,
                status=status,
                created_at=started,
                finished_at=datetime.now(UTC),
                created_by=actor,
                model=BaseModelRecord(
                    model_id=resolved.model_id,
                    source=resolved.source,
                    revision=resolved.revision,
                    license=resolved.license,
                ),
                prompt_id=settings.prompt_id,
                settings=settings,
                document_hashes=sorted(d.sha256 for d in documents),
                passages_available=len(passages),
                passages_asked=asked,
                unreadable_replies=unreadable,
                generated=len(candidates),
                kept=dict(Counter(c.split for c in candidates if c.rejected is None)),
                rejected=dict(Counter(c.rejected for c in candidates if c.rejected)),
                template=assistant.template,
            ),
            candidates,
        )

    try:
        with load_model(resolved, device, generation, cancel_requested) as ask:
            for start in range(0, len(passages), settings.batch_size):
                if cancel_requested():
                    raise JobCancelledError
                batch = passages[start : start + settings.batch_size]
                replies = ask([_request(chunk, settings) for chunk, _ in batch])
                asked += len(batch)
                for (chunk, split), reply in zip(batch, replies, strict=True):
                    pairs = parse_pairs(reply)[: settings.per_passage]
                    unreadable += not pairs
                    candidates += _candidates(chunk, split, pairs, first=len(candidates) + 1)
                candidates = remove_overlaps(candidates)
                kept = sum(c.rejected is None for c in candidates)
                if progress is not None:
                    progress(kept, settings.count, asked, len(passages))
                if kept >= settings.count:
                    break
    except JobCancelledError:
        if asked:  # keep what an hour of generating made
            save("cancelled")
        raise
    record = save("finished")
    sink(
        QuestionsGenerated(
            actor=actor,
            assistant_id=assistant_id,
            payload=QuestionsGeneratedPayload(
                generation_id=generation_id,
                model_id=resolved.model_id,
                passages=record.passages_asked,
                generated=record.generated,
                kept_train=record.kept.get("train", 0),
                kept_eval=record.kept.get("eval", 0),
            ),
        )
    )
    return record


def _request(chunk: Chunk, settings: QuestionSettings) -> EvalItem:
    return EvalItem(
        id=chunk.chunk_id,
        system=system_message(settings),
        prompt=instructions(chunk, settings.per_passage, settings),
        check="json",
    )


def _candidates(chunk: Chunk, split: Split, pairs: list[Pair], first: int) -> list[Candidate]:
    """The model's pairs for one passage, numbered from ``first`` and checked against
    what the model saw: the heading and the passage."""
    shown = f"{chunk.heading}\n{chunk.text}"
    return [
        Candidate(
            id=f"c{first + n}",
            split=split,
            question=pair.question,
            answer=pair.answer,
            document=chunk.document_name,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            rejected=check_pair(pair, shown),
        )
        for n, pair in enumerate(pairs)
    ]


def _write(folder: Path, record: GenerationRecord, candidates: list[Candidate]) -> GenerationRecord:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / CANDIDATES_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        for candidate in candidates:
            handle.write(candidate.model_dump_json() + "\n")
    write_model_json(folder / RECORD_FILE, record)
    return record


def read_generation(folder: Path) -> tuple[GenerationRecord, list[Candidate]]:
    record = GenerationRecord.model_validate_json((folder / RECORD_FILE).read_text("utf-8"))
    with (folder / CANDIDATES_FILE).open(encoding="utf-8") as handle:
        candidates = [Candidate.model_validate_json(line) for line in handle if line.strip()]
    return record, candidates


def list_generations(project: Project, assistant_id: str) -> list[GenerationRecord]:
    """The assistant's generations, newest first."""
    root = questions_dir(project, assistant_id)
    records = [
        GenerationRecord.model_validate_json((folder / RECORD_FILE).read_text("utf-8"))
        for folder in (root.iterdir() if root.is_dir() else [])
        if (folder / RECORD_FILE).is_file()
    ]
    return sorted(records, key=lambda r: r.created_at, reverse=True)
