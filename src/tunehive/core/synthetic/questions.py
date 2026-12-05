"""Question and answer pairs written by a local model from an assistant's documents.

This module is the model-free part: which passages are used, what the model is asked,
how its reply is read, and which pairs are kept. :mod:`.run` adds the model.

Rules that keep the pairs useful:

* **Deterministic passages.** Passages are taken in an order fixed by a hash of their
  ID and the seed, spread over the documents, so the same documents and settings ask
  about the same passages.
* **Training and evaluation never share a passage.** Each passage goes to one side by
  its hash; a training passage that repeats an evaluation passage (the same report
  saved as DOCX and PDF) is not used. A training question that is also an evaluation
  question (after normalization) is dropped.
* **Answers must come from the passage.** Every number in an answer must appear in the
  passage, and most of its words too; otherwise the pair is kept out as a likely
  invention, with the reason recorded.
* Nothing is used before a person approves it: every pair starts as ``pending``.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tunehive.core.knowledge.chunking import Chunk
from tunehive.core.templates import TaskTemplate
from tunehive.core.text import normalize_text, words

PROMPT_ID = "qa-v2"
"""Changes whenever the instructions to the model change. v2: ask about the content,
never about the document's name, course, authors or references (v1 on 16 lab report
passages: 6 of 32 pairs were such questions)."""

SYSTEM = (
    "You write question and answer pairs from documents. They are used to train and "
    "test an assistant that answers from these documents."
)
INSTRUCTIONS = "\n".join(
    [
        'Below is a passage from the document "{document}"{heading}.',
        "",
        "Write {count} questions that this passage answers, each with its answer.",
        "- A question must make sense to someone who has not seen the passage: name the "
        "document, report or experiment it is about when that matters.",
        "- The answer must be stated in the passage. Copy names, numbers and units exactly. "
        "Keep it short: one or two sentences.",
        "- Ask about the content: results, values, methods, reasons, definitions. Never ask "
        "about the document's name, the course, the authors, references or citations.{focus}",
        "- Write the questions and answers in the language of the passage.",
        '- Reply with JSON only, a list like: [{{"question": "...", "answer": "..."}}]',
        "",
        "Passage:",
        '"""',
        "{text}",
        '"""',
    ]
)

PROMPTS = {PROMPT_ID: (SYSTEM, INSTRUCTIONS)}
"""Every question-writing prompt by ID: (system message, instructions). A task template
names one; ``{focus}`` in the instructions is where its focus rules go."""

Split = Literal["train", "eval"]
Rejection = Literal[
    "too_short",
    "too_long",
    "needs_context",
    "about_sources",
    "number_not_in_passage",
    "not_in_passage",
    "duplicate",
    "same_as_eval",
]
Review = Literal["pending", "approved", "rejected"]

MIN_QUESTION_CHARS = 8
MAX_QUESTION_CHARS = 300
MAX_ANSWER_CHARS = 600
MIN_WORD_SHARE = 0.6
"""Share of an answer's words (3+ letters) that must appear in its passage."""
STEM = 5
"""Words match on their first five letters, so Turkish suffixes don't hide a match
('basıncı' and 'basınç' do; it is the usual first step of Turkish search stemming)."""
NEAR_DUPLICATE = 0.8

_NEEDS_CONTEXT = re.compile(
    r"\b(this|the) (passage|text|document|report|table|figure|graph)\b"
    r"|\b(this|the) (experiment|study|lab)\b(?! \d)"
    r"|\b(bu|şu) (deney|belge|rapor|metin|tablo|grafik|çalışma)"
    r"|\b(metinde|pasajda|belgede|tabloda|yukarıda)\b",
    re.IGNORECASE,
)
"""A question that only makes sense next to its passage ("What is the purpose of this
experiment?"): asked later without it, nobody knows which one."""
_ABOUT_SOURCES = re.compile(
    r"\b(references?|citations?|cited|edition|authors?|publisher|wrote the|written by)\b"
    r"|\bname of the (laboratory|lab|course|document|file|university|department)\b"
    r"|\b(kaynak(ça|çada|larda)?|atıf|baskı(sı)?|yazar(ı|lar)?|yayınev)"
    r"|\b(laboratuvar|ders|belge|dosya)(ın|in|un|ün)? ad(ı|ını)\b",
    re.IGNORECASE,
)
"""A question about who wrote what or what something is called, not about the content
("Who wrote the book 'Physical chemistry'?"). Small models write many of these despite
being told not to: 4 of 21 kept pairs from 1.5B on lab reports."""
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
FENCE = "```"
_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


class QuestionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(default=50, ge=1, le=5000)
    """How many pairs to keep. Generation stops once this many passed the checks."""
    per_passage: int = Field(default=3, ge=1, le=10)
    eval_share: float = Field(default=0.2, ge=0.0, le=1.0)
    """Share of passages whose pairs become evaluation questions instead of training."""
    seed: int = 0
    min_passage_chars: int = Field(default=200, ge=0)
    """Shorter passages (a title, a table header) rarely make good questions."""
    max_new_tokens: int = Field(default=600, ge=64, le=4096)
    batch_size: int = Field(default=4, ge=1, le=64)
    prompt_id: str = PROMPT_ID
    """Which of :data:`PROMPTS` asks the model."""
    focus: tuple[str, ...] = Field(default=(), max_length=5)
    """What to ask about, from the assistant's task template; added to the prompt's
    rules."""

    @field_validator("prompt_id")
    @classmethod
    def _known_prompt(cls, value: str) -> str:
        if value not in PROMPTS:
            raise ValueError(f"unknown question prompt {value!r}")
        return value


def template_settings(template: TaskTemplate | None, **values: object) -> QuestionSettings:
    """Question settings with the prompt and focus of an assistant's task template."""
    if template is not None:
        values.setdefault("prompt_id", template.questions.prompt_id)
        values.setdefault("focus", template.questions.focus)
    return QuestionSettings.model_validate(values)


class Pair(BaseModel):
    """One question and answer as the model wrote it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    question: str
    answer: str


class Candidate(BaseModel):
    """A pair with where it came from and what the checks and the reviewer said."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    split: Split
    question: str
    answer: str
    document: str
    page: int
    chunk_id: str
    rejected: Rejection | None = None
    """Why the checks kept it out; None when it passed them."""
    review: Review = "pending"
    reviewed_by: str | None = None
    """The user ID of whoever approved, rejected or edited it."""
    original_question: str | None = None
    original_answer: str | None = None
    """What the model wrote, when a person changed it."""


# --- passages ------------------------------------------------------------------------


def _rank(seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16)


def passage_split(chunk: Chunk, settings: QuestionSettings) -> Split:
    """Which side a passage's pairs go to: fixed by its ID and the seed."""
    fraction = _rank(settings.seed, "split:" + chunk.chunk_id) / float(1 << 64)
    return "eval" if fraction < settings.eval_share else "train"


def order_passages(
    chunks: Sequence[Chunk], settings: QuestionSettings
) -> list[tuple[Chunk, Split]]:
    """The passages to ask about, in the order to ask, each with its side.

    Documents take turns (in a seeded order) so the first questions cover many
    documents; within a document, passages come in a seeded order too.
    """
    usable = [c for c in chunks if len(c.text.strip()) >= settings.min_passage_chars]
    sides = {c.chunk_id: passage_split(c, settings) for c in usable}
    eval_words = [set(words(c.text)) for c in usable if sides[c.chunk_id] == "eval"]
    by_document: dict[str, list[Chunk]] = {}
    for chunk in usable:
        if sides[chunk.chunk_id] == "train" and any(
            _overlap(set(words(chunk.text)), other) > NEAR_DUPLICATE for other in eval_words
        ):
            continue  # it repeats an evaluation passage: its questions would leak
        by_document.setdefault(chunk.document_sha256, []).append(chunk)
    queues = [
        sorted(group, key=lambda c: _rank(settings.seed, c.chunk_id))
        for _, group in sorted(by_document.items(), key=lambda i: _rank(settings.seed, i[0]))
    ]
    ordered: list[tuple[Chunk, Split]] = []
    while any(queues):
        for queue in queues:
            if queue:
                chunk = queue.pop(0)
                ordered.append((chunk, sides[chunk.chunk_id]))
    return ordered


# --- asking and reading ----------------------------------------------------------------


def instructions(chunk: Chunk, count: int, settings: QuestionSettings | None = None) -> str:
    settings = settings or QuestionSettings()
    heading = f" ({chunk.heading})" if chunk.heading else ""
    focus = "".join(f"\n- {rule}" for rule in settings.focus)
    return PROMPTS[settings.prompt_id][1].format(
        document=chunk.document_name, heading=heading, count=count, text=chunk.text, focus=focus
    )


def system_message(settings: QuestionSettings) -> str:
    return PROMPTS[settings.prompt_id][0]


def parse_pairs(reply: str) -> list[Pair]:
    """The pairs in a model's reply: a JSON list, possibly in a code fence or with text
    around it; failing that, every JSON object in it. Unusable entries are skipped."""
    text = _without_fence(reply.strip())
    start, end = text.find("["), text.rfind("]")
    items: list[object] = []
    if 0 <= start < end:
        try:
            loaded = json.loads(text[start : end + 1])
            items = loaded if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            items = []
    if not items:
        for match in _OBJECT.finditer(text):
            try:
                items.append(json.loads(match.group(0)))
            except json.JSONDecodeError:
                continue
    pairs: list[Pair] = []
    for item in items:
        try:
            pair = Pair.model_validate(item)
        except ValidationError:
            continue
        pairs.append(Pair(question=pair.question.strip(), answer=pair.answer.strip()))
    return pairs


def _without_fence(text: str) -> str:
    """A reply without a Markdown code fence around it (```json ... ```)."""
    if text.startswith(FENCE):
        first_line_end = text.find("\n")
        text = text[first_line_end + 1 :] if first_line_end >= 0 else ""
    if text.endswith(FENCE):
        text = text[: -len(FENCE)]
    return text.strip()


# --- checks ----------------------------------------------------------------------------


def numbers(text: str) -> set[str]:
    """Numbers as written, with a decimal comma read as a point ('24,16' is '24.16')."""
    return {n.replace(",", ".").rstrip(".") for n in _NUMBER.findall(text)}


def _stems(text: str) -> set[str]:
    return {w[:STEM] for w in words(text) if len(w) >= 3}


def check_pair(pair: Pair, passage: str) -> Rejection | None:
    """Why a pair can't be used as it is, or None when it passes.

    ``passage`` is everything the model was shown: the passage and its heading.
    """
    if len(pair.question) < MIN_QUESTION_CHARS or not pair.answer:
        return "too_short"
    if len(pair.question) > MAX_QUESTION_CHARS or len(pair.answer) > MAX_ANSWER_CHARS:
        return "too_long"
    question = normalize_text(pair.question)
    if _NEEDS_CONTEXT.search(question):
        return "needs_context"
    if _ABOUT_SOURCES.search(question):
        return "about_sources"
    if not numbers(pair.answer) <= numbers(passage):
        return "number_not_in_passage"
    answer_stems = _stems(pair.answer)
    if answer_stems:
        share = len(answer_stems & _stems(passage)) / len(answer_stems)
        if share < MIN_WORD_SHARE:
            return "not_in_passage"
    return None


def question_key(question: str) -> str:
    return normalize_text(question).rstrip("?.! ")


def remove_overlaps(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Mark repeated questions, and training questions that are also evaluation
    questions (the eval set must never test what was trained)."""
    candidates = list(candidates)
    eval_keys = {
        question_key(c.question) for c in candidates if c.split == "eval" and c.rejected is None
    }
    seen: set[str] = set()
    result: list[Candidate] = []
    for candidate in candidates:
        key = question_key(candidate.question)
        reason: Rejection | None = candidate.rejected
        if reason is None:
            if candidate.split == "train" and key in eval_keys:
                reason = "same_as_eval"
            elif key in seen:
                reason = "duplicate"
            else:
                seen.add(key)
        result.append(candidate.model_copy(update={"rejected": reason}))
    return result


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))
