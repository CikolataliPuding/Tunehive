"""Finding the passages for a question and giving them to the model as context.

Evaluation and serving use the same code, so a version answers the way it was
evaluated. The passages go where a question's context goes in the training formats:
the instruction format's ``input``, or before the question in a chat message.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from tunehive.core.knowledge.base import Hit, IndexInfo, RetrievalSettings, VectorIndex
from tunehive.core.text import words

__all__ = ["RetrievalSettings", "Retriever", "Source", "context_text", "sources"]

Embedder = Callable[[Sequence[str]], list[list[float]]]

INSTRUCTION = (
    "Answer using only the numbered passages below. If they don't contain the answer, "
    "say that you don't know. Mention the passage numbers you used, like [1]."
)

CANDIDATES_PER_PASSAGE = 3
"""How many more hits than ``k`` are looked at, to replace near duplicates."""
NEAR_DUPLICATE = 0.8
"""Share of the shorter passage's words found in the other one."""


class Source(BaseModel):
    """Where part of an answer came from: shown to the user, never put in events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    document: str
    page: int
    score: float
    lines: tuple[int, int] | None = None
    """For logs: the first and last line of the passage in the file."""


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        embed: Embedder,
        settings: RetrievalSettings | None = None,
    ) -> None:
        self.index = index
        self.embed = embed
        self.settings = settings or index.info.retrieval_settings

    @property
    def info(self) -> IndexInfo:
        return self.index.info

    @classmethod
    def open(cls, index_dir: Path, settings: RetrievalSettings | None = None) -> "Retriever":
        """An index folder with its own embedding model (pinned, on the CPU)."""
        from tunehive.core.evaluation.embeddings import TransformerEmbedder
        from tunehive.core.knowledge.base import INDEX_FILE
        from tunehive.core.models.sources import ModelRef

        info = IndexInfo.model_validate_json((index_dir / INDEX_FILE).read_text(encoding="utf-8"))
        embedder = TransformerEmbedder(
            ModelRef(
                source="hf", ref=info.embedding_model_id, revision=info.embedding_model_revision
            )
        )
        return cls(VectorIndex(index_dir, info), embedder, settings)

    @property
    def not_found_answer(self) -> str:
        return self.index.info.not_found_answer

    def retrieve(self, question: str) -> list[Hit]:
        """The best passages, or none if even the best is too far from the question."""
        settings = self.settings
        wanted = settings.k * (CANDIDATES_PER_PASSAGE if settings.skip_near_duplicates else 1)
        hits = self.index.search(self.embed([question])[0], wanted)
        floor = self.index.info.min_score
        if not hits or (floor is not None and hits[0].score < floor):
            return []
        kept: list[Hit] = []
        kept_words: list[set[str]] = []
        used = 0
        for hit in hits:
            if len(kept) == settings.k:
                break
            if kept and used + len(hit.chunk.text) > settings.max_context_chars:
                break
            hit_words = set(words(hit.chunk.text))
            if settings.skip_near_duplicates and any(
                _overlap(hit_words, other) > NEAR_DUPLICATE for other in kept_words
            ):
                continue
            kept.append(hit)
            kept_words.append(hit_words)
            used += len(hit.chunk.text)
        return kept

    def context(self, question: str) -> tuple[str, list[Source]]:
        """The context text for a question and the sources it cites.

        Both are empty when the documents don't cover the question: then the answer is
        :attr:`not_found_answer`, without asking the model.
        """
        hits = self.retrieve(question)
        if not hits:
            return "", []
        return context_text(hits, self.info.answer_instruction or INSTRUCTION), sources(hits)


def context_text(hits: Sequence[Hit], instruction: str = INSTRUCTION) -> str:
    """Numbered passages with their document and page (or a log's lines), after the
    instruction, best first.

    Listing the best passage last (closest to the question) was tried and measured: on
    16 Turkish questions a fine-tuned 0.5B model passed 23% of checks instead of 46%.
    """
    blocks = [instruction]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        # The heading tells the model which report a passage is from, so it doesn't mix
        # up passages of similar documents.
        heading = f" {chunk.heading}" if chunk.heading else ""
        where = f"{chunk.document_name}, {chunk.location}"
        blocks.append(f"[{number}] ({where}){heading}\n{chunk.text}")
    return "\n\n".join(blocks)


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def sources(hits: Sequence[Hit]) -> list[Source]:
    return [
        Source(
            number=number,
            document=hit.chunk.document_name,
            page=hit.chunk.page,
            score=round(hit.score, 4),
            lines=hit.chunk.lines,
        )
        for number, hit in enumerate(hits, start=1)
    ]
