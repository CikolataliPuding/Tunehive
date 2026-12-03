"""Finding the passages for a question and giving them to the model as context.

Evaluation and serving use the same code, so a version answers the way it was
evaluated. The passages go where a question's context goes in the training formats:
the instruction format's ``input``, or before the question in a chat message.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.knowledge.base import Hit, IndexInfo, VectorIndex

Embedder = Callable[[Sequence[str]], list[list[float]]]

INSTRUCTION = (
    "Answer using only the numbered passages below. If they don't contain the answer, "
    "say that you don't know. Mention the passage numbers you used, like [1]."
)


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(default=4, ge=1, le=20)
    max_context_chars: int = Field(default=3500, ge=500, le=50_000)
    """Passages beyond this many characters are left out (the prompt must fit)."""


class Source(BaseModel):
    """Where part of an answer came from: shown to the user, never put in events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    document: str
    page: int
    score: float


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        embed: Embedder,
        settings: RetrievalSettings | None = None,
    ) -> None:
        self.index = index
        self.embed = embed
        self.settings = settings or RetrievalSettings()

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
        hits = self.index.search(self.embed([question])[0], self.settings.k)
        floor = self.index.info.min_score
        if not hits or (floor is not None and hits[0].score < floor):
            return []
        kept: list[Hit] = []
        used = 0
        for hit in hits:
            if kept and used + len(hit.chunk.text) > self.settings.max_context_chars:
                break
            kept.append(hit)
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
        return context_text(hits), sources(hits)


def context_text(hits: Sequence[Hit]) -> str:
    """Numbered passages with their document and page, after the instruction, best first.

    Listing the best passage last (closest to the question) was tried and measured: on
    16 Turkish questions a fine-tuned 0.5B model passed 23% of checks instead of 46%.
    """
    blocks = [INSTRUCTION]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        blocks.append(f"[{number}] ({chunk.document_name}, p. {chunk.page})\n{chunk.text}")
    return "\n\n".join(blocks)


def sources(hits: Sequence[Hit]) -> list[Source]:
    return [
        Source(
            number=number,
            document=hit.chunk.document_name,
            page=hit.chunk.page,
            score=round(hit.score, 4),
        )
        for number, hit in enumerate(hits, start=1)
    ]
