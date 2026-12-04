"""Splitting documents into chunks that fit an embedding model and a prompt.

Chunks follow paragraph boundaries where possible, are about ``size`` characters
long, and overlap a little so a sentence cut at a border is still found. Every chunk
knows its document and page, so answers can cite where they come from. Splitting is
deterministic: the same document and settings always give the same chunks and IDs.
"""

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.knowledge.documents import Document

CHUNKING_ID = "paragraphs-v3"
"""Changes whenever splitting (or what is embedded) changes, so older indexes are seen
as out of date. v3: every chunk carries its document's heading."""

HEADING_LINES = 4
HEADING_CHARS = 160


class ChunkSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    size: int = Field(default=900, ge=200, le=4000)
    """Target characters per chunk."""
    overlap: int = Field(default=150, ge=0, le=1000)


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    document_sha256: str
    document_name: str
    page: int
    text: str
    heading: str = ""
    """The start of the document's first page (its title block), shared by all of its
    chunks. Empty in indexes built before chunking v3."""

    @property
    def search_text(self) -> str:
        """What is embedded: the passage under its document's name and heading.

        A passage deep in a report rarely says which report it is ("Experiment 3"); the
        heading does. Measured on 9 questions over 31 Turkish/English lab reports: the
        passage with the answer was among the 8 best for 3 questions without it, 8 with.
        """
        title = Path(self.document_name).stem
        if self.heading:
            title = f"{title} — {self.heading}"
        return f"{title}\n\n{self.text}"


def document_heading(document: Document) -> str:
    """The first few non-trivial lines of the first page, joined: usually the title,
    or a report's course, number and name."""
    for page in document.pages:
        lines = [line.strip() for line in page.text.splitlines() if len(line.strip()) > 2]
        if lines:
            return " | ".join(lines[:HEADING_LINES])[:HEADING_CHARS].strip()
    return ""


def chunk_document(document: Document, settings: ChunkSettings | None = None) -> list[Chunk]:
    settings = settings or ChunkSettings()
    heading = document_heading(document)
    chunks: list[Chunk] = []
    for page in document.pages:
        for index, text in enumerate(split_text(page.text, settings)):
            seed = f"{document.sha256}:{page.number}:{index}:{text}"
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(seed.encode("utf-8")).hexdigest()[:20],
                    document_sha256=document.sha256,
                    document_name=document.name,
                    page=page.number,
                    text=text,
                    heading=heading,
                )
            )
    return chunks


def split_text(text: str, settings: ChunkSettings) -> list[str]:
    """Paragraphs packed into chunks of about ``settings.size`` characters."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= settings.size:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long(paragraph, settings.size))
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > settings.size:
            chunks.append(current)
            tail = _tail(current, settings.overlap)
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(paragraph: str, size: int) -> list[str]:
    """A paragraph longer than a chunk: split at sentence ends, then at spaces."""
    sentences = re.split(r"(?<=[.!?…])\s+", paragraph)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            head, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                parts.append(current)
                current = ""
            parts.append(head)
        if current and len(current) + 1 + len(sentence) > size:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def _tail(text: str, overlap: int) -> str:
    """The end of a chunk to repeat at the start of the next one.

    It starts at a sentence beginning if one is within twice ``overlap`` characters of
    the end (a passage should not open mid-sentence), else at a word boundary.
    """
    if overlap <= 0:
        return ""
    if len(text) <= overlap:
        return text
    window = text[-2 * overlap :]
    starts = [m.end() for m in re.finditer(r"(?<=[.!?…:;])\s+|\n+", window)]
    starts = [i for i in starts if i < len(window)]
    if starts:
        return window[starts[0] :].strip()
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
