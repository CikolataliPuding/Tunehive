"""Splitting documents into chunks that fit an embedding model and a prompt.

Chunks follow paragraph boundaries where possible, are about ``size`` characters
long, and overlap a little so a sentence cut at a border is still found. Every chunk
knows its document and page, so answers can cite where they come from. Splitting is
deterministic: the same document and settings always give the same chunks and IDs.

Logs are split into runs of whole lines instead (:func:`split_log`), and their chunks
cite a line range.
"""

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.knowledge.documents import Document

CHUNKING_ID = "paragraphs-v3"
"""Changes whenever splitting (or what is embedded) changes, so older indexes are seen
as out of date. v3: every chunk carries its document's heading."""
LOG_CHUNKING_ID = "log-lines-v1"
"""The same for logs. It is part of a knowledge version only when there are logs, so
adding log support left every other knowledge version as it was."""

LOG_SEGMENT_LINES = 40
"""At most this many lines in one log passage."""
LOG_OVERLAP_LINES = 2
"""Lines repeated at the start of the next passage (within ``overlap`` characters)."""
LOG_TIME_GAP = timedelta(minutes=10)
"""A quiet period this long between two time-stamped lines starts a new passage, so
one passage doesn't join two unrelated incidents."""
LOG_TIME_SEARCH = 80
"""Time stamps are looked for in this many characters at the start of a line."""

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
    chunks. Empty in indexes built before chunking v3, and for logs."""
    lines: tuple[int, int] | None = None
    """For logs: the first and last line of the file the passage comes from (1-based).
    ``None`` for other documents, and in indexes built before logs were read as logs."""

    @property
    def location(self) -> str:
        """Where in the document the passage is: "lines 120-180", or "p. 3"."""
        return location(self.page, self.lines)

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


def location(page: int, lines: tuple[int, int] | None) -> str:
    """ "lines 120-180", "line 7" or "p. 3": for prompts and the command line (English)."""
    if lines is None:
        return f"p. {page}"
    first, last = lines
    return f"line {first}" if first == last else f"lines {first}-{last}"


def chunk_document(document: Document, settings: ChunkSettings | None = None) -> list[Chunk]:
    settings = settings or ChunkSettings()
    if document.kind == "log":
        return _chunk_log(document, settings)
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


# --- logs ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LogSegment:
    text: str
    first: int
    """The file's line number of the first line, 1-based."""
    last: int


def _chunk_log(document: Document, settings: ChunkSettings) -> list[Chunk]:
    # A log's first lines are entries like any other, not a title: no heading.
    chunks: list[Chunk] = []
    for page in document.pages:
        for index, segment in enumerate(split_log(page.text, settings)):
            seed = f"{document.sha256}:{page.number}:{segment.first}:{index}:{segment.text}"
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(seed.encode("utf-8")).hexdigest()[:20],
                    document_sha256=document.sha256,
                    document_name=document.name,
                    page=page.number,
                    text=segment.text,
                    lines=(segment.first, segment.last),
                )
            )
    return chunks


def split_log(text: str, settings: ChunkSettings) -> list[LogSegment]:
    """Whole lines packed into passages of about ``settings.size`` characters and at
    most :data:`LOG_SEGMENT_LINES` lines; a quiet period (:data:`LOG_TIME_GAP`) starts a
    new passage. Line *n* of ``text`` is line *n* of the file. Blank lines are left out
    of the passages but counted. A line longer than a passage is split into parts that
    each cite that line."""
    packer = _LogPacker(settings)
    previous: datetime | None = None
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        moment = log_time(line)
        quiet = (
            moment is not None and previous is not None and abs(moment - previous) > LOG_TIME_GAP
        )
        previous = moment or previous
        packer.add(number, line, new_period=quiet)
    packer.close(carry=False)
    return packer.segments


class _LogPacker:
    def __init__(self, settings: ChunkSettings) -> None:
        self.size = settings.size
        self.overlap = min(settings.overlap, settings.size // 2)
        self.segments: list[LogSegment] = []
        self.lines: list[tuple[int, str]] = []
        self.chars = 0
        self.fresh = False
        """Whether ``lines`` has lines that are not just the previous passage's end."""

    def add(self, number: int, line: str, *, new_period: bool) -> None:
        if len(line) > self.size:
            self.close(carry=False)
            parts = _split_long(line, self.size)
            self.segments.extend(LogSegment(part, number, number) for part in parts)
            return
        if new_period:
            self.close(carry=False)
        elif self.chars + 1 + len(line) > self.size or len(self.lines) >= LOG_SEGMENT_LINES:
            self.close(carry=True)
            if self.chars + 1 + len(line) > self.size:
                self._keep([])
        self._keep([*self.lines, (number, line)])
        self.fresh = True

    def close(self, *, carry: bool) -> None:
        """End the current passage; with ``carry``, its last lines start the next one."""
        if self.fresh:
            text = "\n".join(line for _, line in self.lines)
            self.segments.append(LogSegment(text, self.lines[0][0], self.lines[-1][0]))
        self._keep(self._tail() if carry and self.fresh else [])
        self.fresh = False

    def _tail(self) -> list[tuple[int, str]]:
        tail: list[tuple[int, str]] = []
        chars = 0
        for number, line in reversed(self.lines[-LOG_OVERLAP_LINES:]):
            chars += len(line) + 1
            if chars > self.overlap:
                break
            tail.insert(0, (number, line))
        return tail

    def _keep(self, lines: list[tuple[int, str]]) -> None:
        self.lines = lines
        self.chars = sum(len(line) + 1 for _, line in lines)


MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH = "(" + "|".join(MONTHS) + ")"
_CLOCK = r"(\d{2}):(\d{2}):(\d{2})"
_TIME_FORMATS: tuple[tuple[re.Pattern[str], tuple[int, ...]], ...] = (
    # 2026-12-05T14:03:22, 2026-12-05 14:03:22 (ISO 8601, JSON logs)
    (re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ]" + _CLOCK), (1, 2, 3, 4, 5, 6)),
    # 05.12.2026 14:03:22, 5/12/2026 14:03:22 (day first, as in Turkey)
    (re.compile(r"(\d{1,2})[./](\d{1,2})[./](\d{4})[ T]" + _CLOCK), (3, 2, 1, 4, 5, 6)),
    # [05/Dec/2026:14:03:22 +0300] (web servers)
    (re.compile(r"(\d{2})/" + _MONTH + r"/(\d{4}):" + _CLOCK), (3, 2, 1, 4, 5, 6)),
    # Dec  5 14:03:22 (syslog, no year)
    (re.compile(r"\b" + _MONTH + r" {1,2}(\d{1,2}) " + _CLOCK), (0, 1, 2, 3, 4, 5)),
)
"""Time stamp patterns, and which groups are the year, month, day, hour, minute and
second (0: no year). Every quantifier is bounded, so matching never backtracks."""


def log_time(line: str) -> datetime | None:
    """The time stamp near the start of a log line, if it has a known one."""
    head = line[:LOG_TIME_SEARCH]
    for pattern, order in _TIME_FORMATS:
        match = pattern.search(head)
        if match is None:
            continue
        year, month, day, hour, minute, second = (match.group(i) if i else "2000" for i in order)
        number = MONTHS.index(month) + 1 if month in MONTHS else int(month)
        try:
            return datetime(int(year), number, int(day), int(hour), int(minute), int(second))
        except ValueError:  # 31.02.2026, or month first
            return None
    return None
