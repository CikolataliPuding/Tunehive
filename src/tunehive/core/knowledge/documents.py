"""Reading documents as text, page by page: PDF, Word, plain text files and logs.

Everything is read locally. PDF pages that have no text but do have something drawn on
them (scanned pages) are read with OCR (:mod:`tunehive.core.knowledge.ocr`); each keeps
its page number, and the document records which pages were read that way.

Logs (``.log``, ``.out``, ``.jsonl``, a rotated ``app.log.1`` ...) are one page whose
lines stay where they were in the file, without colour codes, so a passage can cite
its line range.
"""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError
from tunehive.core.knowledge.ocr import OcrEngine, Progress

DocumentKind = Literal["pdf", "docx", "text", "log"]
TEXT_SUFFIXES = frozenset({".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".xml", ".ini"})
LOG_SUFFIXES = frozenset({".log", ".out", ".err", ".jsonl", ".ndjson"})
SUFFIXES: dict[str, DocumentKind] = {".pdf": "pdf", ".docx": "docx"}
SUFFIXES.update(dict.fromkeys(TEXT_SUFFIXES, "text"))
SUFFIXES.update(dict.fromkeys(LOG_SUFFIXES, "log"))
FILE_PATTERNS = (*(f"*{suffix}" for suffix in sorted(SUFFIXES)), "*.log.*")
"""For file dialogs: every suffix, and rotated logs (``app.log.1``)."""
MAX_DOCUMENT_BYTES = 200 * 1024 * 1024
MAX_LOG_BYTES = 20 * 1024 * 1024
"""A larger log makes tens of thousands of passages: indexing it takes hours on a CPU,
and most of it is noise for any one question. Adding the part that matters works better."""

ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?")
"""Terminal colour and cursor codes (CSI) and window titles (OSC). The character classes
don't overlap, so matching never backtracks."""


class Page(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    """1-based; plain text and Word files are one page."""
    text: str


OcrMode = OcrEngine | Literal["auto", "off"]
"""How scanned PDF pages are read: with this engine; ``"auto"``, with the installed
Tesseract (an error says how to install it when it is missing); or ``"off"``, not at all
(they stay empty)."""


class OcrRecord(BaseModel):
    """Which pages of a document were read with OCR, and by what."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: str
    """For example "tesseract 5.3.4"."""
    languages: str
    """Tesseract's language codes, for example "tur+eng"."""
    pages: list[int]
    """1-based page numbers."""


class Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    sha256: str
    kind: DocumentKind
    pages: list[Page]
    ocr: OcrRecord | None = None

    @property
    def characters(self) -> int:
        return sum(len(page.text) for page in self.pages)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_document(path: Path, ocr: OcrMode = "auto", progress: Progress | None = None) -> Document:
    """The text of a document. Raises ``TunehiveError`` with a plain message.

    ``progress(done, total)`` follows the scanned pages being read with OCR.
    """
    kind = document_kind(path.name)
    if kind is None:
        raise TunehiveError("knowledge.unsupported_format", suffix=path.suffix or path.name)
    if not path.is_file():
        raise TunehiveError("knowledge.file_not_found", name=path.name)
    size = path.stat().st_size
    if size > MAX_DOCUMENT_BYTES:
        raise TunehiveError("knowledge.too_large", name=path.name)
    if kind == "log" and size > MAX_LOG_BYTES:
        raise TunehiveError("knowledge.log_too_large", name=path.name, limit=MAX_LOG_BYTES >> 20)
    if kind == "pdf":
        pages = _read_pdf(path)
    elif kind == "docx":
        pages = [Page(number=1, text=_read_docx(path))]
    else:
        pages = [Page(number=1, text=_read_text(path, utf16=kind == "log"))]
    clean = clean_log if kind == "log" else clean_text
    pages = [Page(number=p.number, text=clean(p.text)) for p in pages]
    record = None
    if kind == "pdf" and ocr != "off":
        pages, record = _read_scanned_pages(path, pages, ocr, progress)
    if not any(page.text.strip() for page in pages):
        key = "knowledge.no_text_pdf" if kind == "pdf" else "knowledge.empty"
        raise TunehiveError(key, name=path.name)
    return Document(name=path.name, sha256=file_sha256(path), kind=kind, pages=pages, ocr=record)


def document_kind(name: str) -> DocumentKind | None:
    """What a file is read as, by its name; ``None`` if it can't be added."""
    suffixes = [suffix.lower() for suffix in Path(name).suffixes]
    if not suffixes:
        return None
    kind = SUFFIXES.get(suffixes[-1])
    if kind is None and len(suffixes) > 1 and _is_rotation(suffixes[-1]):
        kind = "log" if suffixes[-2] in LOG_SUFFIXES else None
    return kind


def document_suffix(name: str) -> str:
    """The suffix a copy of the file keeps: a rotated ``app.log.3`` is kept as ``.log``."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES and document_kind(name) == "log":
        return Path(Path(name).stem).suffix.lower()
    return suffix


def _is_rotation(suffix: str) -> bool:
    """``.1``, ``.12`` or a date like ``.2026-12-05``: the end of a rotated log's name."""
    rest = suffix[1:]
    return any(c.isdigit() for c in rest) and all(c.isdigit() or c in "-_" for c in rest)


def _read_scanned_pages(
    path: Path,
    pages: list[Page],
    ocr: OcrEngine | Literal["auto"],
    progress: Progress | None,
) -> tuple[list[Page], OcrRecord | None]:
    """Fill in the pages that have no text but are not blank, with OCR."""
    from pypdfium2 import PdfiumError

    from tunehive.core.knowledge import ocr as ocr_module

    empty = [page.number for page in pages if not page.text]
    if not empty:
        return pages, None
    try:
        blank = ocr_module.blank_pages(path, empty)
        scanned = [number for number in empty if number not in blank]
        if not scanned:
            return pages, None
        engine = ocr_module.default_engine() if ocr == "auto" else ocr
        if engine is None:
            raise TunehiveError("knowledge.ocr_missing", name=path.name)
        texts = ocr_module.ocr_pages(path, scanned, engine, progress)
    except PdfiumError as exc:
        raise TunehiveError("knowledge.unreadable", name=path.name) from exc
    read = [
        Page(number=p.number, text=clean_text(texts[p.number])) if p.number in texts else p
        for p in pages
    ]
    record = OcrRecord(engine=engine.description, languages=engine.languages, pages=scanned)
    return read, record


def clean_text(text: str) -> str:
    """NFC, no control characters, at most one blank line in a row."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned: list[str] = []
    for line in lines:
        if not line and cleaned and not cleaned[-1]:
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def clean_log(text: str) -> str:
    """A log's lines, one for one: line *n* of the result is line *n* of the file.

    Colour codes, NUL bytes and other control characters go; blank lines stay (so line
    numbers don't move), except at the end.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_clean_log_line(line) for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _clean_log_line(line: str) -> str:
    line = unicodedata.normalize("NFC", ANSI_ESCAPE.sub("", line))
    return "".join(ch for ch in line if ch == "\t" or unicodedata.category(ch)[0] != "C").rstrip()


def _read_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise TunehiveError("knowledge.encrypted_pdf", name=path.name)
        return [
            Page(number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    except TunehiveError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise TunehiveError("knowledge.unreadable", name=path.name) from exc


def _read_docx(path: Path) -> str:
    import docx
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = docx.Document(str(path))
    except (PackageNotFoundError, ValueError, KeyError, OSError) as exc:
        raise TunehiveError("knowledge.unreadable", name=path.name) from exc
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n\n".join(part for part in parts if part.strip())


def _read_text(path: Path, *, utf16: bool = False) -> str:
    """UTF-8, else Turkish Windows (cp1254); with ``utf16``, also UTF-16 with a byte
    order mark, which Windows PowerShell writes when output is redirected to a file."""
    data = path.read_bytes()
    if utf16 and data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise TunehiveError("knowledge.unreadable", name=path.name) from exc
    for encoding in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise TunehiveError("knowledge.unreadable", name=path.name)  # pragma: no cover
