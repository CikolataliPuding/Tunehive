"""Reading documents as text, page by page: PDF, Word, and plain text files.

Everything is read locally. A PDF made of scanned images has no text to read; that
is reported plainly (reading text from images, OCR, comes later).
"""

import hashlib
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError

DocumentKind = Literal["pdf", "docx", "text"]
TEXT_SUFFIXES = frozenset({".txt", ".md", ".log", ".csv", ".json", ".yaml", ".yml", ".xml", ".ini"})
SUFFIXES: dict[str, DocumentKind] = {".pdf": "pdf", ".docx": "docx"}
SUFFIXES.update(dict.fromkeys(TEXT_SUFFIXES, "text"))
MAX_DOCUMENT_BYTES = 200 * 1024 * 1024


class Page(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    """1-based; plain text and Word files are one page."""
    text: str


class Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    sha256: str
    kind: DocumentKind
    pages: list[Page]

    @property
    def characters(self) -> int:
        return sum(len(page.text) for page in self.pages)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_document(path: Path) -> Document:
    """The text of a document. Raises ``TunehiveError`` with a plain message."""
    kind = SUFFIXES.get(path.suffix.lower())
    if kind is None:
        raise TunehiveError("knowledge.unsupported_format", suffix=path.suffix or path.name)
    if not path.is_file():
        raise TunehiveError("knowledge.file_not_found", name=path.name)
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise TunehiveError("knowledge.too_large", name=path.name)
    if kind == "pdf":
        pages = _read_pdf(path)
    elif kind == "docx":
        pages = [Page(number=1, text=_read_docx(path))]
    else:
        pages = [Page(number=1, text=_read_text(path))]
    pages = [Page(number=p.number, text=clean_text(p.text)) for p in pages]
    if not any(page.text.strip() for page in pages):
        key = "knowledge.no_text_pdf" if kind == "pdf" else "knowledge.empty"
        raise TunehiveError(key, name=path.name)
    return Document(name=path.name, sha256=file_sha256(path), kind=kind, pages=pages)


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


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise TunehiveError("knowledge.unreadable", name=path.name)  # pragma: no cover
