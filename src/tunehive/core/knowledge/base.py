"""An assistant's knowledge base: its documents and a search index over them.

Layout, inside ``assistants/<id>/knowledge/``::

    knowledge.json          the documents (name, hash, pages, chunks) and settings
    documents/<sha256>.<ext> a copy of every document, by content hash
    documents/<sha256>.text.json  its text, for documents read with OCR (slow to repeat)
    index/index.json        what the index was built from (knowledge version, model)
    index/chunks.jsonl      the chunks, in index order
    index/vectors.safetensors  one normalized embedding per chunk

The *knowledge version* is derived from the documents' hashes, the chunk settings and
the embedding model, like a dataset version: the same documents with the same
settings are always the same knowledge version. A version of the assistant records it.

Search is exact cosine similarity over all chunks, which is fast for thousands of
pages. A larger store (LanceDB, Qdrant) can replace :class:`VectorIndex` later.
"""

import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json, write_text_atomic
from tunehive.core.knowledge.chunking import (
    CHUNKING_ID,
    LOG_CHUNKING_ID,
    Chunk,
    ChunkSettings,
    chunk_document,
)
from tunehive.core.knowledge.documents import (
    Document,
    DocumentKind,
    OcrMode,
    OcrRecord,
    document_kind,
    document_suffix,
    file_sha256,
    read_document,
)
from tunehive.core.knowledge.ocr import Progress
from tunehive.core.privacy.masking import MaskingProfile, ScanReport, TextMasker, scan_rows

KNOWLEDGE_DIR = "knowledge"
MANIFEST = "knowledge.json"
DOCUMENTS = "documents"
INDEX = "index"
INDEX_FILE = "index.json"
CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.safetensors"
EMBED_BATCH = 32

Embedder = Callable[[Sequence[str]], list[list[float]]]


class DocumentEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    name: str
    kind: DocumentKind
    """Logs added before they were read as logs say "text" until the next indexing."""
    file: str
    """The copy's file name inside ``documents/``."""
    pages: int
    characters: int
    chunks: int
    added_at: AwareDatetime
    added_by: str
    ocr: OcrRecord | None = None
    """Set when scanned pages were read with OCR: which pages, and by what."""


DEFAULT_MIN_SCORE = 0.23
"""Measured with the default embedding model on Turkish questions: every question the
documents answered scored at least 0.24, and 11 of 14 unrelated ones scored below 0.23.
Questions close to the documents' topic can still pass; the prompt then asks the model
to say it doesn't know.

Measuring the floor per document set against everyday questions was tried: on 16
Turkish general-knowledge passages it refused 2 of 16 real questions (everyday
questions match such documents well), and on lab reports it changed nothing."""

NOT_FOUND_ANSWER = "I couldn't find the answer to this in the documents."


class RetrievalSettings(BaseModel):
    """How many passages a question gets. Stored with the index, so a version answers
    the way it was evaluated even after the defaults change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(default=8, ge=1, le=20)
    max_context_chars: int = Field(default=5000, ge=500, le=50_000)
    """Passages beyond this many characters are left out (the prompt must fit)."""
    skip_near_duplicates: bool = True
    """Leave out a passage that repeats one already chosen (the same report saved as both
    DOCX and PDF, say), so the room goes to different passages."""


LEGACY_RETRIEVAL = RetrievalSettings(k=4, max_context_chars=3500, skip_near_duplicates=False)
"""What indexes built before the settings were stored with them used."""


class KnowledgeManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    chunking: ChunkSettings = Field(default_factory=ChunkSettings)
    documents: list[DocumentEntry] = Field(default_factory=list)
    masking: MaskingProfile | None = None
    """Personal data to mask in the passages before they are indexed, searched, shown to
    a model or used to write questions. The document copies stay as they were added."""


class IndexInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1, 2] = 2
    """2: chunks carry headings, and ``retrieval`` is stored."""
    knowledge_version_id: str
    embedding_model_id: str
    embedding_model_revision: str | None
    chunking_id: str
    documents: int
    chunks: int
    dimensions: int
    built_at: AwareDatetime
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    """Below this best-passage score the assistant says it doesn't know (None: never)."""
    not_found_answer: str = Field(default=NOT_FOUND_ANSWER, min_length=1, max_length=500)
    """What the assistant answers then, in the organization's own words."""
    retrieval: RetrievalSettings | None = None
    """None in indexes from before format 2: they use :data:`LEGACY_RETRIEVAL`."""
    answer_instruction: str | None = Field(default=None, min_length=1, max_length=2000)
    """The instruction in front of the passages, set by the assistant's task template;
    None: Tunehive's default (``retrieval.INSTRUCTION``)."""
    masking_profile: str | None = None
    """The masking profile's name when the passages were masked (None: not masked)."""
    masking_profile_sha256: str | None = None
    masked: dict[str, int] | None = None
    """Values masked in the passages, per detector."""
    removed_passages: int | None = None
    """Passages left out because the profile says so."""

    @property
    def retrieval_settings(self) -> RetrievalSettings:
        return self.retrieval or LEGACY_RETRIEVAL


OPTIONAL_INDEX_FIELDS = (
    "answer_instruction",
    "masking_profile",
    "masking_profile_sha256",
    "masked",
    "removed_passages",
)


class Hit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float


def knowledge_version_id(
    document_hashes: Sequence[str],
    chunking: ChunkSettings,
    embedding_model_id: str,
    embedding_model_revision: str | None,
    *,
    logs: bool = False,
    masking_sha256: str | None = None,
) -> str:
    """``logs``: some of the documents are logs, which are split their own way.
    ``masking_sha256``: the passages are masked with this profile (the same documents
    masked differently are different knowledge)."""
    splitting: list[object] = [CHUNKING_ID, chunking.model_dump()]
    if logs:
        splitting.append(LOG_CHUNKING_ID)
    parts: dict[str, object] = {
        "documents": sorted(document_hashes),
        "chunking": splitting,
        "embedding": [embedding_model_id, embedding_model_revision],
    }
    if masking_sha256 is not None:  # unmasked knowledge keeps the ID it always had
        parts["masking"] = masking_sha256
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _has_logs(manifest: "KnowledgeManifest") -> bool:
    """By the copies' names, so logs added when they were still read as text count."""
    return any(document_kind(d.file) == "log" for d in manifest.documents)


def _version_id(manifest: "KnowledgeManifest", model_id: str, revision: str | None) -> str:
    return knowledge_version_id(
        [d.sha256 for d in manifest.documents],
        manifest.chunking,
        model_id,
        revision,
        logs=_has_logs(manifest),
        masking_sha256=manifest.masking.sha256() if manifest.masking is not None else None,
    )


class MaskedPassages(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunks: list[Chunk]
    masked: dict[str, int]
    """Values masked in the passages' text, per detector (headings repeat them)."""
    removed: int
    """Passages left out."""


def mask_passages(chunks: Sequence[Chunk], profile: MaskingProfile) -> MaskedPassages:
    """The passages with the profile applied: values masked in their text and heading,
    and a passage whose text holds a value to leave out removed. A numbered stand-in is
    the same across all documents."""
    masker = TextMasker(profile.model_copy(update={"columns": None}))
    out: list[Chunk] = []
    removed = 0
    for chunk in chunks:
        if masker.removing([chunk.text]) is not None:
            removed += 1
            continue
        update = {
            "text": masker.mask(chunk.text),
            "heading": masker.mask(chunk.heading, count=False),
        }
        out.append(chunk.model_copy(update=update))
    return MaskedPassages(chunks=out, masked=dict(masker.masked), removed=removed)


def _with_location(report: ScanReport, chunks: Sequence[Chunk]) -> ScanReport:
    """The report with each example's field naming its document and page (or lines)."""

    def where(row: int) -> str:
        return f"{chunks[row].document_name}, {chunks[row].location}"

    detectors = [
        scan.model_copy(
            update={
                "examples": [e.model_copy(update={"field": where(e.row)}) for e in scan.examples]
            }
        )
        for scan in report.detectors
    ]
    return report.model_copy(update={"detectors": detectors, "columns": []})


class KnowledgeBase:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    # --- documents ------------------------------------------------------------------------

    def manifest(self) -> KnowledgeManifest:
        path = self.folder / MANIFEST
        if not path.is_file():
            return KnowledgeManifest()
        return KnowledgeManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def documents(self) -> list[DocumentEntry]:
        return self.manifest().documents

    def add(
        self,
        path: Path,
        actor: str,
        now: datetime | None = None,
        *,
        ocr: OcrMode = "auto",
        progress: Progress | None = None,
    ) -> tuple[DocumentEntry, bool]:
        """Add a document (a copy is kept); returns its entry and whether it is new.

        Scanned PDF pages are read with ``ocr``; ``progress(done, total)`` follows them.
        """
        manifest = self.manifest()
        if path.is_file():
            sha256 = file_sha256(path)
            existing = next((d for d in manifest.documents if d.sha256 == sha256), None)
            if existing is not None:  # don't read (or OCR) it again
                return existing, False
        document = read_document(path, ocr, progress)
        chunks = chunk_document(document, manifest.chunking)
        copy_name = f"{document.sha256}{document_suffix(path.name)}"
        (self.folder / DOCUMENTS).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, self.folder / DOCUMENTS / copy_name)
        if document.ocr is not None:
            write_model_json(self._text_file(document.sha256), document)
        entry = DocumentEntry(
            sha256=document.sha256,
            name=document.name,
            kind=document.kind,
            file=copy_name,
            pages=len(document.pages),
            characters=document.characters,
            chunks=len(chunks),
            added_at=now or datetime.now(UTC),
            added_by=actor,
            ocr=document.ocr,
        )
        self._save(manifest.model_copy(update={"documents": [*manifest.documents, entry]}))
        return entry, True

    def remove(self, name_or_sha: str) -> DocumentEntry:
        manifest = self.manifest()
        entry = next(
            (
                d
                for d in manifest.documents
                if name_or_sha in (d.sha256, d.name) or d.sha256.startswith(name_or_sha)
            ),
            None,
        )
        if entry is None or len(name_or_sha) < 6:
            raise TunehiveError("knowledge.document_not_found", name=name_or_sha)
        remaining = [d for d in manifest.documents if d.sha256 != entry.sha256]
        self._save(manifest.model_copy(update={"documents": remaining}))
        (self.folder / DOCUMENTS / entry.file).unlink(missing_ok=True)
        self._text_file(entry.sha256).unlink(missing_ok=True)
        return entry

    def chunks(self) -> list[Chunk]:
        """All chunks of all documents, in document order, masked as the knowledge's
        masking profile says: what indexing, search and question writing use."""
        return self.masked_chunks().chunks

    def masked_chunks(self) -> MaskedPassages:
        manifest = self.manifest()
        raw = self.raw_chunks()
        if manifest.masking is None:
            return MaskedPassages(chunks=raw, masked={}, removed=0)
        return mask_passages(raw, manifest.masking)

    def raw_chunks(self) -> list[Chunk]:
        """All chunks of all documents as they were read, in document order."""
        manifest = self.manifest()
        chunks: list[Chunk] = []
        for entry in manifest.documents:
            document = self._read(entry).model_copy(update={"name": entry.name})
            chunks.extend(chunk_document(document, manifest.chunking))
        return chunks

    # --- personal data --------------------------------------------------------------------

    def masking(self) -> MaskingProfile | None:
        return self.manifest().masking

    def set_masking(self, profile: MaskingProfile | None) -> None:
        """Mask the passages with ``profile`` from the next indexing on (None: stop).
        The index is out of date until it is built again."""
        if profile is not None:
            profile = profile.model_copy(update={"columns": None})
            TextMasker(profile)  # refuses a profile that can't be used
        self._save(self.manifest().model_copy(update={"masking": profile}))

    def scan(self, profile: MaskingProfile) -> ScanReport:
        """What ``profile`` finds in the passages as they were read; changes nothing."""
        chunks = self.raw_chunks()
        rows = [{"text": c.text} for c in chunks]
        report = scan_rows(rows, profile.model_copy(update={"columns": None}))
        return _with_location(report, chunks)

    def _read(self, entry: DocumentEntry) -> Document:
        """A document's text as it was read when added: OCR text comes from its saved
        copy, so indexing never repeats OCR (or reads pages a newer engine would)."""
        saved = self._text_file(entry.sha256)
        if entry.ocr is not None and saved.is_file():
            return Document.model_validate_json(saved.read_text(encoding="utf-8"))
        copy = self.folder / DOCUMENTS / entry.file
        return read_document(copy, "auto" if entry.ocr is not None else "off")

    # --- the index ------------------------------------------------------------------------

    def index_info(self) -> IndexInfo | None:
        path = self.folder / INDEX / INDEX_FILE
        if not path.is_file():
            return None
        return IndexInfo.model_validate_json(path.read_text(encoding="utf-8"))

    def is_current(self, model_id: str, revision: str | None) -> bool:
        """Whether the index matches the documents and the embedding model."""
        info = self.index_info()
        expected = _version_id(self.manifest(), model_id, revision)
        return info is not None and info.knowledge_version_id == expected

    def build_index(
        self,
        embed: Embedder,
        model_id: str,
        revision: str | None,
        progress: Callable[[int, int], None] | None = None,
        *,
        min_score: float | None = DEFAULT_MIN_SCORE,
        not_found_answer: str = NOT_FOUND_ANSWER,
        retrieval: RetrievalSettings | None = None,
        answer_instruction: str | None = None,
    ) -> IndexInfo:
        """Embed every chunk and write the index; returns what it was built from.

        ``min_score`` and ``not_found_answer`` decide when and how the assistant says it
        doesn't know; they travel with the index into every version made from it, like
        ``retrieval`` and ``answer_instruction`` (how the model is asked to answer).
        """
        import numpy as np
        from safetensors.numpy import save_file

        manifest = self.manifest()
        if not manifest.documents:
            raise TunehiveError("knowledge.no_documents")
        passages = self.masked_chunks()
        chunks = passages.chunks
        if not chunks:
            raise TunehiveError("knowledge.all_passages_removed")
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[start : start + EMBED_BATCH]
            vectors.extend(embed([c.search_text for c in batch]))
            if progress is not None:
                progress(min(start + EMBED_BATCH, len(chunks)), len(chunks))
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.clip(norms, 1e-12, None)

        staging = self.folder / f"{INDEX}.new"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        save_file({"vectors": matrix}, str(staging / VECTORS_FILE))
        with (staging / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in chunks:
                # Without logs the file is the same as before line ranges existed, so
                # older versions of Tunehive can still read it.
                skip = {"lines"} if chunk.lines is None else None
                handle.write(chunk.model_dump_json(exclude=skip) + "\n")
        logs = _has_logs(manifest)
        info = IndexInfo(
            knowledge_version_id=_version_id(manifest, model_id, revision),
            embedding_model_id=model_id,
            embedding_model_revision=revision,
            chunking_id=f"{CHUNKING_ID}+{LOG_CHUNKING_ID}" if logs else CHUNKING_ID,
            documents=len(manifest.documents),
            chunks=len(chunks),
            dimensions=int(matrix.shape[1]),
            built_at=datetime.now(UTC),
            min_score=min_score,
            not_found_answer=not_found_answer,
            retrieval=retrieval or RetrievalSettings(),
            answer_instruction=answer_instruction,
            masking_profile=manifest.masking.name if manifest.masking else None,
            masking_profile_sha256=manifest.masking.sha256() if manifest.masking else None,
            masked=passages.masked if manifest.masking else None,
            removed_passages=passages.removed if manifest.masking else None,
        )
        # Fields that are not set stay out, so the file is as before they existed.
        skip = {name for name in OPTIONAL_INDEX_FIELDS if getattr(info, name) is None}
        write_text_atomic(staging / INDEX_FILE, info.model_dump_json(indent=2, exclude=skip) + "\n")
        target = self.folder / INDEX
        shutil.rmtree(target, ignore_errors=True)
        staging.replace(target)
        # Passage counts (and kinds: logs added as text) follow the splitting the index
        # was built with.
        counts: dict[str, int] = {}
        for chunk in chunks:
            counts[chunk.document_sha256] = counts.get(chunk.document_sha256, 0) + 1
        documents = [
            d.model_copy(
                update={"chunks": counts.get(d.sha256, 0), "kind": document_kind(d.file) or d.kind}
            )
            for d in manifest.documents
        ]
        if documents != manifest.documents:
            self._save(manifest.model_copy(update={"documents": documents}))
        return info

    def open_index(self) -> "VectorIndex":
        info = self.index_info()
        if info is None:
            raise TunehiveError("knowledge.no_index")
        return VectorIndex(self.folder / INDEX, info)

    # --- helpers --------------------------------------------------------------------------

    def _text_file(self, sha256: str) -> Path:
        return self.folder / DOCUMENTS / f"{sha256}.text.json"

    def _save(self, manifest: KnowledgeManifest) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        # Without masking the file stays as before masking existed.
        skip = {"masking"} if manifest.masking is None else None
        text = manifest.model_dump_json(indent=2, exclude=skip) + "\n"
        write_text_atomic(self.folder / MANIFEST, text)


class VectorIndex:
    """Exact cosine search over the stored chunk embeddings."""

    def __init__(self, folder: Path, info: IndexInfo) -> None:
        from safetensors.numpy import load_file

        self.info = info
        self._vectors = load_file(str(folder / VECTORS_FILE))["vectors"]
        with (folder / CHUNKS_FILE).open(encoding="utf-8") as handle:
            self._chunks = [Chunk.model_validate_json(line) for line in handle if line.strip()]
        if len(self._chunks) != self._vectors.shape[0]:
            raise TunehiveError("knowledge.index_damaged")

    def search(self, query_vector: Sequence[float], k: int = 5) -> list[Hit]:
        import numpy as np

        query = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0 or not self._chunks:
            return []
        scores = self._vectors @ (query / norm)
        order = np.argsort(-scores)[: max(1, k)]
        return [Hit(chunk=self._chunks[i], score=float(scores[i])) for i in order]


def knowledge_folder(assistant_dir: Path) -> Path:
    return assistant_dir / KNOWLEDGE_DIR
