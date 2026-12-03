"""Assistant versions: immutable releases of an assistant.

A version = a dataset version + a finished run + its evaluation report. Creating one
writes ``assistants/<id>/versions/v<N>/`` (``version.json`` and a copy of the eval
report) with exclusive-create and read-only files, and emits ``version.created``.
The version pins the adapter by its SHA-256, so later changes would be detected.
"""

import hashlib
import os
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.splits import SplitInfo
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import Embedder
from tunehive.core.evaluation.evalset import EvalSet
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.generation import generate_answers as _default_generate
from tunehive.core.evaluation.report import EvalReport, EvalSummary
from tunehive.core.evaluation.run import GenerateFn, evaluate_run, read_report
from tunehive.core.knowledge.base import (
    CHUNKS_FILE,
    INDEX,
    INDEX_FILE,
    VECTORS_FILE,
    KnowledgeBase,
    knowledge_folder,
)
from tunehive.core.knowledge.retrieval import Retriever
from tunehive.core.training.record import BaseModelRecord, DatasetRecord, read_run_record
from tunehive.core.training.types import ADAPTER_DIR, EventSink
from tunehive.protocol.events import VersionCreated, VersionCreatedPayload

VERSIONS_DIR = "versions"
VERSION_FILE = "version.json"
REPORT_COPY = "eval_report.json"
KNOWLEDGE_COPY = "knowledge"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


class KnowledgeRecord(BaseModel):
    """The documents a version answers with: its own copy of the search index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    knowledge_version_id: str
    documents: int
    chunks: int
    embedding_model_id: str
    embedding_model_revision: str | None


class VersionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    version_id: str
    number: int
    assistant_id: str
    run_id: str
    previous_version_id: str | None
    created_at: AwareDatetime
    created_by: str
    dataset: DatasetRecord
    split: SplitInfo | None
    base_model: BaseModelRecord
    method: str
    adapter_sha256: str
    validation_metrics: dict[str, float]
    eval_set_name: str
    eval_set_hash: str
    eval_report_sha256: str
    eval_summary: EvalSummary
    knowledge: KnowledgeRecord | None = None
    """Documents given as context to every answer (RAG), copied into ``knowledge/``."""


def versions_dir(project: Project, assistant_id: str) -> Path:
    return project.assistant_dir(assistant_id) / VERSIONS_DIR


def list_versions(project: Project, assistant_id: str) -> list[VersionRecord]:
    project.get_assistant(assistant_id)
    folder = versions_dir(project, assistant_id)
    if not folder.is_dir():
        return []
    records = [
        VersionRecord.model_validate_json(path.read_text(encoding="utf-8"))
        for path in folder.glob(f"*/{VERSION_FILE}")
    ]
    return sorted(records, key=lambda r: r.number)


def get_version(project: Project, assistant_id: str, version_id: str) -> VersionRecord:
    project.get_assistant(assistant_id)
    path = versions_dir(project, assistant_id) / version_id / VERSION_FILE
    if not path.is_file():
        raise TunehiveError("version.not_found", version_id=version_id)
    return VersionRecord.model_validate_json(path.read_text(encoding="utf-8"))


def latest_version(project: Project, assistant_id: str) -> VersionRecord | None:
    versions = list_versions(project, assistant_id)
    return versions[-1] if versions else None


def version_adapter_dir(project: Project, version: VersionRecord) -> Path:
    return project.runs_dir(version.assistant_id) / version.run_id / ADAPTER_DIR


def version_knowledge_dir(project: Project, version: VersionRecord) -> Path:
    """The version's own copy of the search index (only if it has documents)."""
    return versions_dir(project, version.assistant_id) / version.version_id / KNOWLEDGE_COPY


def assistant_retriever(project: Project, assistant_id: str) -> Retriever | None:
    """The assistant's current documents for answering, or None if it has none.

    Refuses an index that no longer matches the documents: answers (and their
    evaluation) must use the documents as they are now.
    """
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    if not base.documents():
        return None
    info = base.index_info()
    if info is None:
        raise TunehiveError("knowledge.no_index")
    if not base.is_current(info.embedding_model_id, info.embedding_model_revision):
        raise TunehiveError("knowledge.index_outdated")
    return Retriever.open(base.folder / INDEX)


def evaluate_for_version(
    project: Project,
    assistant_id: str,
    run_id: str,
    eval_set: EvalSet,
    *,
    actor: str,
    sink: EventSink,
    settings: GenerationSettings | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    generate: GenerateFn = _default_generate,
    cancel_requested: Callable[[], bool] = lambda: False,
    retriever: Retriever | Literal["auto"] | None = "auto",
) -> EvalReport:
    """Evaluate a run, comparing it with the assistant's latest version (if any).

    With ``retriever="auto"``, an assistant with indexed documents is evaluated with
    them as context, the way it will answer.
    """
    project.get_assistant(assistant_id)
    if retriever == "auto":
        retriever = assistant_retriever(project, assistant_id)
    previous = latest_version(project, assistant_id)
    return evaluate_run(
        project.runs_dir(assistant_id) / run_id,
        eval_set,
        sink=sink,
        actor=actor,
        previous=(previous.version_id, version_adapter_dir(project, previous))
        if previous
        else None,
        settings=settings,
        embedder_factory=embedder_factory,
        generate=generate,
        cancel_requested=cancel_requested,
        retriever=retriever,
    )


def create_version(
    project: Project, assistant_id: str, run_id: str, *, actor: str, sink: EventSink
) -> VersionRecord:
    project.get_assistant(assistant_id)
    run_dir = project.runs_dir(assistant_id) / run_id
    record = read_run_record(run_dir)
    if record.status != "finished":
        raise TunehiveError("evaluation.run_not_finished", run_id=run_id)

    versions = list_versions(project, assistant_id)
    for existing in versions:
        if existing.run_id == run_id:
            raise TunehiveError(
                "version.run_already_versioned", run_id=run_id, version_id=existing.version_id
            )
    report = read_report(run_dir)
    if report is None:
        raise TunehiveError("evaluation.no_report", run_id=run_id)
    previous = versions[-1] if versions else None
    if report.previous_version_id != (previous.version_id if previous else None):
        raise TunehiveError("evaluation.report_outdated", run_id=run_id)

    knowledge: KnowledgeRecord | None = None
    index_dir: Path | None = None
    if report.knowledge_version_id is not None:
        base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
        info = base.index_info()
        if info is None or info.knowledge_version_id != report.knowledge_version_id:
            raise TunehiveError("version.knowledge_changed")
        index_dir = base.folder / INDEX
        knowledge = KnowledgeRecord(
            knowledge_version_id=info.knowledge_version_id,
            documents=info.documents,
            chunks=info.chunks,
            embedding_model_id=info.embedding_model_id,
            embedding_model_revision=info.embedding_model_revision,
        )

    number = previous.number + 1 if previous else 1
    version_id = f"v{number}"
    folder = versions_dir(project, assistant_id) / version_id
    folder.mkdir(parents=True, exist_ok=False)
    if index_dir is not None:
        (folder / KNOWLEDGE_COPY).mkdir()
        for name in (INDEX_FILE, CHUNKS_FILE, VECTORS_FILE):
            _write_once(folder / KNOWLEDGE_COPY / name, (index_dir / name).read_bytes())

    report_bytes = (run_dir / "eval_report.json").read_bytes()
    version = VersionRecord(
        version_id=version_id,
        number=number,
        assistant_id=assistant_id,
        run_id=run_id,
        previous_version_id=previous.version_id if previous else None,
        created_at=datetime.now(UTC),
        created_by=actor,
        dataset=record.dataset,
        split=record.split,
        base_model=record.base_model,
        method=record.config.method,
        adapter_sha256=_sha256_file(run_dir / ADAPTER_DIR / ADAPTER_WEIGHTS),
        validation_metrics=record.validation_metrics,
        eval_set_name=report.eval_set_name,
        eval_set_hash=report.eval_set_hash,
        eval_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        eval_summary=report.summary,
        knowledge=knowledge,
    )
    _write_once(folder / REPORT_COPY, report_bytes)
    _write_once(folder / VERSION_FILE, (version.model_dump_json(indent=2) + "\n").encode("utf-8"))

    sink(
        VersionCreated(
            actor=actor,
            assistant_id=assistant_id,
            version_id=version_id,
            run_id=run_id,
            timestamp=version.created_at,
            payload=VersionCreatedPayload(
                dataset_version_id=record.dataset.version_id,
                eval_set_hash=report.eval_set_hash,
            ),
        )
    )
    return version


def _write_once(path: Path, data: bytes) -> None:
    """Create a file that must not exist yet, then make it read-only."""
    with path.open("xb") as handle:
        handle.write(data)
    os.chmod(path, stat.S_IREAD)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "Embedder",
    "VersionRecord",
    "create_version",
    "evaluate_for_version",
    "get_version",
    "latest_version",
    "list_versions",
    "version_adapter_dir",
]
