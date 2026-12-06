"""Assistant versions: immutable releases of an assistant.

A version is one of two kinds:

* ``trained``: a dataset version + a finished run + its evaluation report. The version
  pins the run's adapter by its SHA-256, so later changes would be detected.
* ``documents``: a base model without any training that answers only from the
  assistant's documents (RAG), with the report of evaluating that base model with
  the documents. An organization gets a working assistant on day one, before it has
  training data.

Creating one writes ``assistants/<id>/versions/v<N>/`` (``version.json``, a copy of the
eval report and, with documents, a copy of the search index) with exclusive-create and
read-only files, and emits ``version.created``.
"""

import hashlib
import os
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.splits import SplitInfo
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import Embedder
from tunehive.core.evaluation.evalset import EvalSet
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.evaluation.generation import generate_answers as _default_generate
from tunehive.core.evaluation.generation import generate_plain_answers as _default_plain
from tunehive.core.evaluation.report import EvalReport, EvalSummary
from tunehive.core.evaluation.run import (
    REPORT_FILE,
    GenerateFn,
    PlainGenerateFn,
    evaluate_base,
    evaluate_run,
    read_report,
)
from tunehive.core.knowledge.base import (
    CHUNKS_FILE,
    INDEX,
    INDEX_FILE,
    VECTORS_FILE,
    KnowledgeBase,
    knowledge_folder,
)
from tunehive.core.knowledge.retrieval import Retriever
from tunehive.core.models.sources import ModelRef, ResolvedModel, resolve_model
from tunehive.core.templates import TemplateRef
from tunehive.core.training.record import (
    BaseModelRecord,
    DatasetRecord,
    library_versions,
    read_run_record,
)
from tunehive.core.training.types import ADAPTER_DIR, EventSink
from tunehive.protocol.events import VersionCreated, VersionCreatedPayload, VersionKind

VERSIONS_DIR = "versions"
VERSION_FILE = "version.json"
REPORT_COPY = "eval_report.json"
KNOWLEDGE_COPY = "knowledge"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
DOCUMENTS_EVAL_DIR = "documents_eval"
"""Where a documents-only evaluation of a base model is kept until it becomes a version."""
VERSION_FORMAT: Literal[2] = 2


class KnowledgeRecord(BaseModel):
    """The documents a version answers with: its own copy of the search index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    knowledge_version_id: str
    documents: int
    chunks: int
    embedding_model_id: str
    embedding_model_revision: str | None


class VersionRecord(BaseModel):
    """``format_version`` 1 records (before documents-only versions) are all ``trained``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1, 2] = VERSION_FORMAT
    kind: VersionKind = "trained"
    version_id: str
    number: int
    assistant_id: str
    run_id: str | None
    """The run whose adapter this version is; None for a documents-only version."""
    previous_version_id: str | None
    created_at: AwareDatetime
    created_by: str
    dataset: DatasetRecord | None
    """The training data; None for a documents-only version."""
    split: SplitInfo | None
    base_model: BaseModelRecord
    method: str | None
    """``lora`` or ``qlora``; None for a documents-only version (no training)."""
    adapter_sha256: str | None
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    eval_set_name: str
    eval_set_hash: str
    eval_report_sha256: str
    eval_summary: EvalSummary
    knowledge: KnowledgeRecord | None = None
    """Documents given as context to every answer (RAG), copied into ``knowledge/``."""
    library_versions: dict[str, str] = Field(default_factory=dict)
    """For documents-only versions: torch, transformers... as evaluated (a run records
    its own)."""
    template: TemplateRef | None = None
    """The assistant's task template. What it changes in answers (the instruction in
    front of the passages, the not-found answer) is stored in the version's own copy
    of the index, so the version answers the same way after the template changes."""

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        trained = (self.run_id, self.dataset, self.method, self.adapter_sha256)
        if self.kind == "trained":
            if any(value is None for value in trained):
                raise ValueError("a trained version needs its run, dataset, method and adapter")
        else:
            if self.format_version < 2:
                raise ValueError("documents-only versions need format_version 2")
            if any(value is not None for value in trained) or self.split is not None:
                raise ValueError("a documents-only version has no run, dataset or adapter")
            if self.knowledge is None:
                raise ValueError("a documents-only version needs its documents")
        return self

    @property
    def prompt_format(self) -> Literal["instruction", "chat"]:
        """How questions are put to the model: like the training data, else chat."""
        if self.dataset is not None and self.dataset.format != "chat":
            return "instruction"
        return "chat"


def versions_dir(project: Project, assistant_id: str) -> Path:
    return project.assistant_dir(assistant_id) / VERSIONS_DIR


def documents_eval_dir(project: Project, assistant_id: str) -> Path:
    return project.assistant_dir(assistant_id) / DOCUMENTS_EVAL_DIR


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


def latest_trained_version(versions: list[VersionRecord]) -> VersionRecord | None:
    """The newest version with an adapter: what a new run is compared with."""
    return next((v for v in reversed(versions) if v.kind == "trained"), None)


def version_adapter_dir(project: Project, version: VersionRecord) -> Path:
    if version.run_id is None:
        raise TunehiveError("version.no_adapter", version_id=version.version_id)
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
    """Evaluate a run, comparing it with the assistant's latest trained version (if any).

    A documents-only version has no adapter to compare with; it answers like the base
    model with the documents, which is the ``base`` variant here when the run uses the
    same base model. With ``retriever="auto"``, an assistant with indexed documents is
    evaluated with them as context, the way it will answer.
    """
    project.get_assistant(assistant_id)
    if retriever == "auto":
        retriever = assistant_retriever(project, assistant_id)
    previous = latest_trained_version(list_versions(project, assistant_id))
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


def evaluate_documents_only(
    project: Project,
    assistant_id: str,
    model: ModelRef | ResolvedModel,
    eval_set: EvalSet,
    *,
    actor: str,
    sink: EventSink,
    device: str = "auto",
    settings: GenerationSettings | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    generate: PlainGenerateFn = _default_plain,
    cancel_requested: Callable[[], bool] = lambda: False,
    retriever: Retriever | Literal["auto"] = "auto",
) -> EvalReport:
    """Evaluate a base model answering with the assistant's documents, without training.

    The report (kept in ``documents_eval/``) is what :func:`create_documents_version`
    turns into a version. The model's revision is pinned here, so the version can be
    rebuilt from its record.
    """
    project.get_assistant(assistant_id)
    if retriever == "auto":
        found = assistant_retriever(project, assistant_id)
        if found is None:
            raise TunehiveError("knowledge.no_documents")
        retriever = found
    resolved = resolve_model(model) if isinstance(model, ModelRef) else model
    return evaluate_base(
        documents_eval_dir(project, assistant_id),
        assistant_id,
        resolved,
        eval_set,
        retriever,
        sink=sink,
        actor=actor,
        device=device,
        settings=settings,
        embedder_factory=embedder_factory,
        generate=generate,
        cancel_requested=cancel_requested,
    )


def read_documents_report(project: Project, assistant_id: str) -> EvalReport | None:
    """The last documents-only evaluation of this assistant, if there is one."""
    return read_report(documents_eval_dir(project, assistant_id))


def create_version(
    project: Project, assistant_id: str, run_id: str, *, actor: str, sink: EventSink
) -> VersionRecord:
    """Make a ``trained`` version from a finished, evaluated run."""
    assistant = project.get_assistant(assistant_id)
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
    compared = latest_trained_version(versions)
    if report.previous_version_id != (compared.version_id if compared else None):
        raise TunehiveError("evaluation.report_outdated", run_id=run_id)
    knowledge, index_dir = _current_knowledge(project, assistant_id, report)

    previous = versions[-1] if versions else None
    number = previous.number + 1 if previous else 1
    report_bytes = (run_dir / REPORT_FILE).read_bytes()
    version = VersionRecord(
        version_id=f"v{number}",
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
        template=assistant.template,
    )
    _write_version(project, version, report_bytes, index_dir)
    sink(
        VersionCreated(
            actor=actor,
            assistant_id=assistant_id,
            version_id=version.version_id,
            run_id=run_id,
            timestamp=version.created_at,
            payload=VersionCreatedPayload(
                dataset_version_id=record.dataset.version_id,
                knowledge_version_id=knowledge.knowledge_version_id if knowledge else None,
                eval_set_hash=report.eval_set_hash,
            ),
        )
    )
    return version


def create_documents_version(
    project: Project, assistant_id: str, *, actor: str, sink: EventSink
) -> VersionRecord:
    """Make a ``documents`` version from the last documents-only evaluation.

    The documents must still be the ones evaluated; the version keeps its own copy of
    their index, the base model's id, revision and license, and the eval report.
    """
    assistant = project.get_assistant(assistant_id)
    folder = documents_eval_dir(project, assistant_id)
    report = read_report(folder)
    if report is None or report.base_model is None or report.knowledge_version_id is None:
        raise TunehiveError("version.no_documents_evaluation")
    report_bytes = (folder / REPORT_FILE).read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    versions = list_versions(project, assistant_id)
    for existing in versions:
        if existing.eval_report_sha256 == report_sha:
            raise TunehiveError(
                "version.evaluation_already_versioned", version_id=existing.version_id
            )
    knowledge, index_dir = _current_knowledge(project, assistant_id, report)
    assert knowledge is not None  # the report has documents

    previous = versions[-1] if versions else None
    number = previous.number + 1 if previous else 1
    version = VersionRecord(
        kind="documents",
        version_id=f"v{number}",
        number=number,
        assistant_id=assistant_id,
        run_id=None,
        previous_version_id=previous.version_id if previous else None,
        created_at=datetime.now(UTC),
        created_by=actor,
        dataset=None,
        split=None,
        base_model=report.base_model,
        method=None,
        adapter_sha256=None,
        eval_set_name=report.eval_set_name,
        eval_set_hash=report.eval_set_hash,
        eval_report_sha256=report_sha,
        eval_summary=report.summary,
        knowledge=knowledge,
        library_versions=library_versions(),
        template=assistant.template,
    )
    _write_version(project, version, report_bytes, index_dir)
    sink(
        VersionCreated(
            actor=actor,
            assistant_id=assistant_id,
            version_id=version.version_id,
            timestamp=version.created_at,
            payload=VersionCreatedPayload(
                kind="documents",
                knowledge_version_id=knowledge.knowledge_version_id,
                eval_set_hash=report.eval_set_hash,
            ),
        )
    )
    return version


def _current_knowledge(
    project: Project, assistant_id: str, report: EvalReport
) -> tuple[KnowledgeRecord | None, Path | None]:
    """The documents the report was made with, if they are still the current ones."""
    if report.knowledge_version_id is None:
        return None, None
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    info = base.index_info()
    if info is None or info.knowledge_version_id != report.knowledge_version_id:
        raise TunehiveError("version.knowledge_changed")
    knowledge = KnowledgeRecord(
        knowledge_version_id=info.knowledge_version_id,
        documents=info.documents,
        chunks=info.chunks,
        embedding_model_id=info.embedding_model_id,
        embedding_model_revision=info.embedding_model_revision,
    )
    return knowledge, base.folder / INDEX


def _write_version(
    project: Project, version: VersionRecord, report_bytes: bytes, index_dir: Path | None
) -> None:
    folder = versions_dir(project, version.assistant_id) / version.version_id
    folder.mkdir(parents=True, exist_ok=False)
    if index_dir is not None:
        (folder / KNOWLEDGE_COPY).mkdir()
        for name in (INDEX_FILE, CHUNKS_FILE, VECTORS_FILE):
            _write_once(folder / KNOWLEDGE_COPY / name, (index_dir / name).read_bytes())
    _write_once(folder / REPORT_COPY, report_bytes)
    # Without a template the file stays as before templates existed.
    skip = {"template"} if version.template is None else None
    text = version.model_dump_json(indent=2, exclude=skip) + "\n"
    _write_once(folder / VERSION_FILE, text.encode("utf-8"))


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
    "create_documents_version",
    "create_version",
    "evaluate_documents_only",
    "evaluate_for_version",
    "get_version",
    "latest_trained_version",
    "latest_version",
    "list_versions",
    "version_adapter_dir",
]
