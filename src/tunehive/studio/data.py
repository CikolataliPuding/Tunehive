"""What Studio's pages show, loaded in one go on a background thread. No Qt here."""

import hashlib
from dataclasses import dataclass, field
from typing import Literal

from tunehive.core.advice import Advice
from tunehive.core.advice.data import eval_set_advice
from tunehive.core.advice.training import run_advice
from tunehive.core.assistants.project import Assistant, Project, RunSummary
from tunehive.core.assistants.versions import (
    VersionRecord,
    documents_eval_dir,
    latest_trained_version,
    list_versions,
)
from tunehive.core.evaluation.report import EvalReport
from tunehive.core.evaluation.run import REPORT_FILE, read_report
from tunehive.core.knowledge.base import DocumentEntry, IndexInfo, KnowledgeBase, knowledge_folder
from tunehive.core.models.hardware import HardwareInfo, detect_hardware
from tunehive.core.privacy.masking import MaskingProfile
from tunehive.core.training.history import RunHistory
from tunehive.core.training.record import RUN_RECORD_FILE, RunRecord, read_run_record
from tunehive.protocol.events import DatasetLoadedPayload, Event

# Progress events are too frequent for an activity feed.
_QUIET_TYPES = frozenset({"training.progress"})

DOCUMENTS_ONLY = ":documents"
"""Stands for "the base model with the documents, no training" where a run ID is
expected. Never a real run ID: those can't start with a colon."""


@dataclass(frozen=True)
class AssistantSnapshot:
    assistant: Assistant
    versions: list[VersionRecord]
    runs: list[RunSummary]
    has_documents: bool = False
    """The assistant has documents, so it can answer from them without training."""


@dataclass(frozen=True)
class ProjectSnapshot:
    assistants: list[Assistant]
    activity: list[Event] = field(default_factory=list)
    """Newest first."""


def load_project(project: Project, activity_limit: int = 12) -> ProjectSnapshot:
    assistants = project.list_assistants()
    activity: list[Event] = []
    if project.event_log_path.exists():
        with project.event_log() as log:
            activity = log.latest(activity_limit, frozenset(_QUIET_TYPES))
    return ProjectSnapshot(assistants=assistants, activity=activity)


def load_assistant(project: Project, assistant_id: str) -> AssistantSnapshot:
    runs = project.list_runs(assistant_id)
    assistant = project.get_assistant(assistant_id)
    knowledge = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    return AssistantSnapshot(
        assistant=assistant,
        versions=list(reversed(list_versions(project, assistant_id))),  # newest first
        runs=list(reversed(runs)),
        has_documents=bool(knowledge.documents()),
    )


@dataclass(frozen=True)
class RunDetails:
    history: RunHistory
    record: RunRecord | None


def load_run(project: Project, assistant_id: str, run_id: str) -> RunDetails:
    """A run's history from the event log, completed from its run record if needed."""
    with project.event_log() as log:
        history = RunHistory.from_events(run_id, log.events(run_id=run_id))
    run_dir = project.runs_dir(assistant_id) / run_id
    record = read_run_record(run_dir) if (run_dir / RUN_RECORD_FILE).is_file() else None
    if record is not None and history.dataset is None:
        # Older logs recorded dataset.loaded without a run ID.
        history.dataset = DatasetLoadedPayload(
            dataset_version_id=record.dataset.version_id,
            dataset_name=record.dataset.name,
            num_rows=record.dataset.num_rows,
            format="chat" if record.dataset.format == "chat" else "instruction",
        )
    return RunDetails(history=history, record=record)


IndexState = Literal["none", "current", "outdated"]


@dataclass(frozen=True)
class KnowledgeSnapshot:
    """An assistant's documents and the state of their search index."""

    documents: list[DocumentEntry]
    index: IndexInfo | None
    state: IndexState
    masking: MaskingProfile | None = None
    """The profile the passages are masked with at the next indexing."""


def load_knowledge(project: Project, assistant_id: str) -> KnowledgeSnapshot:
    """An assistant's documents and whether their index is current."""
    project.get_assistant(assistant_id)
    base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
    documents = base.documents()
    info = base.index_info()
    state: IndexState = "none"
    if info is not None and documents:
        current = base.is_current(info.embedding_model_id, info.embedding_model_revision)
        state = "current" if current else "outdated"
    return KnowledgeSnapshot(documents=documents, index=info, state=state, masking=base.masking())


@dataclass(frozen=True)
class EvaluationDetails:
    """A run's evaluation report (or the documents-only one, for ``DOCUMENTS_ONLY``)
    and where it stands among the versions."""

    run_id: str
    report: EvalReport | None
    version_id: str | None
    """The version made from this run (or this documents-only evaluation), if any."""
    latest_version_id: str | None
    """What a new evaluation is compared with: the latest trained version. Always None
    for documents-only evaluations, which compare with the base model."""
    next_version_id: str
    knowledge_changed: bool = False
    """The documents changed after the evaluation: evaluate again before versioning."""
    advice: list[Advice] = field(default_factory=list)
    """The rule-based advisors' notes on the evaluation and the run behind it."""

    @property
    def documents_only(self) -> bool:
        return self.run_id == DOCUMENTS_ONLY

    @property
    def outdated(self) -> bool:
        """The report compares with an older version or used other documents: evaluate
        again before versioning."""
        return (
            self.report is not None
            and self.version_id is None
            and (
                self.report.previous_version_id != self.latest_version_id or self.knowledge_changed
            )
        )

    @property
    def can_create_version(self) -> bool:
        return self.report is not None and self.version_id is None and not self.outdated


def load_evaluation(project: Project, assistant_id: str, run_id: str) -> EvaluationDetails:
    if run_id == DOCUMENTS_ONLY:
        return load_documents_evaluation(project, assistant_id)
    versions = list_versions(project, assistant_id)
    latest = versions[-1] if versions else None
    compared = latest_trained_version(versions)
    report = read_report(project.runs_dir(assistant_id) / run_id)
    advice: list[Advice] = []
    if report is not None:
        advice = run_advice(load_run(project, assistant_id, run_id).history)
        advice += eval_set_advice(len(report.items))
    return EvaluationDetails(
        run_id=run_id,
        report=report,
        version_id=next((v.version_id for v in versions if v.run_id == run_id), None),
        latest_version_id=compared.version_id if compared else None,
        next_version_id=f"v{latest.number + 1 if latest else 1}",
        knowledge_changed=_knowledge_changed(project, assistant_id, report),
        advice=advice,
    )


def load_documents_evaluation(project: Project, assistant_id: str) -> EvaluationDetails:
    """The last evaluation of a base model answering from the documents only."""
    versions = list_versions(project, assistant_id)
    latest = versions[-1] if versions else None
    folder = documents_eval_dir(project, assistant_id)
    report = read_report(folder)
    version_id = None
    if report is not None:
        digest = hashlib.sha256((folder / REPORT_FILE).read_bytes()).hexdigest()
        version_id = next((v.version_id for v in versions if v.eval_report_sha256 == digest), None)
    return EvaluationDetails(
        run_id=DOCUMENTS_ONLY,
        report=report,
        version_id=version_id,
        latest_version_id=None,
        next_version_id=f"v{latest.number + 1 if latest else 1}",
        knowledge_changed=_knowledge_changed(project, assistant_id, report),
        advice=eval_set_advice(len(report.items)) if report is not None else [],
    )


def _knowledge_changed(project: Project, assistant_id: str, report: EvalReport | None) -> bool:
    if report is None or report.knowledge_version_id is None:
        return False
    info = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id))).index_info()
    return info is None or info.knowledge_version_id != report.knowledge_version_id


def load_hardware() -> HardwareInfo:
    """Imports torch, which takes seconds: always call this in the background."""
    return detect_hardware()
