"""What Studio's pages show, loaded in one go on a background thread. No Qt here."""

from dataclasses import dataclass, field
from typing import Literal

from tunehive.core.assistants.project import Assistant, Project, RunSummary
from tunehive.core.assistants.versions import VersionRecord, list_versions
from tunehive.core.evaluation.report import EvalReport
from tunehive.core.evaluation.run import read_report
from tunehive.core.knowledge.base import DocumentEntry, IndexInfo, KnowledgeBase, knowledge_folder
from tunehive.core.models.hardware import HardwareInfo, detect_hardware
from tunehive.core.training.history import RunHistory
from tunehive.core.training.record import RUN_RECORD_FILE, RunRecord, read_run_record
from tunehive.protocol.events import DatasetLoadedPayload, Event

# Progress events are too frequent for an activity feed.
_QUIET_TYPES = frozenset({"training.progress"})


@dataclass(frozen=True)
class AssistantSnapshot:
    assistant: Assistant
    versions: list[VersionRecord]
    runs: list[RunSummary]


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
            events = [e for e in log.events() if e.type not in _QUIET_TYPES]
        activity = list(reversed(events[-activity_limit:]))
    return ProjectSnapshot(assistants=assistants, activity=activity)


def load_assistant(project: Project, assistant_id: str) -> AssistantSnapshot:
    runs = project.list_runs(assistant_id)
    return AssistantSnapshot(
        assistant=project.get_assistant(assistant_id),
        versions=list(reversed(list_versions(project, assistant_id))),  # newest first
        runs=list(reversed(runs)),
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
    return KnowledgeSnapshot(documents=documents, index=info, state=state)


@dataclass(frozen=True)
class EvaluationDetails:
    """A run's evaluation report and where the run stands among the versions."""

    run_id: str
    report: EvalReport | None
    version_id: str | None
    """The version made from this run, if any."""
    latest_version_id: str | None
    next_version_id: str

    @property
    def outdated(self) -> bool:
        """The report compares with an older version: evaluate again before versioning."""
        return (
            self.report is not None
            and self.version_id is None
            and self.report.previous_version_id != self.latest_version_id
        )

    @property
    def can_create_version(self) -> bool:
        return self.report is not None and self.version_id is None and not self.outdated


def load_evaluation(project: Project, assistant_id: str, run_id: str) -> EvaluationDetails:
    versions = list_versions(project, assistant_id)
    latest = versions[-1] if versions else None
    return EvaluationDetails(
        run_id=run_id,
        report=read_report(project.runs_dir(assistant_id) / run_id),
        version_id=next((v.version_id for v in versions if v.run_id == run_id), None),
        latest_version_id=latest.version_id if latest else None,
        next_version_id=f"v{latest.number + 1 if latest else 1}",
    )


def load_hardware() -> HardwareInfo:
    """Imports torch, which takes seconds: always call this in the background."""
    return detect_hardware()
