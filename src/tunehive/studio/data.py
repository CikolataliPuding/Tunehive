"""What Studio's pages show, loaded in one go on a background thread. No Qt here."""

from dataclasses import dataclass, field

from tunehive.core.assistants.project import Assistant, Project, RunSummary
from tunehive.core.assistants.versions import VersionRecord, list_versions
from tunehive.core.models.hardware import HardwareInfo, detect_hardware
from tunehive.protocol.events import Event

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


def load_hardware() -> HardwareInfo:
    """Imports torch, which takes seconds: always call this in the background."""
    return detect_hardware()
