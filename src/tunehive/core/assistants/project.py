"""Local projects, assistants and their runs.

Project layout on disk::

    <project>/
      tunehive.json                      project file
      .tunehive/events.sqlite            local event log (offline queue for the Hub)
      assistants/<assistant_id>/
        assistant.json
        runs/<run_id>/                   config.json, run.json, train.log, adapter/

Users manage assistants; runs live under the assistant that owns them.
"""

import re
import unicodedata
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.fileio import write_model_json, write_text_atomic
from tunehive.core.templates import TemplateRef
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.process import CONFIG_FILE
from tunehive.core.training.record import RUN_RECORD_FILE, RunRecord
from tunehive.protocol.events import (
    AssistantCreated,
    AssistantCreatedPayload,
    Event,
    Id,
    Name,
    TrainingProgress,
)

PROJECT_FILE = "tunehive.json"
ASSISTANT_FILE = "assistant.json"
EVENT_LOG = Path(".tunehive") / "events.sqlite"
RUN_CONFIG_FILE = CONFIG_FILE  # written by TrainingProcess.start

EventSink = Callable[[Event], None]
RunStatus = Literal["running", "finished", "failed", "cancelled", "unknown"]

# Fields of a training config that the project sets; recipes must not set them.
_MANAGED_FIELDS = ("output_dir",)


def _now() -> datetime:
    return datetime.now(UTC)


class ProjectFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    project_id: Id
    name: Name
    created_at: AwareDatetime
    created_by: Id


class Assistant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    assistant_id: Id
    name: Name
    description: str = Field(default="", max_length=2000)
    created_at: AwareDatetime
    created_by: Id
    template: TemplateRef | None = None
    """The task template it was made from (:mod:`tunehive.core.templates`); None for
    assistants made without one, and for those made before templates existed."""


class RunSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    status: RunStatus
    base_model: str
    method: str
    started_at: datetime | None
    completed_steps: int | None
    total_steps: int | None
    final_loss: float | None


class Project:
    def __init__(self, root: Path, file: ProjectFile) -> None:
        self.root = root
        self.file = file

    # --- opening and creating ---------------------------------------------------------

    @classmethod
    def init(cls, root: Path, name: str, actor: str) -> "Project":
        root = root.resolve()
        if (root / PROJECT_FILE).exists():
            raise TunehiveError("project.already_exists")
        file = ProjectFile(
            project_id=f"p_{uuid.uuid4().hex[:12]}",
            name=name,
            created_at=_now(),
            created_by=actor,
        )
        write_model_json(root / PROJECT_FILE, file)
        (root / "assistants").mkdir(exist_ok=True)
        project = cls(root, file)
        EventLog(project.event_log_path).close()
        return project

    @classmethod
    def open(cls, start: Path) -> "Project":
        """Open the project containing ``start``, searching parent folders."""
        start = start.resolve()
        for folder in (start, *start.parents):
            path = folder / PROJECT_FILE
            if path.is_file():
                file = ProjectFile.model_validate_json(path.read_text(encoding="utf-8"))
                return cls(folder, file)
        raise TunehiveError("project.not_found")

    @property
    def event_log_path(self) -> Path:
        return self.root / EVENT_LOG

    def event_log(self) -> EventLog:
        return EventLog(self.event_log_path)

    # --- assistants ---------------------------------------------------------------------

    def assistant_dir(self, assistant_id: str) -> Path:
        return self.root / "assistants" / assistant_id

    def create_assistant(
        self,
        name: str,
        actor: str,
        sink: EventSink,
        description: str = "",
        assistant_id: str | None = None,
        template: TemplateRef | None = None,
    ) -> Assistant:
        """Create an assistant and emit ``assistant.created``."""
        if assistant_id is None:
            assistant_id = self._free_assistant_id(slugify(name))
        elif self.assistant_dir(assistant_id).exists():
            raise TunehiveError("assistant.already_exists", assistant_id=assistant_id)
        assistant = Assistant(
            assistant_id=assistant_id,
            name=name,
            description=description,
            created_at=_now(),
            created_by=actor,
            template=template,
        )
        folder = self.assistant_dir(assistant.assistant_id)
        (folder / "runs").mkdir(parents=True)
        # Without a template the file stays as before templates existed.
        skip = {"template"} if template is None else None
        write_text_atomic(
            folder / ASSISTANT_FILE, assistant.model_dump_json(indent=2, exclude=skip) + "\n"
        )
        sink(
            AssistantCreated(
                actor=actor,
                assistant_id=assistant.assistant_id,
                timestamp=assistant.created_at,
                payload=AssistantCreatedPayload(name=assistant.name),
            )
        )
        return assistant

    def get_assistant(self, assistant_id: str) -> Assistant:
        path = self.assistant_dir(assistant_id) / ASSISTANT_FILE
        if not path.is_file():
            raise TunehiveError("assistant.not_found", assistant_id=assistant_id)
        return Assistant.model_validate_json(path.read_text(encoding="utf-8"))

    def list_assistants(self) -> list[Assistant]:
        folder = self.root / "assistants"
        if not folder.is_dir():
            return []
        assistants = [
            Assistant.model_validate_json(path.read_text(encoding="utf-8"))
            for path in folder.glob(f"*/{ASSISTANT_FILE}")
        ]
        return sorted(assistants, key=lambda a: a.created_at)

    def _free_assistant_id(self, base: str) -> str:
        candidate, number = base, 2
        while self.assistant_dir(candidate).exists():
            candidate = f"{base}-{number}"
            number += 1
        return candidate

    # --- runs ---------------------------------------------------------------------------

    def runs_dir(self, assistant_id: str) -> Path:
        return self.assistant_dir(assistant_id) / "runs"

    def prepare_run(
        self,
        recipe: Mapping[str, Any],
        assistant_id: str,
        actor: str,
        recipe_dir: Path,
    ) -> TrainingConfig:
        """Turn a training recipe into a full config for a new run of an assistant.

        The project sets ``assistant_id``, ``actor`` and ``output_dir``; a new
        ``run_id`` is generated unless the recipe gives one. Relative paths in the
        recipe are resolved against the recipe's folder.
        """
        self.get_assistant(assistant_id)
        for field in _MANAGED_FIELDS:
            if field in recipe:
                raise TunehiveError("run.managed_field", field=field)
        if recipe.get("assistant_id", assistant_id) != assistant_id:
            raise TunehiveError("run.assistant_mismatch", assistant_id=assistant_id)

        values = dict(recipe)
        values["assistant_id"] = assistant_id
        values["actor"] = actor
        values.setdefault("run_id", uuid.uuid4().hex[:12])
        if "dataset_path" in values:
            values["dataset_path"] = _resolve(recipe_dir, str(values["dataset_path"]))
        validation = values.get("validation")
        if isinstance(validation, Mapping) and validation.get("path"):
            values["validation"] = {
                **validation,
                "path": _resolve(recipe_dir, str(validation["path"])),
            }
        model = values.get("model")
        if isinstance(model, Mapping) and model.get("source") == "local" and "ref" in model:
            values["model"] = {**model, "ref": _resolve(recipe_dir, str(model["ref"]))}

        run_dir = self.runs_dir(assistant_id) / str(values["run_id"])
        if run_dir.exists():
            raise TunehiveError("run.already_exists", run_id=str(values["run_id"]))
        values["output_dir"] = str(run_dir)
        return TrainingConfig.model_validate(values)

    def list_runs(self, assistant_id: str) -> list[RunSummary]:
        self.get_assistant(assistant_id)
        folder = self.runs_dir(assistant_id)
        run_dirs = [p for p in folder.iterdir() if p.is_dir()] if folder.is_dir() else []
        with self.event_log() as log:
            summaries = [self._summarize_run(run_dir, log) for run_dir in run_dirs]
        return sorted(summaries, key=lambda s: (s.started_at is None, s.started_at))

    def _summarize_run(self, run_dir: Path, log: EventLog) -> RunSummary:
        config: TrainingConfig | None = None
        config_path = run_dir / RUN_CONFIG_FILE
        if config_path.is_file():
            config = TrainingConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
        record: RunRecord | None = None
        if (run_dir / RUN_RECORD_FILE).is_file():
            record = RunRecord.model_validate_json(
                (run_dir / RUN_RECORD_FILE).read_text(encoding="utf-8")
            )
        # A finished run's record has everything: its events are not read at all.
        events = [] if record is not None else log.run_outline(run_dir.name)

        status: RunStatus = "unknown"
        for event in events:
            if event.type == "training.started":
                status = "running"
            elif event.type in ("training.finished", "training.failed", "training.cancelled"):
                status = event.type.removeprefix("training.")  # type: ignore[assignment]
        if record is not None:
            status = record.status

        progress = [e for e in events if isinstance(e, TrainingProgress)]
        last = progress[-1].payload if progress else None
        started = next((e.timestamp for e in events if e.type == "training.started"), None)
        return RunSummary(
            run_id=run_dir.name,
            status=status,
            base_model=record.base_model.model_id if record else _model_label(config),
            method=config.method if config else "?",
            started_at=record.started_at if record else started,
            completed_steps=record.completed_steps if record else (last.step if last else None),
            total_steps=record.total_steps if record else (last.total_steps if last else None),
            final_loss=record.final_loss if record else (last.loss if last else None),
        )


def slugify(name: str) -> str:
    """'Bakım El Kitabı Asistanı' -> 'bakim-el-kitabi-asistani'."""
    text = name.replace("ı", "i").replace("İ", "I")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^A-Za-z0-9]+", "-", text.casefold()).strip("-")
    return text[:64].rstrip("-") or "assistant"


def _resolve(base: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (base / path).resolve())


def _model_label(config: TrainingConfig | None) -> str:
    if config is None:
        return "?"
    if config.model.source == "local":
        return f"local/{Path(config.model.ref).name}"
    return config.model.ref
