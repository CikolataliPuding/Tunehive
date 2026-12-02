"""Studio's main window: top bar, workflow sidebar, pages and the team panel."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError
from PySide6.QtCore import QEventLoop, QSettings
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.assistants.project import Assistant, Project
from tunehive.core.assistants.versions import VersionRecord, create_version
from tunehive.core.datasets.lengths import LengthStats, measure_dataset_lengths
from tunehive.core.datasets.sources import DATA_DIR, DatasetRef, fetch_dataset
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.process import LOG_FILE as EVAL_LOG
from tunehive.core.evaluation.process import EvaluationJob, EvaluationProcess
from tunehive.core.eventlog.store import EventLog
from tunehive.core.export.export import EXPORT_RECORD, ExportRecord
from tunehive.core.export.process import ExportJob, ExportProcess
from tunehive.core.identity import LocalIdentity
from tunehive.core.jobs.child import JobResult
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.sync.connection import HubConnection, load_connection
from tunehive.core.training.history import RunHistory
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import Event
from tunehive.protocol.hub_api import Team
from tunehive.studio import text
from tunehive.studio.chrome import Sidebar, TeamPanel, TopBar
from tunehive.studio.data import (
    AssistantSnapshot,
    EvaluationDetails,
    ProjectSnapshot,
    RunDetails,
    load_assistant,
    load_evaluation,
    load_hardware,
    load_project,
    load_run,
)
from tunehive.studio.draft import RunDraft
from tunehive.studio.evaluation import EvaluationPage
from tunehive.studio.export import ExportPage
from tunehive.studio.hub_dialog import HubDialog
from tunehive.studio.jobs import JobBridge
from tunehive.studio.pages import NewAssistantDialog, OverviewPage, WelcomePage
from tunehive.studio.sync import SyncClient
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import THEME_KEY, ThemeName, current_theme
from tunehive.studio.wizard import DatasetStep, ModelStep, TrainingStep

LAST_PROJECT_KEY = "last_project"
LAST_EVAL_SET_KEY = "last_eval_set"
TRAIN_LOG = "train.log"


class ActiveRun:
    """A training run started from this window, and the files it writes to."""

    def __init__(
        self, process: TrainingProcess, bridge: JobBridge, log: EventLog, log_file: TextIO
    ) -> None:
        self.process = process
        self.bridge = bridge
        self.log = log
        self.log_file = log_file
        self.history = RunHistory(process.config.run_id)

    def close(self) -> None:
        self.log.close()
        self.log_file.close()


class ActiveEvaluation:
    """An evaluation started from this window, and the files it writes to."""

    def __init__(
        self, process: EvaluationProcess, bridge: JobBridge, log: EventLog, log_file: TextIO
    ) -> None:
        self.process = process
        self.bridge = bridge
        self.log = log
        self.log_file = log_file
        self.run_id = process.job.run_id

    def close(self) -> None:
        self.log.close()
        self.log_file.close()


class ActiveExport:
    """An export started from this window."""

    def __init__(self, process: ExportProcess, bridge: JobBridge, log_file: TextIO) -> None:
        self.process = process
        self.bridge = bridge
        self.log_file = log_file

    def close(self) -> None:
        self.log_file.close()


class MainWindow(QMainWindow):
    def __init__(
        self, identity: LocalIdentity, settings: QSettings, detect_hardware: bool = True
    ) -> None:
        super().__init__()
        self.identity = identity
        self.settings = settings
        self.project: Project | None = None
        self.assistant_id: str | None = None
        self.assistants: list[Assistant] = []
        self.hardware: HardwareInfo | None = None
        self.snapshot: AssistantSnapshot | None = None
        self.draft = RunDraft()
        self.active: ActiveRun | None = None
        self.evaluation: ActiveEvaluation | None = None
        self.exporting: ActiveExport | None = None
        self.setWindowTitle("Tunehive Studio")
        self.resize(1320, 820)

        self.top_bar = TopBar()
        self.sidebar = Sidebar()
        self.team = TeamPanel()
        self.pages = QStackedWidget()
        self.welcome = WelcomePage()
        self.overview = OverviewPage()
        self.dataset_step = DatasetStep(self.draft)
        self.model_step = ModelStep(self.draft)
        self.training_step = TrainingStep(self.draft)
        self.evaluation_page = EvaluationPage()
        self.export_page = ExportPage()
        self.step_pages: dict[str, QWidget] = {
            "dataset": self.dataset_step,
            "model": self.model_step,
            "training": self.training_step,
            "evaluation": self.evaluation_page,
            "export": self.export_page,
        }
        self.pages.addWidget(self.welcome)
        self.pages.addWidget(self.overview)
        for page in self.step_pages.values():
            self.pages.addWidget(page)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.sidebar)
        body.addWidget(self.pages, 1)
        team_holder = QWidget()
        team_holder.setObjectName("Canvas")
        team_layout = QVBoxLayout(team_holder)
        team_layout.setContentsMargins(0, 24, 20, 24)
        team_layout.addWidget(self.team)
        body.addWidget(team_holder)

        central = QWidget()
        central.setObjectName("Canvas")
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.top_bar)
        root.addLayout(body, 1)
        self.setCentralWidget(central)

        self.top_bar.set_user(identity)
        self.sync = SyncClient(_saved_connection(), self)
        self.sync.team_changed.connect(self._on_team)
        self.sync.status_changed.connect(self._on_hub_status)
        self.top_bar.hub_requested.connect(self.ask_hub)
        self.top_bar.theme_toggle_requested.connect(self.toggle_theme)
        self._on_hub_status(self.sync.state, self.sync.error_key)
        self.top_bar.assistant_selected.connect(self.select_assistant)
        self.top_bar.new_assistant_requested.connect(self.ask_new_assistant)
        self.sidebar.step_selected.connect(self.show_step)
        self.overview.new_run_requested.connect(self.new_run)
        self.overview.run_opened.connect(self.open_run)
        self.overview.version_opened.connect(self.open_evaluation)
        self.sidebar.run_opened.connect(self.open_run)
        self.welcome.open_requested.connect(self.open_project)
        self.welcome.create_requested.connect(self.create_project)
        self.dataset_step.continue_requested.connect(lambda: self.show_step("model"))
        self.dataset_step.changed.connect(self.measure_lengths)
        self.dataset_step.fetch_requested.connect(self.fetch_dataset)
        self.model_step.continue_requested.connect(lambda: self.show_step("training"))
        self.model_step.changed.connect(self.measure_lengths)
        self.training_step.setup.start_requested.connect(self.start_run)
        self.training_step.setup.go_to.connect(self.show_step)
        self.training_step.view.cancel_requested.connect(self.cancel_run)
        self.training_step.view.evaluate_requested.connect(self.open_evaluation)
        self.evaluation_page.run_selected.connect(self.load_evaluation)
        self.evaluation_page.evaluate_requested.connect(self.start_evaluation)
        self.evaluation_page.cancel_requested.connect(self.cancel_evaluation)
        self.evaluation_page.create_version_requested.connect(self.create_version)
        self.export_page.export_requested.connect(self.start_export)
        self.export_page.cancel_requested.connect(self.cancel_export)
        last_eval_set = settings.value(LAST_EVAL_SET_KEY)
        if isinstance(last_eval_set, str) and last_eval_set and Path(last_eval_set).is_file():
            self.evaluation_page.set_eval_set(Path(last_eval_set))
        self._show_no_project()
        if detect_hardware:  # imports torch: slow, so tests can skip it
            run_in_background(load_hardware, self._on_hardware, lambda _: self._on_hardware(None))

    # --- projects -------------------------------------------------------------------------

    def restore_last_project(self) -> None:
        last = self.settings.value(LAST_PROJECT_KEY)
        if isinstance(last, str) and last and Path(last).exists():
            self.open_project(Path(last))

    def open_project(self, folder: Path) -> None:
        try:
            project = Project.open(folder)
        except TunehiveError as exc:
            self.welcome.show_error(text.error_message(exc.key))
            return
        self._set_project(project)

    def create_project(self, folder: Path, name: str) -> None:
        try:
            project = Project.init(folder, name=name, actor=self.identity.user_id)
        except TunehiveError as exc:
            self.welcome.show_error(text.error_message(exc.key))
            return
        except ValidationError:
            self.welcome.show_error(self.tr("That project name can't be used."))
            return
        self._set_project(project)

    def _set_project(self, project: Project) -> None:
        self.project = project
        self.welcome.show_error("")
        self.settings.setValue(LAST_PROJECT_KEY, str(project.root))
        self.top_bar.set_project(project.file.name)
        self.sidebar.set_steps_enabled(True)
        self.sync.set_event_log(project.event_log_path)
        self.refresh()

    def _show_no_project(self) -> None:
        self.top_bar.set_project(None)
        self.sidebar.set_steps_enabled(False)
        self.sidebar.set_recent_runs([])
        self.team.set_activity([], {})
        self.pages.setCurrentWidget(self.welcome)

    # --- loading --------------------------------------------------------------------------

    def refresh(self) -> None:
        """Reload the project (assistants, activity) and the selected assistant."""
        project = self.project
        if project is None:
            return
        run_in_background(lambda: load_project(project), self._on_project_loaded, self._on_error)

    def _on_project_loaded(self, snapshot: ProjectSnapshot) -> None:
        self.assistants = snapshot.assistants
        names = {a.assistant_id: a.name for a in snapshot.assistants}
        self.team.set_activity(snapshot.activity, names)
        selected = self.assistant_id if self.assistant_id in names else None
        if selected is None and snapshot.assistants:
            selected = snapshot.assistants[-1].assistant_id  # the newest
        self.top_bar.set_assistants(snapshot.assistants, selected)
        self.training_step.setup.set_has_assistant(selected is not None)
        if selected is None:
            self.assistant_id = None
            self.snapshot = None
            self.sidebar.set_recent_runs([])
            self.overview.title.setText(self.tr("Create your first assistant"))
            self.overview.subtitle.setText(
                self.tr("An assistant groups the runs and versions for one job.")
            )
            self.pages.setCurrentWidget(self.overview)
            return
        self.select_assistant(selected)

    def select_assistant(self, assistant_id: str) -> None:
        project = self.project
        if project is None:
            return
        self.assistant_id = assistant_id
        self.training_step.setup.set_has_assistant(True)
        run_in_background(
            lambda: load_assistant(project, assistant_id), self._on_assistant_loaded, self._on_error
        )

    def _on_assistant_loaded(self, snapshot: AssistantSnapshot) -> None:
        if snapshot.assistant.assistant_id != self.assistant_id:
            return  # the user picked another assistant meanwhile
        self.snapshot = snapshot
        self.overview.set_snapshot(snapshot)
        self.sidebar.set_recent_runs(snapshot.runs)
        # The page wants versions oldest first; the snapshot lists them newest first.
        oldest_first = list(reversed(snapshot.versions))
        self.evaluation_page.set_runs(snapshot.runs, oldest_first)
        if self.project is not None:
            self.export_page.set_versions(
                self.project.root, snapshot.assistant.assistant_id, oldest_first
            )
        if self.pages.currentWidget() is self.welcome:
            self.show_step("overview")

    def _on_hardware(self, info: HardwareInfo | None) -> None:
        self.hardware = info
        self.top_bar.set_hardware(info)
        self.model_step.set_hardware(info)
        self.training_step.setup.set_hardware(info)

    def _on_error(self, exc: Exception) -> None:
        message = (
            text.error_message(exc.key, exc.params) if isinstance(exc, TunehiveError) else str(exc)
        )
        self.statusBar().showMessage(message, 10_000)

    # --- navigation -----------------------------------------------------------------------

    def show_step(self, step: str) -> None:
        self.sidebar.select(step)
        if step == "training" and self.training_step.currentWidget() is self.training_step.setup:
            self.training_step.setup.refresh()
        page = self.overview if step == "overview" else self.step_pages[step]
        self.pages.setCurrentWidget(page)

    def new_run(self) -> None:
        """Start setting up a run: from the dataset if none is chosen yet."""
        if self.active is None:
            self.training_step.show_setup()
        self.show_step("dataset" if self.draft.preview is None else "training")

    def fetch_dataset(self, ref: DatasetRef) -> None:
        """Download a Hugging Face dataset into the project's data folder, then preview it."""
        project = self.project
        if project is None:
            return
        self.dataset_step.show_fetching(ref)
        run_in_background(
            lambda: fetch_dataset(ref, project.root / DATA_DIR),
            self.dataset_step.fetched,
            self.dataset_step.fetch_failed,
        )

    def measure_lengths(self) -> None:
        """Count the tokens of the chosen dataset with the chosen model's tokenizer."""
        draft = self.draft
        key = draft.lengths_key()
        if key is None:
            draft.lengths, draft.lengths_for = None, None
            draft.lengths_state = "none"
        elif key != draft.lengths_for:
            path, model, preview = draft.dataset_path, draft.model, draft.preview
            assert path is not None and model is not None and preview is not None
            draft.lengths, draft.lengths_for, draft.lengths_state = None, key, "measuring"

            def done(stats: LengthStats) -> None:
                if draft.lengths_for == key:
                    draft.lengths, draft.lengths_state = stats, "ready"
                    self.training_step.setup.refresh()

            def failed(_exc: Exception) -> None:
                if draft.lengths_for == key:
                    draft.lengths_state = "failed"
                    self.training_step.setup.refresh()

            run_in_background(
                lambda: measure_dataset_lengths(path, model.resolved, preview.format),
                done,
                failed,
            )
        self.training_step.setup.refresh()

    # --- runs -----------------------------------------------------------------------------

    def start_run(self) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            self.statusBar().showMessage(self.tr("Create an assistant first."), 10_000)
            return
        if (busy := self.busy_message()) is not None:
            self.statusBar().showMessage(busy, 10_000)
            return
        try:
            config = project.prepare_run(
                self.draft.recipe(),
                assistant_id=assistant_id,
                actor=self.identity.user_id,
                recipe_dir=project.root,
            )
        except (TunehiveError, ValidationError, ValueError) as exc:
            self._on_error(exc)
            return

        config.output_dir.mkdir(parents=True, exist_ok=True)
        bridge = JobBridge(self)
        process = TrainingProcess(config, bridge.emit_event, bridge.emit_log)
        active = ActiveRun(
            process,
            bridge,
            project.event_log(),
            (config.output_dir / TRAIN_LOG).open("a", encoding="utf-8"),
        )
        self.active = active
        bridge.event_received.connect(self._on_run_event)
        bridge.log_received.connect(lambda line: active.log_file.write(line + "\n"))
        bridge.finished.connect(lambda _code: self._on_run_finished(active))
        bridge.crashed.connect(lambda _message: self._on_run_finished(active))

        estimate = self.draft.estimate(self.hardware)
        memory = (
            (text.gigabytes(estimate.total_bytes), self.tr("estimated"))
            if estimate is not None
            else ("—", "")
        )
        self.training_step.view.show_run(active.history, live=True, memory=memory)
        self.training_step.show_view()
        self.show_step("training")
        process.start()
        bridge.watch(process.wait)

    def _on_run_event(self, event: Event) -> None:
        active = self.active
        if active is None:
            return
        active.log.record(event)
        if active.history.add(event):
            self.training_step.view.refresh()

    def _on_run_finished(self, active: ActiveRun) -> None:
        if self.active is not active:
            return
        self.active = None
        active.close()
        run_id = active.history.run_id
        record_path = active.process.config.output_dir
        self.training_step.view.set_live(False)
        self.refresh()

        def peak() -> int | None:
            from tunehive.core.training.record import read_run_record

            try:
                return read_run_record(record_path).peak_memory_bytes
            except (OSError, ValueError):
                return None

        def show_peak(value: int | None) -> None:
            view = self.training_step.view
            if value is not None and view.history is not None and view.history.run_id == run_id:
                view.set_live(False, (text.gigabytes(value), self.tr("peak during training")))

        run_in_background(peak, show_peak)

    def cancel_run(self) -> None:
        if self.active is not None:
            self.active.process.cancel()

    def open_run(self, run_id: str) -> None:
        """Show a run in the training view: live if it is the active one."""
        if self.active is not None and self.active.history.run_id == run_id:
            self.training_step.show_view()
            self.show_step("training")
            return
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        run_in_background(
            lambda: load_run(project, assistant_id, run_id), self._on_run_loaded, self._on_error
        )

    def _on_run_loaded(self, details: RunDetails) -> None:
        peak = details.record.peak_memory_bytes if details.record else None
        memory = (
            (text.gigabytes(peak), self.tr("peak during training"))
            if peak is not None
            else ("—", "")
        )
        self.training_step.view.show_run(details.history, live=False, memory=memory)
        self.training_step.show_view()
        self.show_step("training")

    # --- evaluation and versions ----------------------------------------------------------

    def open_evaluation(self, run_id: str) -> None:
        self.evaluation_page.select_run(run_id)
        self.show_step("evaluation")

    def load_evaluation(self, run_id: str) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        run_in_background(
            lambda: load_evaluation(project, assistant_id, run_id),
            self._on_evaluation_loaded,
            self._on_error,
        )

    def _on_evaluation_loaded(self, details: EvaluationDetails) -> None:
        self.evaluation_page.show_details(details)

    def start_evaluation(self, run_id: str, eval_set_path: Path) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        if (busy := self.busy_message()) is not None:
            self.evaluation_page.show_status(busy, error=True)
            return
        self.settings.setValue(LAST_EVAL_SET_KEY, str(eval_set_path))
        job = EvaluationJob(
            project_root=project.root,
            assistant_id=assistant_id,
            run_id=run_id,
            eval_set_path=eval_set_path.resolve(),
            actor=self.identity.user_id,
        )
        bridge = JobBridge(self)
        process = EvaluationProcess(job, bridge.emit_event, bridge.emit_log)
        active = ActiveEvaluation(
            process,
            bridge,
            project.event_log(),
            (process.run_dir / EVAL_LOG).open("a", encoding="utf-8"),
        )
        self.evaluation = active
        bridge.event_received.connect(active.log.record)
        bridge.log_received.connect(lambda line: active.log_file.write(line + "\n"))
        bridge.finished.connect(lambda result: self._on_evaluation_finished(active, result))
        bridge.crashed.connect(lambda _message: self._on_evaluation_finished(active, None))
        self.evaluation_page.set_busy(True)
        process.start()
        bridge.watch(process.wait)

    def _on_evaluation_finished(self, active: ActiveEvaluation, result: object) -> None:
        if self.evaluation is not active:
            return
        self.evaluation = None
        active.close()
        self.evaluation_page.set_busy(False)
        outcome = result if isinstance(result, JobResult) else JobResult(status="failed")
        if outcome.status == "failed":
            message = text.error_message(outcome.error_code or "job.process_crashed")
            self.evaluation_page.show_status(
                self.tr("Evaluation failed: %1").replace("%1", message), error=True
            )
        elif outcome.status == "cancelled":
            self.evaluation_page.show_status(self.tr("Evaluation was cancelled."))
        else:
            self.evaluation_page.show_status(self.tr("Evaluation finished."))
        self.load_evaluation(active.run_id)
        self.refresh()

    def cancel_evaluation(self) -> None:
        if self.evaluation is not None:
            self.evaluation.process.cancel()

    def create_version(self, run_id: str) -> None:
        project, assistant_id = self.project, self.assistant_id
        details = self.evaluation_page.details
        if project is None or assistant_id is None or details is None or details.report is None:
            return
        summary = details.report.summary
        question = self.tr(
            "Create %1 from run %2? A version can't be changed or deleted later.\n\n"
            "Compared with %3: %4 improved, %5 regressed, %6 unchanged."
        )
        for placeholder, value in (
            ("%1", details.next_version_id),
            ("%2", text.short_run(run_id)),
            ("%3", self.evaluation_page.reference_name(details.report)),
            ("%4", text.integer(summary.improved)),
            ("%5", text.integer(summary.regressed)),
            ("%6", text.integer(summary.unchanged)),
        ):
            question = question.replace(placeholder, value)
        if not self.confirm(self.tr("Create version"), question):
            return

        def work() -> VersionRecord:
            with project.event_log() as log:
                return create_version(
                    project, assistant_id, run_id, actor=self.identity.user_id, sink=log.record
                )

        def done(version: VersionRecord) -> None:
            self.evaluation_page.show_status(
                self.tr("Version %1 created.").replace("%1", version.version_id)
            )
            self.load_evaluation(run_id)
            self.refresh()

        def failed(exc: Exception) -> None:
            self.evaluation_page.show_status(text.exception_message(exc), error=True)
            self.load_evaluation(run_id)

        self.evaluation_page.create_version.setEnabled(False)
        run_in_background(work, done, failed)

    def start_export(self, version_id: str, out_dir: Path, export_format: str, dtype: str) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        if (busy := self.busy_message()) is not None:
            self.export_page.show_status(busy, error=True)
            return
        job = ExportJob.model_validate(
            {
                "project_root": project.root,
                "assistant_id": assistant_id,
                "version_id": version_id,
                "out_dir": out_dir,
                "export_format": export_format,
                "dtype": dtype,
                "actor": self.identity.user_id,
            }
        )
        bridge = JobBridge(self)
        process = ExportProcess(job, bridge.emit_log)
        process.job_dir.mkdir(parents=True, exist_ok=True)
        active = ActiveExport(process, bridge, process.log_file.open("a", encoding="utf-8"))
        self.exporting = active
        bridge.log_received.connect(lambda line: active.log_file.write(line + "\n"))
        bridge.finished.connect(lambda result: self._on_export_finished(active, result))
        bridge.crashed.connect(lambda _message: self._on_export_finished(active, None))
        self.export_page.set_busy(True)
        process.start()
        bridge.watch(process.wait)

    def _on_export_finished(self, active: ActiveExport, result: object) -> None:
        if self.exporting is not active:
            return
        self.exporting = None
        active.close()
        self.export_page.set_busy(False)
        outcome = result if isinstance(result, JobResult) else JobResult(status="failed")
        out_dir = active.process.job.out_dir
        if outcome.status == "failed":
            message = text.error_message(outcome.error_code or "job.process_crashed")
            self.export_page.show_status(
                self.tr("Export failed: %1").replace("%1", message), error=True
            )
        elif outcome.status == "cancelled":
            self.export_page.show_status(self.tr("Export was cancelled."))
        else:
            self.export_page.show_status(self.tr("Export finished."))

            def read() -> ExportRecord:
                return ExportRecord.model_validate_json(
                    (out_dir / EXPORT_RECORD).read_text(encoding="utf-8")
                )

            run_in_background(
                read, lambda record: self.export_page.show_result(out_dir, record), self._on_error
            )

    def cancel_export(self) -> None:
        if self.exporting is not None:
            self.exporting.process.cancel()

    def busy_message(self) -> str | None:
        """Why a new job can't start now, or None. Studio runs one job at a time:
        training, evaluation and merging all need a lot of (GPU) memory."""
        if self.active is not None:
            return self.tr("A training run is in progress. Wait for it to finish first.")
        if self.evaluation is not None:
            return self.tr("An evaluation is running. Wait for it to finish first.")
        if self.exporting is not None:
            return self.tr("An export is running. Wait for it to finish first.")
        return None

    # --- theme ----------------------------------------------------------------------------

    def toggle_theme(self) -> None:
        """Save the other theme; Studio uses it from the next start."""
        saved = self.settings.value(THEME_KEY)
        current = saved if saved in ("dark", "light") else current_theme()
        new: ThemeName = "light" if current == "dark" else "dark"
        self.settings.setValue(THEME_KEY, new)
        self.top_bar.set_theme_name(new)
        message = (
            self.tr("The light theme is used from the next start of Studio.")
            if new == "light"
            else self.tr("The dark theme is used from the next start of Studio.")
        )
        self.statusBar().showMessage(message, 10_000)

    # --- team server ----------------------------------------------------------------------

    def ask_hub(self) -> None:
        dialog = HubDialog(self.sync.connection, self)
        if dialog.exec() and dialog.changed:
            self.sync.set_connection(dialog.connection)

    def _on_team(self, team: Team | None) -> None:
        self.team.me = self.sync.user_id
        self.team.set_team(
            team.members if team is not None else None, self.sync.state, self.sync.error_key
        )

    def _on_hub_status(self, state: str, error_key: str) -> None:
        self.top_bar.set_hub_state(state)
        if state != "connected":
            self.team.set_team(None, state, error_key)

    def confirm(self, title: str, question: str) -> bool:
        """Ask a yes/no question (tests replace this)."""
        answer = QMessageBox.question(
            self,
            title,
            question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    # --- actions --------------------------------------------------------------------------

    def ask_new_assistant(self) -> None:
        project = self.project
        if project is None:
            return

        def create(name: str, description: str) -> Assistant:
            try:
                with project.event_log() as log:
                    return project.create_assistant(
                        name,
                        actor=self.identity.user_id,
                        sink=log.record,
                        description=description,
                    )
            except TunehiveError as exc:
                raise ValueError(text.error_message(exc.key, exc.params)) from exc
            except ValidationError as exc:
                raise ValueError(
                    self.tr("That name can't be used. Avoid slashes and leading dots.")
                ) from exc

        dialog = NewAssistantDialog(create, self)
        if dialog.exec() and dialog.created is not None:
            self.assistant_id = dialog.created.assistant_id
            self.refresh()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt naming)
        if self.active is not None and self.active.process.running:
            title = self.tr("Training is running")
            question = self.tr(
                "Training stops when Studio closes. Cancel the run and quit? "
                "The run is kept as cancelled."
            )
        elif self.evaluation is not None and self.evaluation.process.running:
            title = self.tr("Evaluation is running")
            question = self.tr("Evaluation stops when Studio closes. Cancel it and quit?")
        elif self.exporting is not None and self.exporting.process.running:
            title = self.tr("Export is running")
            question = self.tr(
                "The export stops when Studio closes and its folder is removed. Cancel it and quit?"
            )
        else:
            self.sync.stop()
            event.accept()
            return
        if not self.confirm(title, question):
            event.ignore()
            return
        self.stop_jobs(timeout_seconds=30)
        self.sync.stop()
        event.accept()

    def stop_jobs(self, timeout_seconds: float) -> None:
        """Cancel training, evaluation and export, waiting for each to stop."""
        self.stop_active_run(timeout_seconds)
        self.stop_evaluation(timeout_seconds)
        self.stop_export(timeout_seconds)

    def stop_export(self, timeout_seconds: float) -> None:
        active = self.exporting
        if active is None:
            return
        active.process.cancel(grace_seconds=timeout_seconds)
        self._wait_until(lambda: self.exporting is not active, timeout_seconds + 5)
        if self.exporting is active:
            active.process.kill()
            self._on_export_finished(active, None)

    def stop_evaluation(self, timeout_seconds: float) -> None:
        active = self.evaluation
        if active is None:
            return
        active.process.cancel(grace_seconds=timeout_seconds)
        self._wait_until(lambda: self.evaluation is not active, timeout_seconds + 5)
        if self.evaluation is active:  # the watcher never reported back
            active.process.kill()
            self._on_evaluation_finished(active, None)

    def stop_active_run(self, timeout_seconds: float) -> None:
        """Cancel the active run and wait for it, killing it if it does not stop in time."""
        active = self.active
        if active is None:
            return
        active.process.cancel(grace_seconds=timeout_seconds)
        self._wait_until(lambda: self.active is not active, timeout_seconds + 5)
        if self.active is active:  # the watcher never reported back
            active.process.kill()
            self._on_run_finished(active)

    def _wait_until(self, condition: Callable[[], bool], timeout_seconds: float) -> None:
        """Keep the UI (and job signals) going while waiting for ``condition``."""
        deadline = time.monotonic() + timeout_seconds
        app = QApplication.instance()
        while not condition() and time.monotonic() < deadline:
            if app is not None:
                app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
            time.sleep(0.02)


def _saved_connection() -> HubConnection | None:
    """The saved Hub connection; a damaged file counts as none (connect again)."""
    try:
        return load_connection()
    except (OSError, ValueError):
        return None
