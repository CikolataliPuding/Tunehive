"""Studio's main window: top bar, workflow sidebar, pages and the team panel."""

import time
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
from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.training.history import RunHistory
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import Event
from tunehive.studio import text
from tunehive.studio.chrome import Sidebar, TeamPanel, TopBar
from tunehive.studio.data import (
    AssistantSnapshot,
    ProjectSnapshot,
    RunDetails,
    load_assistant,
    load_hardware,
    load_project,
    load_run,
)
from tunehive.studio.draft import RunDraft
from tunehive.studio.jobs import JobBridge
from tunehive.studio.pages import NewAssistantDialog, OverviewPage, StepPage, WelcomePage
from tunehive.studio.tasks import run_in_background
from tunehive.studio.wizard import DatasetStep, ModelStep, TrainingStep

LAST_PROJECT_KEY = "last_project"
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
        self.step_pages: dict[str, QWidget] = {
            "dataset": self.dataset_step,
            "model": self.model_step,
            "training": self.training_step,
            "evaluation": StepPage(
                self.tr("Evaluation"),
                self.tr("Compare answers question by question and see what regressed."),
                "tunehive evaluate ID --run RUN --eval-set evals.jsonl",
            ),
            "export": StepPage(
                self.tr("Export"),
                self.tr("Export a version as a merged model or a LoRA adapter."),
                "tunehive export ID --version vN --out folder",
            ),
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
        self.top_bar.assistant_selected.connect(self.select_assistant)
        self.top_bar.new_assistant_requested.connect(self.ask_new_assistant)
        self.sidebar.step_selected.connect(self.show_step)
        self.overview.new_run_requested.connect(self.new_run)
        self.overview.run_opened.connect(self.open_run)
        self.welcome.open_requested.connect(self.open_project)
        self.welcome.create_requested.connect(self.create_project)
        self.dataset_step.continue_requested.connect(lambda: self.show_step("model"))
        self.dataset_step.changed.connect(self.training_step.setup.refresh)
        self.model_step.continue_requested.connect(lambda: self.show_step("training"))
        self.model_step.changed.connect(self.training_step.setup.refresh)
        self.training_step.setup.start_requested.connect(self.start_run)
        self.training_step.setup.go_to.connect(self.show_step)
        self.training_step.view.cancel_requested.connect(self.cancel_run)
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
        run_in_background(
            lambda: load_assistant(project, assistant_id), self._on_assistant_loaded, self._on_error
        )

    def _on_assistant_loaded(self, snapshot: AssistantSnapshot) -> None:
        if snapshot.assistant.assistant_id != self.assistant_id:
            return  # the user picked another assistant meanwhile
        self.snapshot = snapshot
        self.overview.set_snapshot(snapshot)
        self.sidebar.set_recent_runs(snapshot.runs)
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

    # --- runs -----------------------------------------------------------------------------

    def start_run(self) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            self.statusBar().showMessage(self.tr("Create an assistant first."), 10_000)
            return
        if self.active is not None:
            self.statusBar().showMessage(self.tr("A run is already in progress."), 10_000)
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
        active = self.active
        if active is None or not active.process.running:
            event.accept()
            return
        answer = QMessageBox.question(
            self,
            self.tr("Training is running"),
            self.tr(
                "Training stops when Studio closes. Cancel the run and quit? "
                "The run is kept as cancelled."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self.stop_active_run(timeout_seconds=30)
        event.accept()

    def stop_active_run(self, timeout_seconds: float) -> None:
        """Cancel the active run and wait for it, killing it if it does not stop in time."""
        active = self.active
        if active is None:
            return
        active.process.cancel(grace_seconds=timeout_seconds)
        deadline = time.monotonic() + timeout_seconds + 5
        app = QApplication.instance()
        while self.active is active and time.monotonic() < deadline:
            if app is not None:
                app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
            time.sleep(0.02)
        if self.active is active:  # the watcher never reported back
            active.process.kill()
            self._on_run_finished(active)
