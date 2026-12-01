"""Studio's main window: top bar, workflow sidebar, pages and the team panel."""

from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QStackedWidget, QVBoxLayout, QWidget

from tunehive.core.assistants.project import Assistant, Project
from tunehive.core.errors import TunehiveError
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.hardware import HardwareInfo
from tunehive.studio import text
from tunehive.studio.chrome import Sidebar, TeamPanel, TopBar
from tunehive.studio.data import (
    AssistantSnapshot,
    ProjectSnapshot,
    load_assistant,
    load_hardware,
    load_project,
)
from tunehive.studio.pages import NewAssistantDialog, OverviewPage, StepPage, WelcomePage
from tunehive.studio.tasks import run_in_background

LAST_PROJECT_KEY = "last_project"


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
        self.setWindowTitle("Tunehive Studio")
        self.resize(1320, 820)

        self.top_bar = TopBar()
        self.sidebar = Sidebar()
        self.team = TeamPanel()
        self.pages = QStackedWidget()
        self.welcome = WelcomePage()
        self.overview = OverviewPage()
        self.step_pages = {
            "dataset": StepPage(
                self.tr("Dataset"),
                self.tr("Choose a dataset, preview it and fix validation errors before training."),
                "tunehive check recipe.json",
            ),
            "model": StepPage(
                self.tr("Model"),
                self.tr("Pick a base model and check that it fits in your GPU memory."),
                "tunehive check recipe.json",
            ),
            "training": StepPage(
                self.tr("Training"),
                self.tr("Follow the loss curve, progress and remaining time of a run."),
                "tunehive train recipe.json --assistant ID",
            ),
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
        self.overview.new_run_requested.connect(lambda: self.show_step("dataset"))
        self.welcome.open_requested.connect(self.open_project)
        self.welcome.create_requested.connect(self.create_project)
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

    def _on_error(self, exc: Exception) -> None:
        message = text.error_message(exc.key) if isinstance(exc, TunehiveError) else str(exc)
        self.statusBar().showMessage(message, 10_000)

    # --- navigation and actions -----------------------------------------------------------

    def show_step(self, step: str) -> None:
        self.sidebar.select(step)
        page = self.overview if step == "overview" else self.step_pages[step]
        self.pages.setCurrentWidget(page)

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
                raise ValueError(text.error_message(exc.key)) from exc
            except ValidationError as exc:
                raise ValueError(
                    self.tr("That name can't be used. Avoid slashes and leading dots.")
                ) from exc

        dialog = NewAssistantDialog(create, self)
        if dialog.exec() and dialog.created is not None:
            self.assistant_id = dialog.created.assistant_id
            self.refresh()
