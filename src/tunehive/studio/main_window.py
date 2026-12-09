"""Studio's main window: top bar, workflow sidebar, pages and the team panel."""

import os
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, TextIO, cast

from pydantic import ValidationError
from PySide6.QtCore import QByteArray, QEventLoop, QSettings, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from tunehive.core.advice.approach import (
    DatasetFacts,
    Goal,
    Recommendation,
    gather_facts,
    recommend,
)
from tunehive.core.assistants.project import Assistant, Project
from tunehive.core.assistants.versions import (
    VersionRecord,
    create_documents_version,
    create_version,
    list_versions,
)
from tunehive.core.datasets.analysis import DatasetAnalysis
from tunehive.core.datasets.editing import DatasetEditor, EditRecord
from tunehive.core.datasets.lengths import LengthStats, measure_dataset_lengths
from tunehive.core.datasets.sources import DATA_DIR, DatasetRef, fetch_dataset
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.process import LOG_FILE as EVAL_LOG
from tunehive.core.evaluation.process import EvaluationJob, EvaluationProcess
from tunehive.core.eventlog.store import EventLog
from tunehive.core.export.export import EXPORT_RECORD, ExportRecord
from tunehive.core.export.process import ExportJob, ExportProcess
from tunehive.core.identity import LocalIdentity, set_display_name
from tunehive.core.jobs.child import PROCESS_CRASHED, JobResult
from tunehive.core.knowledge.base import Hit, IndexInfo, KnowledgeBase, knowledge_folder
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef
from tunehive.core.ssh.client import (
    ServerCheck,
    SshRun,
    SshServer,
    cancel_ssh_run,
    clean_ssh_run,
    fetch_ssh_result,
    install_on_server,
    needs_ssh_follow,
    poll_ssh_run,
    read_ssh_run,
    start_ssh_run,
)
from tunehive.core.ssh.facts import tunehive_hosts
from tunehive.core.ssh.hosts import list_hosts
from tunehive.core.ssh.models import download_on_server, model_status, send_model
from tunehive.core.ssh.protocol import ModelStatus
from tunehive.core.ssh.setup import check_login
from tunehive.core.sync.client import HubClient
from tunehive.core.sync.connection import HubConnection, load_connection
from tunehive.core.sync.registry import submit_version
from tunehive.core.sync.remote import fetch_result, needs_follow, pull_events, submit_run
from tunehive.core.synthetic.process import LOG_FILE as QUESTIONS_LOG
from tunehive.core.synthetic.process import QuestionJob, QuestionProcess, parse_progress
from tunehive.core.synthetic.questions import Review, template_settings
from tunehive.core.templates import TaskTemplate, TemplateRef, answer_instruction, resolve
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.history import RunHistory
from tunehive.core.training.process import CONFIG_FILE, TrainingProcess
from tunehive.core.updates import InstallInfo, UpdateCheck
from tunehive.protocol.events import Event, KnowledgeIndexed, KnowledgeIndexedPayload
from tunehive.protocol.hub_api import Team, TeamMember
from tunehive.protocol.jobs import JobInfo, WorkerInfo
from tunehive.protocol.registry import RegistryAssistant
from tunehive.studio import text
from tunehive.studio.analysis import AnalysisDialog
from tunehive.studio.approach import GOALS
from tunehive.studio.chrome import Sidebar, TeamPanel, TopBar
from tunehive.studio.compare_dialog import CompareDialog
from tunehive.studio.data import (
    DOCUMENTS_ONLY,
    AssistantSnapshot,
    EvaluationDetails,
    KnowledgeSnapshot,
    ProjectSnapshot,
    RunDetails,
    load_assistant,
    load_evaluation,
    load_hardware,
    load_knowledge,
    load_project,
    load_run,
)
from tunehive.studio.draft import RunDraft, ssh_host
from tunehive.studio.editor import DataEditorPage
from tunehive.studio.evaluation import EvaluationPage
from tunehive.studio.export import ExportPage
from tunehive.studio.hub_dialog import HubDialog
from tunehive.studio.jobs import JobBridge
from tunehive.studio.knowledge import KnowledgePage
from tunehive.studio.labeling import LabelingPage, LabelingSnapshot
from tunehive.studio.notify import Notifier
from tunehive.studio.pages import NewAssistantDialog, OverviewPage, WelcomePage
from tunehive.studio.palette import Command, run_palette
from tunehive.studio.privacy import PrivacyDialog
from tunehive.studio.profile import DEFAULT_AVATAR_COLOR, ProfileDialog
from tunehive.studio.publish import PublishPage
from tunehive.studio.questions import QuestionsPage, QuestionsSnapshot
from tunehive.studio.screens import Screen
from tunehive.studio.server_dialog import ServerDialog
from tunehive.studio.sync import SyncClient
from tunehive.studio.system_info import THIS_COMPUTER, ServerTab, SystemInfoDialog
from tunehive.studio.tasks import run_in_background, run_with_progress, run_with_updates
from tunehive.studio.theme import THEME_KEY, ThemeName, apply_theme, current_theme
from tunehive.studio.tokens_dialog import TokensDialog
from tunehive.studio.try_dialog import TryDialog
from tunehive.studio.updates import UpdatesCard
from tunehive.studio.widgets import fit_to_screen
from tunehive.studio.wizard import DatasetStep, ModelStep, TrainingStep

LAST_PROJECT_KEY = "last_project"
AVATAR_COLOR_KEY = "profile/avatar_color"
GEOMETRY_KEY = "window/geometry"
REMOTE_POLL_MS = 3000
SERVER_CHECK_MS = 120_000
"""How often Studio checks that it can still log in to its SSH servers."""
DEVELOPER_MODE_KEY = "training/developer_mode"
"""Developer mode is on until the user turns it off (the first user trains models)."""

SSH_RETRY_KEYS = frozenset({"ssh.unreachable", "ssh.timeout", "ssh.unknown_host"})
"""Connection problems that following a run on an SSH server rides out."""


def _as_tunehive_error(exc: Exception) -> TunehiveError:
    return exc if isinstance(exc, TunehiveError) else TunehiveError("ssh.server_error", host="")


LAST_EVAL_SET_KEY = "last_eval_set"
QUESTIONS_MODEL_KEY = "questions/model"
ADVICE_GOAL_KEY = "advice/goal"
DOCUMENTS_EVALUATION_STEPS = frozenset(
    {"approach.next.evaluate_documents", "approach.next.create_documents_version"}
)
SHORTCUTS: dict[str, str] = {
    "palette": "Ctrl+K",
    "home": "Ctrl+1",
    "prepare": "Ctrl+2",
    "results": "Ctrl+3",
    "new_run": "Ctrl+N",
    "latest": "Ctrl+L",
    "try": "Ctrl+T",
    "evaluate": "Ctrl+E",
    "reuse": "Ctrl+Shift+R",
    "compare": "Ctrl+Shift+C",
    "theme": "Ctrl+Shift+L",
    "refresh": "F5",
    "open_project": "Ctrl+O",
}
"""Keyboard shortcuts; the command palette (Ctrl+K) lists them next to each command."""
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


class RemoteFollow:
    """A run training on a server that this window follows: a team server through the
    Hub, or (with ``ssh_host``) the user's own server over SSH."""

    def __init__(self, run_dir: Path, history: RunHistory, ssh_host: str | None = None) -> None:
        self.run_dir = run_dir
        self.history = history
        self.job: JobInfo | None = None
        self.ssh_host = ssh_host
        self.ssh_run: SshRun | None = None
        self.unreachable = False
        """The last poll could not reach the SSH server (the run goes on there)."""
        self.polling = False


class ActiveEvaluation:
    """An evaluation started from this window, and the files it writes to."""

    def __init__(
        self, process: EvaluationProcess, bridge: JobBridge, log: EventLog, log_file: TextIO
    ) -> None:
        self.process = process
        self.bridge = bridge
        self.log = log
        self.log_file = log_file
        self.run_id = process.job.run_id or DOCUMENTS_ONLY

    def close(self) -> None:
        self.log.close()
        self.log_file.close()


class ActiveQuestions:
    """Question writing started from this window, and the files it writes to."""

    def __init__(
        self, process: QuestionProcess, bridge: JobBridge, log: EventLog, log_file: TextIO
    ) -> None:
        self.process = process
        self.bridge = bridge
        self.log = log
        self.log_file = log_file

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
        self.writing_questions: ActiveQuestions | None = None
        self.setWindowTitle("Tunehive Studio")
        saved_geometry = settings.value(GEOMETRY_KEY)
        if not isinstance(saved_geometry, QByteArray) or not self.restoreGeometry(saved_geometry):
            fit_to_screen(self, 1320, 820)

        self.top_bar = TopBar()
        self.sidebar = Sidebar()
        self.team = TeamPanel()
        self.pages = QStackedWidget()
        self.welcome = WelcomePage()
        self.overview = OverviewPage()
        self.dataset_step = DatasetStep(self.draft)
        self.model_step = ModelStep(self.draft)
        self.training_step = TrainingStep(self.draft, self)
        self.evaluation_page = EvaluationPage()
        self.export_page = ExportPage()
        self.publish_page = PublishPage()
        self.knowledge_page = KnowledgePage()
        self.labeling_page = LabelingPage()
        self.questions_page = QuestionsPage()
        self.editor_page = DataEditorPage()
        self.prepare = Screen(
            [
                ("dataset", self.tr("Dataset"), self.dataset_step),
                ("labels", self.tr("Labels"), self.labeling_page),
                ("knowledge", self.tr("Documents"), self.knowledge_page),
                ("questions", self.tr("Questions"), self.questions_page),
                ("model", self.tr("Base model"), self.model_step),
                ("settings", self.tr("Settings"), self.training_step.setup),
            ]
        )
        self.results = Screen(
            [
                ("training", self.tr("Training"), self.training_step.view),
                ("evaluation", self.tr("Evaluation"), self.evaluation_page),
                ("export", self.tr("Export"), self.export_page),
                ("publish", self.tr("Publish"), self.publish_page),
            ]
        )
        self.step_pages: dict[str, QWidget] = {**self.prepare.pages, **self.results.pages}
        self.pages.addWidget(self.welcome)
        self.pages.addWidget(self.editor_page)
        self.pages.addWidget(self.overview)
        self.pages.addWidget(self.prepare)
        self.pages.addWidget(self.results)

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

        self.top_bar.set_user(identity, self.avatar_color())
        self.notifier = Notifier(self, settings)
        self.sync = SyncClient(_saved_connection(), self)
        self.sync.team_changed.connect(self._on_team)
        self.sync.status_changed.connect(self._on_hub_status)
        self.top_bar.hub_requested.connect(self.ask_hub)
        self.top_bar.server_requested.connect(self.ask_server)
        self.top_bar.environment_requested.connect(self.show_environment)
        self.top_bar.theme_toggle_requested.connect(self.toggle_theme)
        self.top_bar.profile_requested.connect(self.show_profile)
        self._on_hub_status(self.sync.state, self.sync.error_key)
        self.top_bar.assistant_selected.connect(self.select_assistant)
        self.top_bar.new_assistant_requested.connect(self.ask_new_assistant)
        self.sidebar.step_selected.connect(self.show_step)
        self.prepare.tab_selected.connect(self.show_tab)
        self.results.tab_selected.connect(self.show_tab)
        self.training_step.view.new_run_requested.connect(self.new_run)
        self.dataset_step.changed.connect(self._mark_prepared)
        self.model_step.changed.connect(self._mark_prepared)
        self.overview.new_run_requested.connect(self.new_run)
        self.overview.latest_run.open_requested.connect(self.open_run)
        self.overview.latest_run.try_requested.connect(self.try_run)
        self.overview.latest_run.evaluate_requested.connect(self.open_evaluation)
        self.overview.latest_run.reuse_requested.connect(self.reuse_run)
        self.overview.run_opened.connect(self.open_run)
        self.overview.version_opened.connect(self.open_evaluation)
        self.overview.approach.step_requested.connect(self.follow_advice)
        self.overview.approach.goal_changed.connect(self._on_advice_goal_changed)
        self.sidebar.run_opened.connect(self.open_run)
        self.welcome.open_requested.connect(self.open_project)
        self.welcome.create_requested.connect(self.create_project)
        self.dataset_step.continue_requested.connect(lambda: self.show_step("model"))
        self.dataset_step.changed.connect(self.measure_lengths)
        self.dataset_step.fetch_requested.connect(self.fetch_dataset)
        self.dataset_step.edit_requested.connect(self.open_editor)
        self.dataset_step.analyze_requested.connect(self.analyze_dataset)
        self.dataset_step.privacy_requested.connect(self.check_personal_data)
        labels = self.labeling_page
        labels.file_chosen.connect(self.start_labeling)
        labels.labeling_selected.connect(self.load_labeling)
        labels.label_requested.connect(self.label_items)
        labels.labels_requested.connect(self.label_groups)
        labels.add_label_requested.connect(self.add_label)
        labels.rename_label_requested.connect(self.rename_label)
        labels.merge_label_requested.connect(self.merge_labels)
        labels.delete_label_requested.connect(self.delete_label)
        labels.suggest_requested.connect(self.suggest_labels)
        labels.export_requested.connect(self.use_labels)
        self.editor_page.back_requested.connect(self.close_editor)
        self.editor_page.save_requested.connect(self.save_edited_dataset)
        self.editor_page.feedback_requested.connect(self.import_feedback)
        self.model_step.continue_requested.connect(lambda: self.show_step("training"))
        self.model_step.changed.connect(self.measure_lengths)
        self.training_step.setup.start_requested.connect(self.start_run)
        self.training_step.setup.go_to.connect(self.show_step)
        self.training_step.setup.ssh_check_requested.connect(self.check_ssh_server)
        self.training_step.setup.ssh_setup_requested.connect(self.setup_ssh_server)
        setup_ = self.training_step.setup
        setup_.ssh_model_check_requested.connect(self.check_server_model)
        setup_.ssh_model_download_requested.connect(self.download_server_model)
        setup_.ssh_model_send_requested.connect(self.send_server_model)
        setup_.tokens_requested.connect(self.show_tokens)
        saved_mode = self.settings.value(DEVELOPER_MODE_KEY, "true")
        setup_.set_developer_mode(str(saved_mode).lower() != "false")
        setup_.developer_mode_changed.connect(
            lambda on: self.settings.setValue(DEVELOPER_MODE_KEY, "true" if on else "false")
        )
        self.training_step.view.cancel_requested.connect(self.cancel_run)
        self.training_step.view.evaluate_requested.connect(self.open_evaluation)
        self.training_step.view.reuse_requested.connect(self.reuse_run)
        self.training_step.view.rerun_requested.connect(self.reuse_run)
        self.training_step.view.try_requested.connect(self.try_run)
        self.sidebar.compare_requested.connect(self.compare_runs)
        self.evaluation_page.run_selected.connect(self.load_evaluation)
        self.evaluation_page.evaluate_requested.connect(self.start_evaluation)
        self.evaluation_page.evaluate_documents_requested.connect(self.start_documents_evaluation)
        self.evaluation_page.cancel_requested.connect(self.cancel_evaluation)
        self.evaluation_page.create_version_requested.connect(self.create_version)
        self.export_page.export_requested.connect(self.start_export)
        self.export_page.cancel_requested.connect(self.cancel_export)
        self.publish_page.refresh_requested.connect(self.load_registry)
        self.knowledge_page.add_requested.connect(self.add_documents)
        self.knowledge_page.remove_requested.connect(self.remove_document)
        self.knowledge_page.index_requested.connect(self.index_documents)
        self.knowledge_page.search_requested.connect(self.search_documents)
        self.knowledge_page.privacy_requested.connect(self.check_documents_personal_data)
        questions = self.questions_page
        saved_model = settings.value(QUESTIONS_MODEL_KEY)
        if isinstance(saved_model, str) and saved_model:
            questions.model.setText(saved_model)
        questions.generate_requested.connect(self.write_questions)
        questions.cancel_requested.connect(self.cancel_questions)
        questions.generation_selected.connect(self.load_questions)
        questions.review_requested.connect(self.review_questions)
        questions.edit_requested.connect(self.edit_question)
        questions.export_requested.connect(self.use_approved_questions)
        questions.dataset_requested.connect(lambda: self.show_step("dataset"))
        self.publish_page.action_requested.connect(self.registry_action)
        last_eval_set = settings.value(LAST_EVAL_SET_KEY)
        if isinstance(last_eval_set, str) and last_eval_set and Path(last_eval_set).is_file():
            self.evaluation_page.set_eval_set(Path(last_eval_set))
        self.remote_runs: dict[str, RemoteFollow] = {}
        self._remote_scanned = False
        self.team_members: list[TeamMember] = []
        self._embedder: Any = None
        """The embedding model, loaded once (indexing or searching) and reused."""
        self.remote_timer = QTimer(self)
        self.remote_timer.setInterval(REMOTE_POLL_MS)
        self.remote_timer.timeout.connect(self.poll_remote_runs)
        self.remote_timer.start()
        self._show_no_project()
        self._install_shortcuts()
        self.server_timer = QTimer(self)
        self.server_timer.setInterval(SERVER_CHECK_MS)
        self.server_timer.timeout.connect(self.check_servers)
        self.top_bar.set_servers(tunehive_hosts(), "none")
        if detect_hardware:  # imports torch: slow, so tests can skip it
            run_in_background(load_hardware, self._on_hardware, lambda _: self._on_hardware(None))
            # Tests skip this too: it would log in to the developer's real servers.
            self.check_servers()
            self.server_timer.start()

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
        self.remote_runs.clear()
        self._remote_scanned = False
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

    def assistant_template(self) -> TaskTemplate | None:
        """The selected assistant's task template (None without one). Raises
        TunehiveError for a template version this Tunehive doesn't have."""
        assistant = next((a for a in self.assistants if a.assistant_id == self.assistant_id), None)
        return resolve(assistant.template) if assistant is not None else None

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
        if self.project is not None and not self._remote_scanned:
            self._remote_scanned = True
            self.follow_remote_runs(self.project)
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
        try:
            advice = resolve(snapshot.assistant.template)
        except TunehiveError:
            advice = None  # the overview says why; training advice is optional
        self.training_step.setup.set_template(advice)
        self.overview.set_snapshot(snapshot)
        self.refresh_advice()
        self._show_latest_run(snapshot)
        self.sidebar.set_recent_runs(snapshot.runs)
        # The page wants versions oldest first; the snapshot lists them newest first.
        oldest_first = list(reversed(snapshot.versions))
        self.evaluation_page.set_runs(snapshot.runs, oldest_first, snapshot.has_documents)
        if self.project is not None:
            self.export_page.set_versions(
                self.project.root, snapshot.assistant.assistant_id, oldest_first
            )
        if self.pages.currentWidget() is self.welcome:
            self.show_step("overview")

    def _show_latest_run(self, snapshot: AssistantSnapshot) -> None:
        """The newest run on the home page: live if it trains here or on a server."""
        if not snapshot.runs:
            return
        latest = snapshot.runs[0]
        if self.active is not None and self.active.history.run_id == latest.run_id:
            self.overview.show_latest(latest, self.active.history, live=True)
            return
        follow = self.remote_runs.get(latest.run_id)
        if follow is not None:
            self.overview.show_latest(latest, follow.history, live=True)
            return
        project, assistant_id = self.project, snapshot.assistant.assistant_id
        if project is None:
            return
        self.overview.show_latest(latest, None, live=False)

        def show(details: RunDetails) -> None:
            card = self.overview.latest_run
            if not isValid(card):
                return  # the window closed meanwhile
            if card.summary is not None and card.summary.run_id == latest.run_id:
                self.overview.show_latest(latest, details.history, live=False)

        run_in_background(
            lambda: load_run(project, assistant_id, latest.run_id), show, lambda _exc: None
        )

    def _refresh_latest_run(self, run_id: str) -> None:
        card = self.overview.latest_run
        if card.summary is not None and card.summary.run_id == run_id:
            card.refresh()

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
        """Show a sidebar entry ("overview", "prepare", "results") or a step by its key.

        "training" means the training step as it stands: its settings before a run is
        started, the run afterwards."""
        if step == "overview":
            self.sidebar.select("overview")
            self.pages.setCurrentWidget(self.overview)
            self.refresh_advice()
            return
        if step == "prepare":
            step = self.prepare.current_tab()
        elif step == "results":
            step = self.results.current_tab()
        elif step == "training" and self.training_step.showing_setup:
            step = "settings"
        self.show_tab(step)

    def show_tab(self, step: str) -> None:
        """Show one tab of the Prepare or Results screen."""
        if step == "publish":
            self.load_registry()
        if step == "knowledge":
            self.load_knowledge()
        if step == "labels":
            self.load_labeling()
        if step == "questions":
            self.load_questions()
        if step == "settings":
            self.training_step.show_setup()
            self.refresh_workers()
            self.refresh_ssh_hosts()
        if step == "training":
            latest = self.latest_run_id()
            if self.training_step.view.history is None and latest is not None:
                self.open_run(latest)  # nothing open yet: the newest run
                return
            self.training_step.show_view()
        screen = self.prepare if step in self.prepare.pages else self.results
        screen.show_tab(step)
        self.sidebar.select("prepare" if screen is self.prepare else "results")
        self.pages.setCurrentWidget(screen)
        self._mark_prepared()

    def current_step(self) -> str:
        """The key of the page shown: "overview", a step, or another page's object name."""
        current = self.pages.currentWidget()
        if current is self.overview:
            return "overview"
        if isinstance(current, Screen):
            return current.current_tab()
        return current.objectName() if current is not None else ""

    def _mark_prepared(self) -> None:
        """Check marks on the Prepare tabs that are done."""
        self.prepare.set_done("dataset", self.draft.preview is not None)
        self.prepare.set_done("model", self.draft.model is not None)

    def latest_run_id(self) -> str | None:
        """The run in progress here, else the assistant's newest run."""
        if self.active is not None:
            return self.active.history.run_id
        snapshot = self.snapshot
        return snapshot.runs[0].run_id if snapshot is not None and snapshot.runs else None

    def latest_finished_run_id(self) -> str | None:
        snapshot = self.snapshot
        if snapshot is None:
            return None
        return next((r.run_id for r in snapshot.runs if r.status == "finished"), None)

    def compare_runs(self) -> None:
        """Open the comparison of the assistant's finished runs (newest first)."""
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return

        def load() -> list[RunDetails]:
            finished = [r for r in project.list_runs(assistant_id) if r.status == "finished"]
            return [load_run(project, assistant_id, r.run_id) for r in finished]

        def show(runs: list[RunDetails]) -> None:
            CompareDialog(runs, self).exec()

        run_in_background(load, show, self._on_error)

    def try_run(self, run_id: str) -> None:
        """Ask a finished run your own questions (generation runs in a subprocess)."""
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        if (busy := self.busy_message()) is not None:
            self.statusBar().showMessage(busy, 10_000)
            return
        TryDialog(project.runs_dir(assistant_id) / run_id, run_id, self).exec()

    def reuse_run(self, run_id: str, num_epochs: float | None = None) -> None:
        """Set up a new run with a finished run's dataset, base model and settings
        (with ``num_epochs`` instead of the run's, when an advisor suggested it)."""
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        config_path = project.runs_dir(assistant_id) / run_id / CONFIG_FILE
        try:
            config = TrainingConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.statusBar().showMessage(
                self.tr("The settings of this run could not be read."), 10_000
            )
            return
        draft = self.draft
        draft.method = config.method
        draft.num_epochs = config.num_epochs if num_epochs is None else num_epochs
        draft.batch_size = config.batch_size
        draft.max_length = config.max_length
        draft.learning_rate = config.learning_rate
        draft.lora_r = config.lora.r
        draft.gradient_checkpointing = config.gradient_checkpointing
        draft.advanced = config.advanced
        draft.device = config.device
        self.training_step.setup.set_developer_mode(True)  # the exact values, not a preset
        if config.dataset_path.is_file():
            self.dataset_step.load(config.dataset_path)
        self.model_step.check(config.model)
        self.training_step.show_setup()
        self.show_step("training")
        self.statusBar().showMessage(
            self.tr(
                "The settings of run %1 are loaded. Change what you want to try, then start."
            ).replace("%1", text.short_run(run_id)),
            15_000,
        )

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
        target = self.draft.target
        # A run on a training server doesn't use this computer's GPU.
        if target is None and (busy := self.busy_message()) is not None:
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
        if (host := ssh_host(target)) is not None:
            self.start_ssh_run(config, host)
            return
        if target is not None:
            self.start_remote_run(config, target)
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

    # --- reviewing and fixing a dataset ----------------------------------------------------

    def open_editor(self, path: Path) -> None:
        page = self.editor_page
        connection = self.sync.connection
        builder = self.sync.role in ("builder", "reviewer", "admin")
        self.statusBar().showMessage(self.tr("Opening the dataset…"))

        def opened(editor: DatasetEditor) -> None:
            self.statusBar().clearMessage()
            page.set_editor(editor, feedback_available=connection is not None and builder)
            self.pages.setCurrentWidget(page)

        def failed(exc: Exception) -> None:
            self.statusBar().clearMessage()
            self._on_error(exc)

        run_in_background(lambda: DatasetEditor.open(path), opened, failed)

    def close_editor(self) -> None:
        if self.editor_page.dirty and not self.confirm(
            self.tr("Leave without saving?"),
            self.tr("Your changes to the dataset are not saved. The original file is unchanged."),
        ):
            return
        self.editor_page.dirty = False
        self.show_step("dataset")

    def save_edited_dataset(self, target: Path) -> None:
        editor = self.editor_page.editor
        if editor is None:
            return
        actor = self.identity.user_id

        def done(record: EditRecord) -> None:
            self.editor_page.dirty = False
            self.statusBar().showMessage(
                self.tr("Saved %1 rows to %2. Training will use the fixed file.")
                .replace("%1", text.integer(record.rows_after))
                .replace("%2", target.name),
                10_000,
            )
            self.show_step("dataset")
            self.dataset_step.load(target)

        def failed(exc: Exception) -> None:
            self.editor_page.show_status(text.exception_message(exc), error=True)

        run_in_background(lambda: editor.save(target, actor), done, failed)

    def import_feedback(self) -> None:
        connection, assistant_id = self.sync.connection, self.assistant_id
        page = self.editor_page
        if connection is None or assistant_id is None:
            return
        names = {m.user_id: m.display_name for m in self.team_members}

        def load() -> list[tuple[str, str, str]]:
            with HubClient(connection) as client:
                items = client.feedback(assistant_id).items
            rows = []
            for item in items:
                if item.rating != "down":
                    continue
                who = names.get(item.user_id, item.user_id)
                note = (
                    self.tr("Rated 👎 in Chat by %1 (%2).")
                    .replace("%1", who)
                    .replace("%2", item.version_id)
                )
                if item.comment:
                    note += " " + self.tr("Comment: %1").replace("%1", item.comment)
                rows.append((item.question, item.answer, note))
            return rows

        def done(rows: list[tuple[str, str, str]]) -> None:
            added = page.add_feedback_rows(rows)
            page.show_status(
                self.tr("%1 answers rated 👎 were added as rows to fix.").replace(
                    "%1", text.integer(added)
                )
                if added
                else self.tr("No new answers rated 👎 for this assistant."),
                error=False,
            )

        def failed(exc: Exception) -> None:
            page.show_status(text.exception_message(exc), error=True)

        run_in_background(load, done, failed)

    # --- data analysis and labels ------------------------------------------------------------

    def analyze_dataset(self, path: Path) -> None:
        """Open the analysis of a dataset file (read and analyzed in the background)."""
        from tunehive.core.datasets.analysis import analyze_rows, row_text
        from tunehive.core.datasets.loading import load_rows

        def work() -> tuple[DatasetAnalysis, list[str]]:
            rows = load_rows(path).rows
            analysis = analyze_rows(rows)
            texts = [row_text(row, analysis.kind, analysis.text_column) for row in rows]
            return analysis, texts

        def show(result: tuple[DatasetAnalysis, list[str]]) -> None:
            analysis, texts = result
            dialog = AnalysisDialog(path.name, analysis, texts, self._shared_embedder, self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()

        run_in_background(work, show, self._on_error)

    def check_personal_data(self, path: Path) -> None:
        """Open the personal data check for a dataset file (read in the background)."""
        from tunehive.core.datasets.loading import read_rows
        from tunehive.core.privacy.masking import (
            DATA_DIR,
            MaskingProfile,
            MaskingRecord,
            list_profiles,
            save_profile,
            scan_rows,
            write_masked_copy,
        )

        project = self.project
        if project is None:
            return
        actor, assistant_id = self.identity.user_id, self.assistant_id

        def read() -> tuple[list[dict[str, Any]], list[MaskingProfile]]:
            return read_rows(path), list_profiles(project)

        def apply(profile: MaskingProfile) -> MaskingRecord:
            with project.event_log() as log:
                return write_masked_copy(
                    project, path, profile, actor, assistant_id=assistant_id, sink=log.record
                )

        def save(profile: MaskingProfile) -> None:
            save_profile(project, profile)

        def show(result: tuple[list[dict[str, Any]], list[MaskingProfile]]) -> None:
            rows, profiles = result
            columns = list(dict.fromkeys(column for row in rows for column in row))
            dialog = PrivacyDialog(
                path.name,
                columns,
                profiles,
                scan=lambda profile: scan_rows(rows, profile),
                apply=apply,
                save=save,
                output_folder=project.root / DATA_DIR,
                parent=self,
            )
            dialog.masked.connect(self.dataset_step.load)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()

        run_in_background(read, show, self._on_error)

    def _shared_embedder(self) -> Any:
        """The default embedding model, loaded once and shared (documents, labels)."""
        from tunehive.core.evaluation.embeddings import DEFAULT_SEMANTIC_MODEL, TransformerEmbedder

        embedder = self._embedder
        if embedder is None or getattr(embedder, "model_id", None) != DEFAULT_SEMANTIC_MODEL.ref:
            embedder = TransformerEmbedder()
            self._embedder = embedder
        return embedder

    def load_labeling(self, labeling_id: str | None = None) -> None:
        project = self.project
        if project is None:
            return
        page = self.labeling_page
        current = page.snapshot.record.labeling_id if page.snapshot.record else None
        wanted = labeling_id or current

        def load() -> LabelingSnapshot:
            from tunehive.core.labeling.store import list_labelings, open_labeling

            records = list_labelings(project)
            ids = [r.labeling_id for r in records]
            chosen = wanted if wanted in ids else None
            if chosen is None and ids:
                chosen = ids[0]
            if chosen is None:
                return LabelingSnapshot(records)
            labeling = open_labeling(project, chosen)
            return LabelingSnapshot(
                records,
                labeling.record,
                labeling.items,
                labeling.counts(),
                [item.id for item in labeling.next_items(len(labeling.items))],
            )

        def failed(exc: Exception) -> None:
            page.set_busy(False)
            page.show_status(text.exception_message(exc), error=True)

        def show(snapshot: LabelingSnapshot) -> None:
            if self.project is project:
                page.set_busy(False)
                page.set_snapshot(snapshot)

        run_in_background(load, show, failed)

    def start_labeling(self, path: Path) -> None:
        project = self.project
        if project is None:
            return
        page = self.labeling_page
        from tunehive.core.datasets.analysis import guess_label_column, guess_text_column
        from tunehive.core.datasets.loading import load_rows

        def columns() -> tuple[list[str], str | None, str | None]:
            rows = load_rows(path).rows
            names = list(dict.fromkeys(str(key) for row in rows for key in row))
            return names, guess_text_column(rows), guess_label_column(rows)

        def ask(found: tuple[list[str], str | None, str | None]) -> None:
            names, text_column, label_column = found
            choice = page.ask_columns(path, names, text_column, label_column)
            if choice is None:
                return
            actor = self.identity.user_id
            page.set_busy(True, self.tr("Reading the texts…"))

            def create() -> str:
                from tunehive.core.labeling.store import create_labeling

                labeling = create_labeling(
                    project, path, actor, text_column=choice[0], label_column=choice[1]
                )
                return labeling.record.labeling_id

            def failed(exc: Exception) -> None:
                page.set_busy(False)
                page.show_status(text.exception_message(exc), error=True)

            run_in_background(create, self.load_labeling, failed)

        run_in_background(columns, ask, self._on_error)

    def _change_labeling(self, change: Callable[[Any], object]) -> None:
        """Apply a change to the shown labeling in the background, then show it again."""
        project = self.project
        page = self.labeling_page
        record = page.snapshot.record
        if project is None or record is None:
            return
        page.set_busy(True)

        def work() -> object:
            from tunehive.core.labeling.store import open_labeling

            return change(open_labeling(project, record.labeling_id))

        def failed(exc: Exception) -> None:
            page.set_busy(False)
            page.show_status(text.exception_message(exc), error=True)
            self.load_labeling(record.labeling_id)

        run_in_background(work, lambda _r: self.load_labeling(record.labeling_id), failed)

    def label_items(self, ids: list[int], name: str | None) -> None:
        actor = self.identity.user_id
        self._change_labeling(lambda labeling: labeling.set_label(set(ids), name, actor))

    def label_groups(self, groups: dict[str, list[int]]) -> None:
        actor = self.identity.user_id

        def apply(labeling: Any) -> int:
            return sum(labeling.set_label(set(ids), name, actor) for name, ids in groups.items())

        self._change_labeling(apply)

    def add_label(self, name: str) -> None:
        self._change_labeling(lambda labeling: labeling.add_label(name))

    def rename_label(self, old: str, new: str) -> None:
        actor = self.identity.user_id
        self._change_labeling(lambda labeling: labeling.rename_label(old, new, actor))

    def merge_labels(self, source: str, target: str) -> None:
        actor = self.identity.user_id
        self._change_labeling(lambda labeling: labeling.merge_labels(source, target, actor))

    def delete_label(self, name: str) -> None:
        count = self.labeling_page.snapshot.counts.get(name, 0)
        if count and not self.confirm(
            self.tr("Delete %1?").replace("%1", name),
            self.tr("%1 texts with this label will have no label. The history keeps it.").replace(
                "%1", text.integer(count)
            ),
        ):
            return
        actor = self.identity.user_id
        self._change_labeling(lambda labeling: labeling.delete_label(name, actor))

    def suggest_labels(self) -> None:
        from tunehive.core.labeling.suggest import suggest_labels

        page = self.labeling_page
        page.show_status(self.tr("Loading the embedding model (downloaded once, about 470 MB)…"))
        embedder = self._shared_embedder
        self._change_labeling(lambda labeling: suggest_labels(labeling, embedder()))

    def use_labels(self) -> None:
        """Save the labels as a dataset and an eval set, and choose them."""
        from tunehive.core.labeling.store import open_labeling
        from tunehive.core.labeling.suggest import ExportedLabels, export_labels

        project = self.project
        page = self.labeling_page
        record = page.snapshot.record
        if project is None or record is None:
            return

        def done(exported: ExportedLabels) -> None:
            self.dataset_step.load(exported.train_path)
            if exported.eval_path is not None:
                self.settings.setValue(LAST_EVAL_SET_KEY, str(exported.eval_path))
                self.evaluation_page.set_eval_set(exported.eval_path)
            page.show_status(
                self.tr(
                    "Saved %1 labeled texts for training and %2 for evaluation in the project's "
                    "data folder. They are chosen as the dataset and the eval set."
                )
                .replace("%1", text.integer(exported.train_rows))
                .replace("%2", text.integer(exported.eval_rows))
            )

        def failed(exc: Exception) -> None:
            page.show_status(text.exception_message(exc), error=True)

        run_in_background(
            lambda: export_labels(project, open_labeling(project, record.labeling_id)),
            done,
            failed,
        )

    # --- questions from the documents -------------------------------------------------------

    def load_questions(self, generation_id: str | None = None) -> None:
        """Show the assistant's generations and one of them (default: the shown one, else
        the newest)."""
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        wanted = generation_id or self.questions_page.snapshot.generation_id

        def load() -> QuestionsSnapshot:
            from tunehive.core.synthetic.review import load_generation
            from tunehive.core.synthetic.run import list_generations

            base = KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))
            records = list_generations(project, assistant_id)
            ids = [r.generation_id for r in records]
            chosen = wanted if wanted in ids else None
            if chosen is None and ids:
                chosen = ids[0]  # the newest
            candidates = []
            if chosen is not None:
                candidates = load_generation(project, assistant_id, chosen)[1]
            return QuestionsSnapshot(len(base.documents()), records, chosen, candidates)

        def show(snapshot: QuestionsSnapshot) -> None:
            if self.assistant_id == assistant_id:
                self.questions_page.set_snapshot(snapshot)

        run_in_background(load, show, self._on_error)

    def write_questions(self, model: str, count: int) -> None:
        project, assistant_id = self.project, self.assistant_id
        page = self.questions_page
        if project is None or assistant_id is None:
            return
        if (busy := self.busy_message()) is not None:
            page.show_status(busy, error=True)
            return
        from tunehive.core.synthetic.run import new_generation_id

        try:
            template = self.assistant_template()
        except TunehiveError as exc:
            page.show_status(text.error_message(exc.key, exc.params), error=True)
            return
        self.settings.setValue(QUESTIONS_MODEL_KEY, model)
        folder = Path(model)
        ref = (
            ModelRef(source="local", ref=str(folder.resolve()))
            if folder.is_absolute() and folder.is_dir()
            else ModelRef(source="hf", ref=model)
        )
        job = QuestionJob(
            project_root=project.root,
            assistant_id=assistant_id,
            generation_id=new_generation_id(),
            model=ref,
            actor=self.identity.user_id,
            settings=template_settings(template, count=count),
        )
        bridge = JobBridge(self)
        process = QuestionProcess(job, bridge.emit_event, bridge.emit_log)
        active = ActiveQuestions(
            process,
            bridge,
            project.event_log(),
            (process.job_dir / QUESTIONS_LOG).open("a", encoding="utf-8"),
        )
        self.writing_questions = active

        def on_log(line: str) -> None:
            active.log_file.write(line + "\n")
            progress = parse_progress(line)
            if progress is not None and self.writing_questions is active:
                page.show_progress(*progress)

        bridge.event_received.connect(active.log.record)
        bridge.log_received.connect(on_log)
        bridge.finished.connect(lambda result: self._on_questions_finished(active, result))
        bridge.crashed.connect(lambda _message: self._on_questions_finished(active, None))
        page.set_busy(True, generating=True)
        page.show_status(self.tr("Loading the model (downloaded once)…"))
        process.start()
        bridge.watch(process.wait)

    def _on_questions_finished(self, active: ActiveQuestions, result: object) -> None:
        if self.writing_questions is not active:
            return
        self.writing_questions = None
        active.close()
        page = self.questions_page
        page.set_busy(False)
        outcome = result if isinstance(result, JobResult) else JobResult(status="failed")
        if outcome.status == "failed":
            message = text.error_message(outcome.error_code or PROCESS_CRASHED)
            page.show_status(
                self.tr("Writing questions failed: %1").replace("%1", message), error=True
            )
            self.notifier.notify(self.tr("Writing questions failed"), message, "failure")
        elif outcome.status == "cancelled":
            page.show_status(self.tr("Stopped. The questions written so far are kept."))
        else:
            page.show_status(self.tr("Done. Review the questions below."))
            self.notifier.notify(
                self.tr("Questions written"),
                self.tr("Review them: only approved questions are used."),
                "success",
            )
        self.load_questions(active.process.job.generation_id)

    def cancel_questions(self) -> None:
        if self.writing_questions is not None:
            self.writing_questions.process.cancel()

    def _change_questions(self, change: Callable[[Project, str, str], object]) -> None:
        """Apply a review change to the shown generation, then show it again."""
        project, assistant_id = self.project, self.assistant_id
        generation_id = self.questions_page.snapshot.generation_id
        if project is None or assistant_id is None or generation_id is None:
            return
        page = self.questions_page

        def failed(exc: Exception) -> None:
            page.show_status(text.exception_message(exc), error=True)

        run_in_background(
            lambda: change(project, assistant_id, generation_id),
            lambda _result: self.load_questions(generation_id),
            failed,
        )

    def review_questions(self, ids: list[str], review: str) -> None:
        from tunehive.core.synthetic.review import set_review

        actor = self.identity.user_id
        decision = cast(Review, review)
        self._change_questions(
            lambda project, assistant_id, generation_id: set_review(
                project, assistant_id, generation_id, set(ids), decision, actor
            )
        )

    def edit_question(self, candidate_id: str, question: str, answer: str) -> None:
        from tunehive.core.synthetic.review import edit_pair

        actor = self.identity.user_id
        self._change_questions(
            lambda project, assistant_id, generation_id: edit_pair(
                project, assistant_id, generation_id, candidate_id, question, answer, actor
            )
        )

    def use_approved_questions(self) -> None:
        """Save the approved pairs as a dataset and an eval set, and choose them."""
        from tunehive.core.synthetic.review import ExportedQuestions, export_approved

        project, assistant_id = self.project, self.assistant_id
        generation_id = self.questions_page.snapshot.generation_id
        page = self.questions_page
        if project is None or assistant_id is None or generation_id is None:
            page.show_export_result(self.tr("Choose a set of questions first."), error=True)
            return

        def done(exported: ExportedQuestions) -> None:
            if exported.train_path is not None:
                self.dataset_step.load(exported.train_path)
            if exported.eval_path is not None:
                self.settings.setValue(LAST_EVAL_SET_KEY, str(exported.eval_path))
                self.evaluation_page.set_eval_set(exported.eval_path)
            page.show_export_result(
                self.tr(
                    "Saved %1 training pairs and %2 evaluation questions in the project's "
                    "data folder. They are chosen as the dataset and the eval set."
                )
                .replace("%1", text.integer(exported.train_rows))
                .replace("%2", text.integer(exported.eval_rows))
            )

        def failed(exc: Exception) -> None:
            page.show_export_result(text.exception_message(exc), error=True)

        run_in_background(
            lambda: export_approved(project, assistant_id, generation_id), done, failed
        )

    # --- documents (the knowledge step) ----------------------------------------------------

    def _knowledge_base(self) -> KnowledgeBase | None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return None
        return KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))

    def load_knowledge(self) -> None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return
        page = self.knowledge_page

        def show(snapshot: KnowledgeSnapshot) -> None:
            if self.assistant_id == assistant_id:
                page.set_snapshot(snapshot)

        run_in_background(lambda: load_knowledge(project, assistant_id), show, self._on_error)

    def check_documents_personal_data(self) -> None:
        """Open the personal data check for the assistant's documents. Scanning reads
        the documents in the background; the choices become their masking profile."""
        from tunehive.core.privacy.masking import MaskingProfile, list_profiles, save_profile

        project, base = self.project, self._knowledge_base()
        if project is None or base is None:
            return

        def read() -> tuple[list[MaskingProfile], MaskingProfile | None]:
            return list_profiles(project), base.masking()

        def save(profile: MaskingProfile) -> None:
            save_profile(project, profile)

        def show(result: tuple[list[MaskingProfile], MaskingProfile | None]) -> None:
            profiles, current = result
            dialog = PrivacyDialog(
                self.tr("the documents"),
                [],
                profiles,
                scan=base.scan,
                apply=None,
                save=save,
                output_folder=None,
                parent=self,
                documents_masking=base.set_masking,
                current=current,
            )
            dialog.documents_masking_changed.connect(self.load_knowledge)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()

        run_in_background(read, show, self._on_error)

    def add_documents(self, paths: list[Path]) -> None:
        base = self._knowledge_base()
        if base is None:
            return
        page = self.knowledge_page
        actor = self.identity.user_id
        page.set_busy(True, self.tr("Reading the documents…"))

        def add(report: Callable[[object], None]) -> list[str]:
            problems: list[str] = []
            for path in paths:

                def progress(done: int, total: int, name: str = path.name) -> None:
                    report((name, done, total))

                try:
                    base.add(path, actor, progress=progress)
                except TunehiveError as exc:
                    problems.append(text.error_message(exc.key, exc.params))
            return problems

        def reading(update: object) -> None:
            name, done, total = cast(tuple[str, int, int], update)
            page.show_reading_progress(name, done, total)

        def done(problems: list[str]) -> None:
            page.set_busy(False)
            if problems:
                page.show_status("\n".join(problems), error=True)
            self.load_knowledge()

        def failed(exc: Exception) -> None:
            page.set_busy(False)
            self._on_error(exc)

        run_with_updates(add, reading, done, failed)

    def remove_document(self, sha256: str) -> None:
        base = self._knowledge_base()
        if base is None:
            return
        name = next((d.name for d in base.documents() if d.sha256 == sha256), sha256[:12])
        if not self.confirm(
            self.tr("Remove %1?").replace("%1", name),
            self.tr(
                "The assistant will no longer answer from this document. Versions made "
                "before keep their own copy of the index."
            ),
        ):
            return
        run_in_background(
            lambda: base.remove(sha256), lambda _e: self.load_knowledge(), self._on_error
        )

    def index_documents(self) -> None:
        base = self._knowledge_base()
        project, assistant_id = self.project, self.assistant_id
        if base is None or project is None or assistant_id is None:
            return
        page = self.knowledge_page
        actor = self.identity.user_id
        try:
            template = self.assistant_template()
        except TunehiveError as exc:
            page.show_status(text.error_message(exc.key, exc.params), error=True)
            return
        page.set_busy(True, self.tr("Loading the embedding model (downloaded once, about 470 MB)…"))
        # What the assistant answers when its documents don't cover a question.
        not_found = (
            text.template_text(template.not_found_answer)
            if template is not None
            else self.tr("I couldn't find the answer to this in the documents.")
        )
        instruction = answer_instruction(template.answer) if template is not None else None

        def build(report: Callable[[int, int], None]) -> IndexInfo:
            from tunehive.core.evaluation.embeddings import TransformerEmbedder

            embedder = TransformerEmbedder()
            self._embedder = embedder  # reused for searching
            info = base.build_index(
                embedder,
                embedder.model_id,
                embedder.revision,
                report,
                not_found_answer=not_found,
                answer_instruction=instruction,
            )
            with project.event_log() as log:
                log.record(
                    KnowledgeIndexed(
                        actor=actor,
                        assistant_id=assistant_id,
                        payload=KnowledgeIndexedPayload(
                            knowledge_version_id=info.knowledge_version_id,
                            documents=info.documents,
                            chunks=info.chunks,
                        ),
                    )
                )
            return info

        def done(info: IndexInfo) -> None:
            page.set_busy(False)
            page.show_status(
                self.tr("Indexed %1 documents, %2 passages.")
                .replace("%1", text.integer(info.documents))
                .replace("%2", text.integer(info.chunks)),
                error=False,
            )
            self.load_knowledge()
            self.refresh()

        def failed(exc: Exception) -> None:
            page.set_busy(False)
            page.show_status(text.exception_message(exc), error=True)

        run_with_progress(build, page.show_progress, done, failed)

    def search_documents(self, query: str) -> None:
        base = self._knowledge_base()
        if base is None:
            return
        page = self.knowledge_page

        def search() -> list[Hit]:
            index = base.open_index()
            embedder = self._embedder
            info = index.info
            if (
                embedder is None
                or getattr(embedder, "model_id", None) != info.embedding_model_id
                or getattr(embedder, "revision", None) != info.embedding_model_revision
            ):
                from tunehive.core.evaluation.embeddings import TransformerEmbedder
                from tunehive.core.models.sources import ModelRef

                embedder = TransformerEmbedder(
                    ModelRef(
                        source="hf",
                        ref=info.embedding_model_id,
                        revision=info.embedding_model_revision,
                    )
                )
                self._embedder = embedder
            return index.search(embedder([query])[0], 5)

        def failed(exc: Exception) -> None:
            page.set_busy(False)
            page.show_status(text.exception_message(exc), error=True)

        def done(hits: list[Hit]) -> None:
            page.set_busy(False)
            page.show_results(hits)

        page.set_busy(True, self.tr("Searching…"))
        run_in_background(search, done, failed)

    # --- the team registry (publish step) --------------------------------------------------

    def load_registry(self) -> None:
        """Show this assistant's versions here and on the team server."""
        project, assistant_id = self.project, self.assistant_id
        connection = self.sync.connection
        page = self.publish_page
        if project is None or assistant_id is None:
            return
        names = {m.user_id: m.display_name for m in self.team_members}

        def load() -> tuple[list[VersionRecord], RegistryAssistant | None]:
            local = list_versions(project, assistant_id)
            if connection is None:
                return local, None
            with HubClient(connection) as client:
                try:
                    return local, client.registry_assistant(assistant_id)
                except TunehiveError as exc:
                    if exc.key == "hub.not_found":
                        return local, None  # nothing submitted yet
                    raise

        def show(result: tuple[list[VersionRecord], RegistryAssistant | None]) -> None:
            if not isValid(page):  # the window closed while the Hub answered
                return
            local, registry = result
            page.set_data(
                local,
                registry,
                self.sync.user_id,
                self.sync.role,
                names,
                connected=connection is not None,
            )

        run_in_background(load, show, self._on_error)

    def registry_action(self, action: str, version_id: str, note: str | None) -> None:
        project, assistant_id = self.project, self.assistant_id
        connection = self.sync.connection
        if project is None or assistant_id is None or connection is None:
            return
        if action == "publish" and not self.confirm(
            self.tr("Publish %1?").replace("%1", version_id),
            self.tr(
                "The team will use %1 from now on. The version published now is retired "
                "and can be published again later."
            ).replace("%1", version_id),
        ):
            return

        def act() -> None:
            with HubClient(connection) as client:
                match action:
                    case "submit":
                        submit_version(client, project, assistant_id, version_id)
                    case "approve" | "reject":
                        client.review_version(
                            assistant_id, version_id, approve=action == "approve", note=note
                        )
                    case "publish":
                        client.publish_version(assistant_id, version_id)
                    case "rollback":
                        client.rollback(assistant_id, version_id)

        def done(_result: object) -> None:
            self.publish_page.set_busy(False)
            messages = {
                "submit": self.tr("%1 was sent to the team server."),
                "approve": self.tr("%1 is approved."),
                "reject": self.tr("%1 is rejected."),
                "publish": self.tr("%1 is published."),
                "rollback": self.tr("%1 is published again."),
            }
            self.statusBar().showMessage(messages[action].replace("%1", version_id), 10_000)
            self.load_registry()

        def failed(exc: Exception) -> None:
            self.publish_page.set_busy(False)
            self._on_error(exc)

        self.publish_page.set_busy(True)
        run_in_background(act, done, failed)

    # --- remote runs (on a team training server) -------------------------------------------

    def refresh_workers(self) -> None:
        """Load the team's training servers for the "Train on" choice."""
        connection = self.sync.connection
        setup = self.training_step.setup
        if connection is None:
            setup.set_workers([])
            return

        def load() -> list[WorkerInfo]:
            with HubClient(connection) as client:
                return client.workers()

        run_in_background(load, setup.set_workers, lambda _exc: setup.set_workers([]))

    def start_remote_run(self, config: TrainingConfig, worker_id: str) -> None:
        connection = self.sync.connection
        project = self.project
        if connection is None or project is None:
            self._on_error(TunehiveError("hub.not_configured"))
            return
        setup = self.training_step.setup
        setup.start.setEnabled(False)
        self.statusBar().showMessage(self.tr("Sending the run to the training server…"))

        def submit() -> JobInfo:
            with HubClient(connection) as client:
                return submit_run(client, config, worker_id)

        def submitted(job: JobInfo) -> None:
            setup.start.setEnabled(True)
            self.statusBar().showMessage(
                self.tr("The run is queued on the training server."), 10_000
            )
            follow = RemoteFollow(config.output_dir, RunHistory(config.run_id))
            follow.job = job
            self.remote_runs[config.run_id] = follow
            self.training_step.view.show_run(
                follow.history, live=True, memory=("—", ""), remote_note=self._remote_note(follow)
            )
            self.training_step.show_view()
            self.show_step("training")
            self.refresh()
            self.poll_remote_runs()

        def failed(exc: Exception) -> None:
            setup.start.setEnabled(True)
            self.statusBar().clearMessage()
            shutil.rmtree(config.output_dir, ignore_errors=True)
            self._on_error(exc)

        run_in_background(submit, submitted, failed)

    def follow_remote_runs(self, project: Project) -> None:
        """Pick up remote runs whose result isn't here yet (after Studio restarted)."""

        def find() -> list[tuple[Path, RunHistory]]:
            found: list[tuple[Path, RunHistory]] = []
            with project.event_log() as log:
                for assistant in project.list_assistants():
                    runs_dir = project.runs_dir(assistant.assistant_id)
                    if not runs_dir.is_dir():
                        continue
                    for run_dir in runs_dir.iterdir():
                        if run_dir.is_dir() and (
                            needs_follow(run_dir) or needs_ssh_follow(run_dir)
                        ):
                            events = log.events(run_id=run_dir.name)
                            found.append((run_dir, RunHistory.from_events(run_dir.name, events)))
            return found

        def add(found: list[tuple[Path, RunHistory]]) -> None:
            for run_dir, history in found:
                ssh_run = read_ssh_run(run_dir)
                follow = RemoteFollow(run_dir, history, ssh_run.host if ssh_run else None)
                follow.ssh_run = ssh_run
                self.remote_runs.setdefault(run_dir.name, follow)
            self.poll_remote_runs()

        run_in_background(find, add, self._on_error)

    def poll_remote_runs(self) -> None:
        connection, project = self.sync.connection, self.project
        if project is None:
            return
        for run_id, follow in list(self.remote_runs.items()):
            if follow.polling:
                continue
            if follow.ssh_host is not None:
                self._poll_ssh_run(run_id, follow, project)
                continue
            if connection is None:
                continue
            follow.polling = True

            def poll(follow: RemoteFollow = follow) -> tuple[JobInfo, list[Event], bool]:
                with HubClient(connection) as client, project.event_log() as log:
                    job, new = pull_events(client, follow.run_dir, log)
                    fetched = False
                    if job.state == "finished":
                        fetch_result(client, job, follow.run_dir)
                        fetched = True
                    return job, new, fetched

            def done(result: tuple[JobInfo, list[Event], bool], run_id: str = run_id) -> None:
                self._on_remote_polled(run_id, *result)

            def failed(exc: Exception, run_id: str = run_id) -> None:
                follow = self.remote_runs.get(run_id)
                if follow is not None:
                    follow.polling = False
                if isinstance(exc, TunehiveError) and exc.key.startswith("job."):
                    self.remote_runs.pop(run_id, None)
                    self._on_error(exc)

            run_in_background(poll, done, failed)

    def _on_remote_polled(self, run_id: str, job: JobInfo, new: list[Event], fetched: bool) -> None:
        follow = self.remote_runs.get(run_id)
        if follow is None:
            return
        follow.polling = False
        follow.job = job
        state_before = follow.history.state
        for event in new:
            follow.history.add(event)
        view = self.training_step.view
        showing = view.history is not None and view.history.run_id == run_id
        ended = job.state in ("finished", "failed", "cancelled")
        if ended and (fetched or job.state != "finished"):
            self.remote_runs.pop(run_id, None)
            if showing:
                view.set_remote_note(None)
                view.set_live(False)
                if fetched:
                    self._show_peak_memory(run_id, follow.run_dir)
            self.refresh()
            self._notify_run_end(run_id, follow.history, job.worker_name or self.tr("a server"))
            if job.state == "finished":
                self.statusBar().showMessage(
                    self.tr("Run %1 finished on the training server; its result is here.").replace(
                        "%1", text.short_run(run_id)
                    ),
                    10_000,
                )
            return
        if showing:
            view.remote_note = self._remote_note(follow)
            view.refresh()
        self._refresh_latest_run(run_id)
        if follow.history.state != state_before:
            self.refresh()  # the run list shows the new state

    def _remote_note(self, follow: RemoteFollow) -> str:
        if follow.ssh_host is not None:
            return self._ssh_note(follow, follow.ssh_host)
        job = follow.job
        server = job.worker_name if job is not None and job.worker_name else self.tr("a server")
        if job is None or job.state == "queued":
            return self.tr("Queued on the training server; it starts when a server is free.")
        if job.state == "finished":
            return self.tr("Finished on %1. Downloading the result…").replace("%1", server)
        if job.cancel_requested:
            return self.tr("Cancelling on %1…").replace("%1", server)
        return self.tr("Training on %1. Studio can be closed; the run continues.").replace(
            "%1", server
        )

    def cancel_remote_run(self, run_id: str) -> None:
        connection = self.sync.connection
        follow = self.remote_runs.get(run_id)
        if follow is not None and follow.ssh_host is not None:
            self._cancel_ssh_run(follow, follow.ssh_host)
            return
        if connection is None or follow is None or follow.job is None:
            return
        job_id = follow.job.job_id

        def cancel() -> JobInfo:
            with HubClient(connection) as client:
                return client.cancel_job(job_id)

        def cancelled(job: JobInfo) -> None:
            follow.job = job
            self.poll_remote_runs()

        run_in_background(cancel, cancelled, self._on_error)

    # --- runs on your own server over SSH ---------------------------------------------------

    def refresh_ssh_hosts(self) -> None:
        """Load the hosts of ~/.ssh/config for the "Train on" choice."""
        setup = self.training_step.setup
        run_in_background(list_hosts, setup.set_ssh_hosts, lambda _exc: None)

    def check_ssh_server(self, host: str) -> None:
        """Reach the server, check its Tunehive version and read its GPU."""
        setup = self.training_step.setup

        def check() -> ServerCheck:
            return SshServer(host).check()

        def failed(exc: Exception) -> None:
            setup.set_ssh_error(host, _as_tunehive_error(exc))

        run_in_background(check, lambda result: setup.set_ssh_check(host, result), failed)

    def setup_ssh_server(
        self, host: str, with_uv: bool = False, tab: ServerTab | None = None
    ) -> None:
        """Install this Tunehive on the server (a few minutes; it downloads PyTorch there),
        and uv first if asked. Shown in the training settings, and in the System info
        tab it was started from."""
        setup = self.training_step.setup
        setup.set_ssh_installing(host, with_uv)
        if tab is not None:
            tab.set_installing(with_uv)

        def install() -> ServerCheck:
            return install_on_server(SshServer(host), with_uv=with_uv)

        def done(result: ServerCheck) -> None:
            setup.set_ssh_check(host, result)
            if tab is not None and isValid(tab):
                tab.load()
            self.notifier.notify(
                self.tr("Tunehive is installed on %1").replace("%1", host),
                self.tr("Choose it under Train on in the training settings."),
                "success",
            )

        def failed(exc: Exception) -> None:
            error = _as_tunehive_error(exc)
            setup.set_ssh_error(host, error)
            if tab is not None and isValid(tab):
                tab.show_error(error)

        run_in_background(install, done, failed)

    def check_server_model(self, host: str, model_id: str, revision: str | None) -> None:
        setup = self.training_step.setup

        def check() -> ModelStatus:
            return model_status(SshServer(host), model_id, revision)

        def failed(exc: Exception) -> None:
            setup.set_server_model_error(host, model_id, _as_tunehive_error(exc))

        run_in_background(
            check, lambda status: setup.set_server_model(host, model_id, status), failed
        )

    def download_server_model(self, host: str, model_id: str, revision: str | None) -> None:
        """The user asked the server to download the model from Hugging Face."""
        setup = self.training_step.setup

        def download() -> ModelStatus:
            return download_on_server(SshServer(host), model_id, revision)

        def failed(exc: Exception) -> None:
            setup.set_server_model_error(host, model_id, _as_tunehive_error(exc))

        run_in_background(
            download, lambda status: setup.set_server_model(host, model_id, status), failed
        )

    def send_server_model(self, host: str, model_id: str, revision: str | None) -> None:
        """Send this computer's copy of the model, file by file, hash-checked."""
        setup = self.training_step.setup

        def send(report: Callable[[Any], None]) -> ModelStatus | None:
            return send_model(
                SshServer(host), model_id, revision, lambda done, total: report((done, total))
            )

        def sent(status: ModelStatus | None) -> None:
            if status is not None:
                setup.set_server_model(host, model_id, status)

        def failed(exc: Exception) -> None:
            setup.set_server_model_error(host, model_id, _as_tunehive_error(exc))

        run_with_updates(
            send,
            lambda value: setup.set_server_model_sent(host, model_id, *value),
            sent,
            failed,
        )

    def start_ssh_run(self, config: TrainingConfig, host: str) -> None:
        setup = self.training_step.setup
        setup.start.setEnabled(False)
        self.statusBar().showMessage(self.tr("Sending the run to %1…").replace("%1", host))

        def start() -> SshRun:
            return start_ssh_run(SshServer(host), config)

        def started(run: SshRun) -> None:
            setup.start.setEnabled(True)
            self.statusBar().showMessage(
                self.tr("The run is training on %1.").replace("%1", host), 10_000
            )
            follow = RemoteFollow(config.output_dir, RunHistory(config.run_id), host)
            follow.ssh_run = run
            self.remote_runs[config.run_id] = follow
            self.training_step.view.show_run(
                follow.history, live=True, memory=("—", ""), remote_note=self._remote_note(follow)
            )
            self.training_step.show_view()
            self.show_step("training")
            self.refresh()
            self.poll_remote_runs()

        def failed(exc: Exception) -> None:
            setup.start.setEnabled(True)
            self.statusBar().clearMessage()
            shutil.rmtree(config.output_dir, ignore_errors=True)
            if isinstance(exc, TunehiveError) and exc.key.startswith("ssh."):
                setup.set_ssh_error(host, exc)
            self._on_error(exc)

        run_in_background(start, started, failed)

    def _poll_ssh_run(self, run_id: str, follow: RemoteFollow, project: Project) -> None:
        host = follow.ssh_host
        assert host is not None
        follow.polling = True

        def poll() -> tuple[SshRun, list[Event], bool]:
            server = SshServer(host)
            with project.event_log() as log:
                result = poll_ssh_run(server, follow.run_dir, log)
            fetched = False
            if result.run.state == "finished":
                fetch_ssh_result(server, follow.run_dir)
                fetched = True
            elif result.run.state == "cancelled":
                clean_ssh_run(server, run_id)
            return result.run, result.new, fetched

        def done(result: tuple[SshRun, list[Event], bool]) -> None:
            self._on_ssh_polled(run_id, *result)

        def failed(exc: Exception) -> None:
            follow = self.remote_runs.get(run_id)
            if follow is None:
                return
            follow.polling = False
            if isinstance(exc, TunehiveError) and exc.key in SSH_RETRY_KEYS:
                if not follow.unreachable:  # keep following; the run goes on there
                    follow.unreachable = True
                    self._refresh_remote_note(run_id, follow)
                return
            self.remote_runs.pop(run_id, None)
            self._on_error(exc)

        run_in_background(poll, done, failed)

    def _on_ssh_polled(self, run_id: str, run: SshRun, new: list[Event], fetched: bool) -> None:
        follow = self.remote_runs.get(run_id)
        if follow is None:
            return
        follow.polling = False
        follow.unreachable = False
        follow.ssh_run = run
        state_before = follow.history.state
        for event in new:
            follow.history.add(event)
        view = self.training_step.view
        showing = view.history is not None and view.history.run_id == run_id
        if run.state in ("finished", "failed", "cancelled", "lost"):
            self.remote_runs.pop(run_id, None)
            if showing:
                view.set_remote_note(None)
                view.set_live(False)
                if fetched:
                    self._show_peak_memory(run_id, follow.run_dir)
            self.refresh()
            if run.state == "lost" and follow.history.state not in ("finished", "failed"):
                self.notifier.notify(
                    self.tr("Run %1 stopped on %2")
                    .replace("%1", text.short_run(run_id))
                    .replace("%2", run.host),
                    self.tr("The training process on the server ended without a result."),
                    "failure",
                )
            else:
                self._notify_run_end(run_id, follow.history, run.host)
            if fetched:
                self.statusBar().showMessage(
                    self.tr("Run %1 finished on %2; its result is here.")
                    .replace("%1", text.short_run(run_id))
                    .replace("%2", run.host),
                    10_000,
                )
            return
        self._refresh_remote_note(run_id, follow)
        self._refresh_latest_run(run_id)
        if follow.history.state != state_before:
            self.refresh()  # the run list shows the new state

    def _refresh_remote_note(self, run_id: str, follow: RemoteFollow) -> None:
        view = self.training_step.view
        if view.history is not None and view.history.run_id == run_id:
            view.remote_note = self._remote_note(follow)
            view.refresh()

    def _ssh_note(self, follow: RemoteFollow, host: str) -> str:
        run = follow.ssh_run
        if follow.unreachable:
            return self.tr(
                "Can't reach %1 right now; trying again. The run continues on the server."
            ).replace("%1", host)
        if run is not None and run.state == "finished":
            return self.tr("Finished on %1. Downloading the result…").replace("%1", host)
        if run is not None and run.cancel_requested:
            return self.tr("Cancelling on %1…").replace("%1", host)
        return self.tr("Training on %1 over SSH. Studio can be closed; the run continues.").replace(
            "%1", host
        )

    def _cancel_ssh_run(self, follow: RemoteFollow, host: str) -> None:
        def cancel() -> SshRun:
            return cancel_ssh_run(SshServer(host), follow.run_dir)

        def cancelled(run: SshRun) -> None:
            follow.ssh_run = run
            self._refresh_remote_note(follow.run_dir.name, follow)
            self.poll_remote_runs()

        run_in_background(cancel, cancelled, self._on_error)

    def _on_run_event(self, event: Event) -> None:
        active = self.active
        if active is None:
            return
        active.log.record(event)
        if active.history.add(event):
            self.training_step.view.refresh()
            self._refresh_latest_run(active.history.run_id)

    def _on_run_finished(self, active: ActiveRun) -> None:
        if self.active is not active:
            return
        self.active = None
        active.close()
        run_id = active.history.run_id
        record_path = active.process.config.output_dir
        self.training_step.view.set_live(False)
        self.refresh()
        self._notify_run_end(run_id, active.history)

        self._show_peak_memory(run_id, record_path)

    def _notify_run_end(self, run_id: str, history: RunHistory, server: str | None = None) -> None:
        """A desktop notification when a run ends (not when the user cancelled it)."""
        short = text.short_run(run_id)
        if history.state == "finished":
            title = (
                self.tr("Run %1 finished on %2").replace("%1", short).replace("%2", server)
                if server
                else self.tr("Run %1 finished").replace("%1", short)
            )
            loss = history.final_loss
            message = (
                self.tr("Train loss %1. Try it or evaluate it in Studio.").replace(
                    "%1", text.number(loss)
                )
                if loss is not None
                else self.tr("Try it or evaluate it in Studio.")
            )
            self.notifier.notify(title, message, "success")
        elif history.state == "failed":
            self.notifier.notify(
                self.tr("Run %1 failed").replace("%1", short),
                text.error_message(history.error_code or "training.unexpected_error"),
                "failure",
            )

    def _show_peak_memory(self, run_id: str, run_dir: Path) -> None:
        """After a run: the peak GPU memory from its run record, if it is still shown."""

        def peak() -> int | None:
            from tunehive.core.training.record import read_run_record

            try:
                return read_run_record(run_dir).peak_memory_bytes
            except (OSError, ValueError):
                return None

        def show_peak(value: int | None) -> None:
            view = self.training_step.view
            if value is not None and view.history is not None and view.history.run_id == run_id:
                view.set_live(False, (text.gigabytes(value), self.tr("peak during training")))

        run_in_background(peak, show_peak, lambda _exc: None)

    def cancel_run(self) -> None:
        view = self.training_step.view
        if view.history is not None and view.history.run_id in self.remote_runs:
            self.cancel_remote_run(view.history.run_id)
        elif self.active is not None:
            self.active.process.cancel()

    def open_run(self, run_id: str) -> None:
        """Show a run in the training view: live if it is the active one."""
        if self.active is not None and self.active.history.run_id == run_id:
            self.training_step.show_view()
            self.show_step("training")
            return
        follow = self.remote_runs.get(run_id)
        if follow is not None:
            self.training_step.view.show_run(
                follow.history, live=True, memory=("—", ""), remote_note=self._remote_note(follow)
            )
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

    # --- advice: documents only, fine-tuning or both --------------------------------------

    def _advice_goal_key(self) -> str | None:
        project, assistant_id = self.project, self.assistant_id
        if project is None or assistant_id is None:
            return None
        return f"{ADVICE_GOAL_KEY}/{project.file.project_id}/{assistant_id}"

    def refresh_advice(self) -> None:
        """Recommend an approach for the assistant; the project is read in the background."""
        project, assistant_id, key = self.project, self.assistant_id, self._advice_goal_key()
        if project is None or assistant_id is None or key is None:
            return
        saved = str(self.settings.value(key, "unknown"))
        goal: Goal = next((g for g in GOALS if g == saved), "unknown")
        preview = self.draft.preview
        dataset = DatasetFacts(rows=preview.num_rows, format=preview.format) if preview else None
        card = self.overview.approach
        card.set_goal(goal)

        def advise() -> Recommendation:
            return recommend(gather_facts(project, assistant_id, dataset, goal))

        def show(recommendation: Recommendation) -> None:
            # The window may be gone by now (closed while the project was read).
            if isValid(card) and self.assistant_id == assistant_id:
                card.set_recommendation(recommendation)
                card.show()

        def failed(_exc: Exception) -> None:
            if isValid(card):
                card.hide()

        run_in_background(advise, show, failed)

    def _on_advice_goal_changed(self, goal: str) -> None:
        if (key := self._advice_goal_key()) is not None:
            self.settings.setValue(key, goal)
            self.refresh_advice()

    def follow_advice(self, tab: str, next_key: str) -> None:
        """Open the tab where the advice's next step happens."""
        if next_key in DOCUMENTS_EVALUATION_STEPS:
            self.open_evaluation(DOCUMENTS_ONLY)
            return
        run_id = self.latest_finished_run_id()
        if tab == "evaluation" and run_id is not None:
            self.open_evaluation(run_id)
            return
        self.show_tab(tab)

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
        self._start_evaluation(eval_set_path, run_id=run_id)

    def start_documents_evaluation(self, base_model: str, eval_set_path: Path) -> None:
        """Evaluate a base model answering from the assistant's documents, no training."""
        folder = Path(base_model)
        ref = (
            ModelRef(source="local", ref=str(folder.resolve()))
            if folder.is_absolute() and folder.is_dir()
            else ModelRef(source="hf", ref=base_model)
        )
        self._start_evaluation(eval_set_path, base_model=ref)

    def _start_evaluation(
        self, eval_set_path: Path, run_id: str | None = None, base_model: ModelRef | None = None
    ) -> None:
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
            base_model=base_model,
            eval_set_path=eval_set_path.resolve(),
            actor=self.identity.user_id,
        )
        bridge = JobBridge(self)
        process = EvaluationProcess(job, bridge.emit_event, bridge.emit_log)
        active = ActiveEvaluation(
            process,
            bridge,
            project.event_log(),
            (process.job_dir / EVAL_LOG).open("a", encoding="utf-8"),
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
            message = text.error_message(outcome.error_code or PROCESS_CRASHED)
            self.evaluation_page.show_status(
                self.tr("Evaluation failed: %1").replace("%1", message), error=True
            )
            self.notifier.notify(self.tr("Evaluation failed"), message, "failure")
        elif outcome.status == "cancelled":
            self.evaluation_page.show_status(self.tr("Evaluation was cancelled."))
        else:
            self.evaluation_page.show_status(self.tr("Evaluation finished."))
            self.notifier.notify(
                self.tr("Evaluation finished"),
                self.tr("See which questions improved and which regressed."),
                "success",
            )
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
        documents_only = run_id == DOCUMENTS_ONLY
        if documents_only:
            base = details.report.base_model
            question = self.tr(
                "Create %1 without training? The base model %2 will answer only from the "
                "assistant's documents. A version can't be changed or deleted later.\n\n"
                "Compared with %3: %4 improved, %5 regressed, %6 unchanged."
            )
            subject = base.model_id if base is not None else ""
        else:
            question = self.tr(
                "Create %1 from run %2? A version can't be changed or deleted later.\n\n"
                "Compared with %3: %4 improved, %5 regressed, %6 unchanged."
            )
            subject = text.short_run(run_id)
        for placeholder, value in (
            ("%1", details.next_version_id),
            ("%2", subject),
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
                if documents_only:
                    return create_documents_version(
                        project, assistant_id, actor=self.identity.user_id, sink=log.record
                    )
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
            message = text.error_message(outcome.error_code or PROCESS_CRASHED)
            self.export_page.show_status(
                self.tr("Export failed: %1").replace("%1", message), error=True
            )
            self.notifier.notify(self.tr("Export failed"), message, "failure")
        elif outcome.status == "cancelled":
            self.export_page.show_status(self.tr("Export was cancelled."))
        else:
            self.export_page.show_status(self.tr("Export finished."))
            self.notifier.notify(
                self.tr("Export finished"), self.tr("The model files are ready."), "success"
            )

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
        if self.writing_questions is not None:
            return self.tr("Questions are being written. Wait for it to finish first.")
        return None

    # --- shortcuts and the command palette ------------------------------------------------

    def _install_shortcuts(self) -> None:
        actions: dict[str, Callable[[], None]] = {
            "palette": self.show_palette,
            "home": self._in_project(lambda: self.show_step("overview")),
            "prepare": self._in_project(lambda: self.show_step("prepare")),
            "results": self._in_project(lambda: self.show_step("results")),
            "new_run": self._in_project(self.new_run),
            "latest": self._in_project(self.open_latest_run),
            "try": self._in_project(self.try_latest_run),
            "evaluate": self._in_project(self.evaluate_latest_run),
            "reuse": self._in_project(self.reuse_latest_run),
            "compare": self._in_project(self.compare_runs),
            "theme": self.toggle_theme,
            "refresh": self.refresh,
            "open_project": self.welcome.ask_open,
        }
        self.shortcuts: dict[str, QShortcut] = {}
        for name, action in actions.items():
            shortcut = QShortcut(QKeySequence(SHORTCUTS[name]), self)
            shortcut.activated.connect(action)
            self.shortcuts[name] = shortcut

    def _in_project(self, action: Callable[[], None]) -> Callable[[], None]:
        """Only with a project open (the sidebar is disabled without one)."""
        return lambda: action() if self.project is not None else None

    def _no_run(self, finished: bool) -> None:
        self.statusBar().showMessage(
            self.tr("This assistant has no finished run yet.")
            if finished
            else self.tr("This assistant has no runs yet."),
            8000,
        )

    def open_latest_run(self) -> None:
        run_id = self.latest_run_id()
        if run_id is None:
            self._no_run(False)
        else:
            self.open_run(run_id)

    def try_latest_run(self) -> None:
        run_id = self.latest_finished_run_id()
        if run_id is None:
            self._no_run(True)
        else:
            self.try_run(run_id)

    def evaluate_latest_run(self) -> None:
        run_id = self.latest_finished_run_id()
        if run_id is None:
            self._no_run(True)
        else:
            self.open_evaluation(run_id)

    def reuse_latest_run(self) -> None:
        run_id = self.latest_run_id()
        if run_id is None:
            self._no_run(False)
        else:
            self.reuse_run(run_id)

    def show_palette(self) -> None:
        run_palette(self.commands(), self)

    def commands(self) -> list[Command]:
        """What the command palette offers now."""
        if self.project is None:
            open_project = self.tr("Open project…")
            theme = self.tr("Switch light / dark theme")
            return [
                Command(open_project, self.welcome.ask_open, SHORTCUTS["open_project"]),
                Command(self.tr("Create project…"), self.welcome.ask_create),
                Command(theme, self.toggle_theme, SHORTCUTS["theme"]),
            ]
        go = self.tr("Go to")
        run = self.tr("Run")
        tools = self.tr("Tools")
        steps = [
            ("dataset", self.tr("Dataset")),
            ("knowledge", self.tr("Documents")),
            ("model", self.tr("Base model")),
            ("settings", self.tr("Training settings")),
            ("training", self.tr("Training")),
            ("evaluation", self.tr("Evaluation")),
            ("export", self.tr("Export")),
            ("publish", self.tr("Publish")),
        ]
        commands = [
            Command(self.tr("New run"), self.new_run, SHORTCUTS["new_run"], run),
            Command(self.tr("Open the latest run"), self.open_latest_run, SHORTCUTS["latest"], run),
            Command(
                self.tr("Try the latest finished run"), self.try_latest_run, SHORTCUTS["try"], run
            ),
            Command(
                self.tr("Evaluate the latest finished run"),
                self.evaluate_latest_run,
                SHORTCUTS["evaluate"],
                run,
            ),
            Command(
                self.tr("Run again with the latest run's settings"),
                self.reuse_latest_run,
                SHORTCUTS["reuse"],
                run,
            ),
            Command(self.tr("Compare runs"), self.compare_runs, SHORTCUTS["compare"], run),
            Command(self.tr("Home"), lambda: self.show_step("overview"), SHORTCUTS["home"], go),
            Command(
                self.tr("Prepare"), lambda: self.show_step("prepare"), SHORTCUTS["prepare"], go
            ),
            Command(
                self.tr("Results"), lambda: self.show_step("results"), SHORTCUTS["results"], go
            ),
        ]
        commands += [Command(title, partial(self.show_tab, key), "", go) for key, title in steps]
        if self.active is not None:
            commands.insert(0, Command(self.tr("Cancel training"), self.cancel_run, "", run))
        if self.snapshot is not None:
            for summary in self.snapshot.runs[:8]:
                commands.append(
                    Command(
                        self.tr("Open run %1 (%2)")
                        .replace("%1", text.short_run(summary.run_id))
                        .replace("%2", text.run_status(summary.status)),
                        partial(self.open_run, summary.run_id),
                        "",
                        run,
                    )
                )
        assistant = self.tr("Assistant")
        for other in self.assistants:
            if other.assistant_id != self.assistant_id:
                commands.append(
                    Command(
                        self.tr("Switch to %1").replace("%1", other.name),
                        partial(self.top_bar.select_assistant, other.assistant_id),
                        "",
                        assistant,
                    )
                )
        commands.append(Command(self.tr("New assistant…"), self.ask_new_assistant, "", assistant))
        developer = self.training_step.setup.developer.isChecked()
        notifications = self.notifier.enabled
        commands += [
            Command(self.tr("Connect a server…"), self.add_server, "", tools),
            Command(self.tr("Team server (Hub)…"), self.ask_hub, "", tools),
            Command(self.tr("System info"), self.show_environment, "", tools),
            Command(
                self.tr("Switch light / dark theme"), self.toggle_theme, SHORTCUTS["theme"], tools
            ),
            Command(
                self.tr("Turn off developer mode")
                if developer
                else self.tr("Turn on developer mode"),
                lambda: self.training_step.setup.developer.setChecked(not developer),
                "",
                tools,
            ),
            Command(
                self.tr("Turn off desktop notifications")
                if notifications
                else self.tr("Turn on desktop notifications"),
                lambda: self.notifier.set_enabled(not notifications),
                "",
                tools,
            ),
            Command(self.tr("Reload the project"), self.refresh, SHORTCUTS["refresh"], tools),
            Command(
                self.tr("Open project…"), self.welcome.ask_open, SHORTCUTS["open_project"], tools
            ),
        ]
        if self.draft.preview is not None and self.draft.model is not None:
            commands.append(Command(self.tr("Look at the tokens"), self.show_tokens, "", tools))
        return commands

    # --- theme ----------------------------------------------------------------------------

    def toggle_theme(self) -> None:
        """Switch to the other theme now, and keep it for the next start."""
        new: ThemeName = "light" if current_theme() == "dark" else "dark"
        self.settings.setValue(THEME_KEY, new)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, new)
        # Most colors come from the stylesheet; widgets that paint their own colors
        # (charts, badges, banners) repaint them with the new palette.
        for widget in self.findChildren(QWidget):
            repaint = getattr(widget, "apply_colors", None)
            if callable(repaint):
                repaint()
        self.training_step.setup.refresh()
        self.top_bar.set_theme_name(new)

    # --- your profile ---------------------------------------------------------------------

    def avatar_color(self) -> str:
        return str(self.settings.value(AVATAR_COLOR_KEY, DEFAULT_AVATAR_COLOR))

    def show_profile(self) -> None:
        connection = self.sync.connection
        dialog = ProfileDialog(
            self.identity,
            self.avatar_color(),
            connection.url if connection is not None else None,
            self.sync.role,
            self,
        )
        dialog.saved.connect(self.save_profile)
        dialog.exec()

    def save_profile(self, name: str, color: str) -> None:
        """Keep the avatar color here, and the display name in the identity file and,
        when connected, on the team server."""
        self.settings.setValue(AVATAR_COLOR_KEY, color)
        renamed = name != self.identity.display_name
        if renamed:
            try:
                self.identity = set_display_name(name)
            except (OSError, ValueError) as exc:
                self.statusBar().showMessage(text.exception_message(exc), 10_000)
                return
        self.top_bar.set_user(self.identity, color)
        connection = self.sync.connection
        if not renamed or connection is None:
            return

        def rename() -> None:
            from tunehive.core.sync.client import HubClient

            client = HubClient(connection)
            try:
                client.set_display_name(name)
            finally:
                client.close()

        def done(_result: None) -> None:
            self.statusBar().showMessage(self.tr("Your name is updated on the team server."), 5_000)
            self.sync.tick()

        def failed(exc: Exception) -> None:
            self.statusBar().showMessage(
                self.tr(
                    "Your name is saved here; the team server could not be updated: %1"
                ).replace("%1", text.exception_message(exc)),
                10_000,
            )

        run_in_background(rename, done, failed)

    # --- team server ----------------------------------------------------------------------

    def ask_hub(self) -> None:
        dialog = HubDialog(self.sync.connection, self)
        if dialog.exec() and dialog.changed:
            self.sync.set_connection(dialog.connection)

    def show_environment(self, tab: str = THIS_COMPUTER) -> None:
        """The System info window: this computer, each SSH server, the team server."""
        dialog = SystemInfoDialog(tunehive_hosts(), self)
        connection = self.sync.connection
        dialog.hub.show_hub(
            connection.url if connection is not None else None,
            self.sync.state,
            text.error_message(self.sync.error_key) if self.sync.error_key else "",
            self.sync.user_id,
            self.sync.role,
            self.team_members,
        )
        dialog.hub.show_workers([])
        if connection is not None:

            def load() -> list[WorkerInfo]:
                with HubClient(connection) as client:
                    return client.workers()

            def show(workers: list[WorkerInfo]) -> None:
                if isValid(dialog):
                    dialog.hub.show_workers(workers)

            run_in_background(load, show, lambda _exc: None)
        for server_tab in dialog.servers.values():
            server_tab.install_requested.connect(partial(self._install_from_tab, server_tab))
        dialog.add_server_requested.connect(self.add_server)
        dialog.hub_settings_requested.connect(self.ask_hub)
        self._wire_updates(dialog)
        dialog.show_tab(tab)
        dialog.exec()

    # --- updating an installed Studio -----------------------------------------------------

    def _wire_updates(self, dialog: SystemInfoDialog) -> None:
        from tunehive.core.updates import check_for_update, load_install_info

        card = dialog.updates
        try:
            info: InstallInfo | None = load_install_info()
        except (OSError, ValueError):
            info = None
        card.set_info(info)
        if info is None:
            return

        def check() -> None:
            def done(result: UpdateCheck) -> None:
                if isValid(card):
                    card.show_check(result)

            def failed(exc: Exception) -> None:
                if isValid(card):
                    card.show_error(text.exception_message(exc))

            run_in_background(lambda: check_for_update(info), done, failed)

        def update() -> None:
            if card.check is not None:
                self.update_studio(info, card.check, card, dialog)

        card.check_requested.connect(check)
        card.update_requested.connect(update)

    def update_studio(
        self, info: InstallInfo, check: UpdateCheck, card: UpdatesCard, dialog: QDialog
    ) -> None:
        """Start the updater and close Studio; refused while a job runs."""
        from tunehive.core.updates import start_update

        if self.busy_job() is not None:
            card.show_error(
                self.tr("Wait until the running job finishes (or cancel it), then update.")
            )
            return
        try:
            start_update(info, check, os.getpid())
        except (TunehiveError, OSError) as exc:
            card.show_error(text.exception_message(exc))
            return
        card.show_updating()
        dialog.accept()
        self.close()

    def _install_from_tab(self, tab: ServerTab, host: str, with_uv: bool) -> None:
        """The server does the work, so this can run beside a local job."""
        self.setup_ssh_server(host, with_uv, tab)

    def check_servers(self) -> None:
        """Can Studio log in to its SSH servers now? Shown next to the server button."""
        hosts = tunehive_hosts()
        if not hosts:
            self.top_bar.set_servers([], "none")
            return
        if self.top_bar.server.property("state") not in ("connected", "error"):
            self.top_bar.set_servers(hosts, "checking")

        def check() -> bool:
            for host in hosts:
                try:
                    check_login(host)
                except TunehiveError:
                    return False
            return True

        def show(ok: bool) -> None:
            if isValid(self.top_bar):
                self.top_bar.set_servers(hosts, "connected" if ok else "error")

        run_in_background(check, show, lambda _exc: show(False))

    def show_tokens(self) -> None:
        """The chosen dataset's tokens, with the chosen model's tokenizer."""
        draft = self.draft
        if draft.dataset_path is None or draft.model is None or draft.preview is None:
            return
        TokensDialog(
            draft.dataset_path,
            draft.model.resolved,
            draft.preview.format,
            draft.lengths,
            draft.max_length,
            self,
        ).exec()

    def ask_server(self) -> None:
        """The server button: its details once a server is connected, else add one."""
        hosts = tunehive_hosts()
        if hosts:
            self.show_environment(hosts[0])
        else:
            self.add_server()

    def add_server(self) -> None:
        """Add a server reached over SSH; it then shows under "Train on"."""
        dialog = ServerDialog(self)
        if dialog.exec() and dialog.host is not None:
            self.refresh_ssh_hosts()
            self.top_bar.set_servers(tunehive_hosts(), "connected")
            self.statusBar().showMessage(
                self.tr('Connected to %1. Choose it under "Train on" in a new run.').replace(
                    "%1", dialog.host
                ),
                15_000,
            )

    def _on_team(self, team: Team | None) -> None:
        self.team_members = list(team.members) if team is not None else []
        self.team.me = self.sync.user_id
        self.team.set_team(
            team.members if team is not None else None, self.sync.state, self.sync.error_key
        )

    def _on_hub_status(self, state: str, error_key: str) -> None:
        if state == "connected" and self.top_bar.hub.property("state") != "connected":
            self.refresh_workers()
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

        def create(name: str, description: str, template: TemplateRef | None) -> Assistant:
            try:
                with project.event_log() as log:
                    return project.create_assistant(
                        name,
                        actor=self.identity.user_id,
                        sink=log.record,
                        description=description,
                        template=template,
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

    def busy_job(self) -> str | None:
        """The kind of job running now (training, evaluation, questions, export), if any."""
        jobs = {
            "training": self.active,
            "evaluation": self.evaluation,
            "questions": self.writing_questions,
            "export": self.exporting,
        }
        return next((k for k, j in jobs.items() if j is not None and j.process.running), None)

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
        elif self.writing_questions is not None and self.writing_questions.process.running:
            title = self.tr("Questions are being written")
            question = self.tr(
                "Writing stops when Studio closes; the questions written so far are kept. "
                "Stop it and quit?"
            )
        elif self.exporting is not None and self.exporting.process.running:
            title = self.tr("Export is running")
            question = self.tr(
                "The export stops when Studio closes and its folder is removed. Cancel it and quit?"
            )
        else:
            self.settings.setValue(GEOMETRY_KEY, self.saveGeometry())
            self.remote_timer.stop()  # runs on servers go on; stop following them
            self.sync.stop()
            self.notifier.close()
            event.accept()
            return
        if not self.confirm(title, question):
            event.ignore()
            return
        self.stop_jobs(timeout_seconds=30)
        self.settings.setValue(GEOMETRY_KEY, self.saveGeometry())
        self.remote_timer.stop()
        self.sync.stop()
        self.notifier.close()
        event.accept()

    def stop_jobs(self, timeout_seconds: float) -> None:
        """Cancel training, evaluation and export, waiting for each to stop."""
        self.stop_active_run(timeout_seconds)
        self.stop_evaluation(timeout_seconds)
        self.stop_export(timeout_seconds)
        self.stop_questions(timeout_seconds)

    def stop_questions(self, timeout_seconds: float) -> None:
        active = self.writing_questions
        if active is None:
            return
        active.process.cancel(grace_seconds=timeout_seconds)
        self._wait_until(lambda: self.writing_questions is not active, timeout_seconds + 5)
        if self.writing_questions is active:
            active.process.kill()
            self._on_questions_finished(active, None)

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
