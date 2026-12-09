"""The System info window: this computer, each SSH server and the team server (Hub),
one tab each. Opened from the top bar.

Everything a server reports is shown as plain text, never as rich text."""

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.ssh.facts import ServerFacts, server_facts
from tunehive.protocol.hub_api import TeamMember
from tunehive.protocol.jobs import WorkerInfo
from tunehive.studio import text
from tunehive.studio.environment_dialog import EnvironmentPanel
from tunehive.studio.tasks import run_in_background
from tunehive.studio.theme import COLORS
from tunehive.studio.updates import UpdatesCard
from tunehive.studio.widgets import dot, fit_to_screen, label

THIS_COMPUTER = "computer"
HUB = "hub"


def _value(shown: str) -> QLabel:
    value = label(shown or "—", word_wrap=True)
    value.setTextFormat(Qt.TextFormat.PlainText)
    value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return value


class FactsGrid(QWidget):
    """Name / value rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(4)
        self.grid.setColumnStretch(1, 1)

    def set_rows(self, rows: Sequence[tuple[str, str]]) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        for row, (name, shown) in enumerate(rows):
            self.grid.addWidget(label(name, "Secondary"), row, 0, Qt.AlignmentFlag.AlignTop)
            self.grid.addWidget(_value(shown), row, 1)

    def values(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for row in range(self.grid.rowCount()):
            name, shown = self.grid.itemAtPosition(row, 0), self.grid.itemAtPosition(row, 1)
            if name is not None and shown is not None:
                name_w, shown_w = name.widget(), shown.widget()
                if isinstance(name_w, QLabel) and isinstance(shown_w, QLabel):
                    found[name_w.text()] = shown_w.text()
        return found


def _status_line(color: str, message: str) -> str:
    return dot(color, message)


class ServerTab(QWidget):
    """One SSH server: whether it answers, and what it is. Without Tunehive there, a
    button installs it (and uv first, if that is missing too)."""

    install_requested = Signal(str, bool)
    """The host, and whether uv must be installed first."""

    def __init__(
        self,
        host: str,
        read: Callable[[str], ServerFacts] = server_facts,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.host = host
        self._read = read
        self.facts: ServerFacts | None = None
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        self.status = label("", "", word_wrap=True, rich=True)  # escaped dot lines
        layout.addWidget(self.status)
        self.grid = FactsGrid()
        layout.addWidget(self.grid)
        layout.addStretch(1)
        self.install_note = label("", "Secondary", word_wrap=True)
        self.install_note.hide()
        layout.addWidget(self.install_note)
        buttons = QHBoxLayout()
        self.reload = QPushButton(self.tr("Check again"))
        self.install = QPushButton()
        self.install.setObjectName("Primary")
        self.install.hide()
        buttons.addWidget(self.reload)
        buttons.addStretch(1)
        buttons.addWidget(self.install)
        layout.addLayout(buttons)
        self.reload.clicked.connect(self.load)
        self.install.clicked.connect(self._on_install)

    def _needs_uv(self) -> bool:
        return self.facts is not None and not self.facts.text("uv")

    def _on_install(self) -> None:
        self.install_requested.emit(self.host, self._needs_uv())

    def set_installing(self, with_uv: bool) -> None:
        self.install.hide()
        self.reload.setEnabled(False)
        self.status.setText(
            _status_line(
                COLORS["info"],
                self.tr(
                    "Installing uv, then Tunehive… The server downloads PyTorch and the "
                    "other dependencies; this can take several minutes."
                )
                if with_uv
                else self.tr(
                    "Installing Tunehive… The server downloads PyTorch and the other "
                    "dependencies; this can take several minutes."
                ),
            )
        )

    def _offer_install(self) -> None:
        facts = self.facts
        missing = facts is not None and not facts.text("tunehive")
        if missing and self._needs_uv():
            self.install.setText(self.tr("Install uv and Tunehive"))
            self.install_note.setText(
                self.tr(
                    "uv and Tunehive are not installed here. Studio installs uv for your user "
                    "(from astral.sh, no administrator rights), then the same Tunehive as on "
                    "this computer."
                )
            )
        elif missing:
            self.install.setText(self.tr("Install Tunehive"))
            self.install_note.setText(
                self.tr(
                    "Tunehive is not installed here. Studio installs the same Tunehive as "
                    "on this computer."
                )
            )
        self.install.setVisible(missing)
        self.install_note.setVisible(missing)

    def load(self) -> None:
        self.reload.setEnabled(False)
        self.status.setText(self.tr("Connecting to %1…").replace("%1", self.host))
        host = self.host
        run_in_background(lambda: self._read(host), self.show_facts, self.show_error)

    def show_facts(self, facts: ServerFacts) -> None:
        self.facts = facts
        self.reload.setEnabled(True)
        self.status.setText(
            _status_line(COLORS["success"], self.tr("Connected over SSH with Tunehive's key."))
        )
        gpu = facts.gpu
        if gpu is not None:
            shown_gpu = gpu.name
            if gpu.memory_bytes:
                shown_gpu += ", " + text.gigabytes(gpu.memory_bytes)
            if gpu.driver:
                shown_gpu += " · " + self.tr("driver %1").replace("%1", gpu.driver)
        else:
            shown_gpu = self.tr("No NVIDIA GPU found: training would run on the CPU (slow).")
        memory = ""
        if facts.memory_bytes:
            memory = text.gigabytes(facts.memory_bytes)
            if facts.memory_available_bytes is not None:
                memory += " · " + self.tr("%1 free").replace(
                    "%1", text.gigabytes(facts.memory_available_bytes)
                )
        cpus = facts.text("cpu_model")
        if facts.cpus:
            cpus = self.tr("%1 cores").replace("%1", text.integer(facts.cpus)) + (
                " · " + cpus if cpus else ""
            )
        not_installed = self.tr("not installed")
        rows = [
            (self.tr("System"), facts.text("os")),
            (self.tr("Kernel"), facts.text("kernel")),
            (self.tr("Processor"), cpus),
            (self.tr("Memory"), memory),
            ("GPU", shown_gpu),
            (
                self.tr("Free disk"),
                text.gigabytes(facts.disk_free_bytes) if facts.disk_free_bytes else "",
            ),
            ("Python", facts.text("python") or not_installed),
            ("uv", facts.text("uv") or not_installed),
            ("Tunehive", facts.text("tunehive") or not_installed),
            (
                self.tr("Running for"),
                text.duration(facts.uptime_seconds) if facts.uptime_seconds else "",
            ),
        ]
        self.grid.set_rows(rows)
        self._offer_install()

    def show_error(self, exc: Exception) -> None:
        self.reload.setEnabled(True)
        self.status.setText(_status_line(COLORS["danger"], text.exception_message(exc)))


class HubTab(QWidget):
    """The team server: where it is, whether it answers, who is on it, its GPU servers."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        self.status = label("", "", word_wrap=True, rich=True)  # escaped dot lines
        layout.addWidget(self.status)
        self.grid = FactsGrid()
        layout.addWidget(self.grid)
        layout.addWidget(label(self.tr("Team"), "CardTitle"))
        self.members = FactsGrid()
        layout.addWidget(self.members)
        layout.addWidget(label(self.tr("Training servers"), "CardTitle"))
        self.workers = FactsGrid()
        layout.addWidget(self.workers)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.settings = QPushButton(self.tr("Team server settings…"))
        buttons.addWidget(self.settings)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def show_hub(
        self,
        url: str | None,
        state: str,
        error: str,
        user_id: str | None,
        role: str | None,
        members: Sequence[TeamMember],
    ) -> None:
        if url is None:
            self.status.setText(
                _status_line(
                    COLORS["text_muted"],
                    self.tr("Not connected to a team server. Events stay on this computer."),
                )
            )
        elif state == "connected":
            self.status.setText(_status_line(COLORS["success"], self.tr("Connected.")))
        else:
            self.status.setText(
                _status_line(COLORS["danger"], error or self.tr("The team server does not answer."))
            )
        self.grid.set_rows(
            [
                (self.tr("Address"), url or ""),
                (self.tr("Signed in as"), user_id or ""),
                (self.tr("Role"), role or ""),
            ]
            if url
            else []
        )
        self.members.set_rows(
            [
                (
                    member.display_name,
                    self.tr("online") if member.online else self.tr("offline"),
                )
                for member in members
            ]
        )

    def show_workers(self, workers: Sequence[WorkerInfo]) -> None:
        rows: list[tuple[str, str]] = []
        for worker in workers:
            parts = [self.tr("online") if worker.online else self.tr("offline")]
            hardware = worker.hardware
            if hardware is not None and hardware.device_name:
                parts.append(hardware.device_name)
            if worker.running_job_id:
                parts.append(self.tr("training %1").replace("%1", worker.running_job_id))
            if worker.queued_jobs:
                parts.append(self.tr("%1 waiting").replace("%1", text.integer(worker.queued_jobs)))
            rows.append((worker.name, " · ".join(parts)))
        self.workers.set_rows(rows or [(self.tr("None yet"), "")])


class SystemInfoDialog(QDialog):
    """Tabs: this computer, one per SSH server, the Hub."""

    add_server_requested = Signal()
    hub_settings_requested = Signal()

    def __init__(
        self,
        hosts: Sequence[str],
        parent: QWidget | None = None,
        load: bool = True,
        read: Callable[[str], ServerFacts] = server_facts,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("System info"))
        fit_to_screen(self, 640, 560)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.computer = EnvironmentPanel(load=load)
        self.updates = UpdatesCard()
        computer_page = QWidget()
        computer_layout = QVBoxLayout(computer_page)
        computer_layout.setContentsMargins(0, 0, 0, 0)
        computer_layout.addWidget(self.computer)
        computer_layout.addWidget(self.updates)
        self._add_tab(computer_page, self.tr("This computer"), THIS_COMPUTER)
        self.servers: dict[str, ServerTab] = {}
        for host in hosts:
            tab = ServerTab(host, read)
            self.servers[host] = tab
            self._add_tab(tab, "SSH · " + host, host)
            if load:
                tab.load()
        self.hub = HubTab()
        self._add_tab(self.hub, "Hub", HUB)
        buttons = QHBoxLayout()
        add = QPushButton(self.tr("Connect a server…"))
        buttons.addWidget(add)
        buttons.addStretch(1)
        close = QPushButton(self.tr("Close"))
        close.setObjectName("Primary")
        buttons.addWidget(close)
        layout.addLayout(buttons)
        add.clicked.connect(self.add_server_requested)
        add.clicked.connect(self.accept)
        self.hub.settings.clicked.connect(self.hub_settings_requested)
        close.clicked.connect(self.accept)

    def _add_tab(self, page: QWidget, title: str, key: str) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        holder = QWidget()
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(12, 12, 12, 12)
        inner.addWidget(page)
        scroll.setWidget(holder)
        scroll.setProperty("tab_key", key)
        self.tabs.addTab(scroll, title)

    def show_tab(self, key: str) -> None:
        for index in range(self.tabs.count()):
            page = self.tabs.widget(index)
            if page is not None and page.property("tab_key") == key:
                self.tabs.setCurrentIndex(index)
                return

    def current_tab(self) -> str:
        current = self.tabs.currentWidget()
        return str(current.property("tab_key")) if current is not None else ""
