"""Window chrome: the top bar, the workflow sidebar and the team panel."""

from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tunehive.core.assistants.project import Assistant, RunSummary
from tunehive.core.identity import LocalIdentity
from tunehive.core.models.hardware import HardwareInfo
from tunehive.protocol.events import Event
from tunehive.protocol.hub_api import TeamMember
from tunehive.studio import text
from tunehive.studio.logo import logo_pixmap
from tunehive.studio.profile import DEFAULT_AVATAR_COLOR, avatar_style, initials
from tunehive.studio.theme import COLORS, current_theme
from tunehive.studio.widgets import Card, dot, label


class TopBar(QWidget):
    assistant_selected = Signal(str)
    new_assistant_requested = Signal()
    profile_requested = Signal()
    hub_requested = Signal()
    server_requested = Signal()
    environment_requested = Signal()
    theme_toggle_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(52)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        self.logo = QLabel()
        self.logo.setPixmap(logo_pixmap(24, self.devicePixelRatioF()))
        self.brand = label("Tunehive", "Brand")
        self.project = label("", "TopBarMuted")
        self.selector = QComboBox()
        self.selector.setObjectName("AssistantSelector")
        self.selector.setToolTip(self.tr("Assistant"))
        self.new_button = QPushButton(self.tr("+ New assistant"))
        self.new_button.setObjectName("TopBarButton")
        self.hardware = QPushButton(self.tr("System info"))
        self.hardware.setObjectName("HubButton")
        self.hardware.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hardware.setToolTip(self.tr("This computer, SSH servers and the team server"))
        self.hub = QPushButton()
        self.hub.setObjectName("HubButton")
        self.hub.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hub.setToolTip(self.tr("Team server settings"))
        self.server = QPushButton(self.tr("Connect a server"))
        self.server.setObjectName("HubButton")
        self.server.setCursor(Qt.CursorShape.PointingHandCursor)
        self.server.setToolTip(self.tr("Train on your own computer or server over SSH"))
        self.theme = QPushButton()
        self.theme.setObjectName("HubButton")
        self.theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_theme_name(current_theme())
        self.avatar = QPushButton()
        self.avatar.setObjectName("Avatar")
        self.avatar.setFixedSize(28, 28)
        self.avatar.setCursor(Qt.CursorShape.PointingHandCursor)
        self.avatar_color = DEFAULT_AVATAR_COLOR

        layout.addWidget(self.logo)
        layout.addWidget(self.brand)
        layout.addSpacing(12)
        layout.addWidget(self.project)
        layout.addWidget(self.selector)
        layout.addWidget(self.new_button)
        layout.addStretch(1)
        layout.addWidget(self.hardware)
        layout.addSpacing(8)
        layout.addWidget(self.server)
        layout.addWidget(self.hub)
        layout.addWidget(self.theme)
        layout.addSpacing(8)
        layout.addWidget(self.avatar)

        self.set_hub_state("off")
        self.hub.clicked.connect(self.hub_requested)
        self.server.clicked.connect(self.server_requested)
        self.hardware.clicked.connect(self.environment_requested)
        self.theme.clicked.connect(self.theme_toggle_requested)
        self.selector.currentIndexChanged.connect(self._on_index_changed)
        self.new_button.clicked.connect(self.new_assistant_requested)
        self.avatar.clicked.connect(self.profile_requested)

    def set_project(self, name: str | None) -> None:
        self.project.setText(self.tr("Project: %1").replace("%1", name) if name else "")
        self.project.setVisible(bool(name))
        self.selector.setVisible(bool(name))
        self.new_button.setVisible(bool(name))

    def set_assistants(self, assistants: Sequence[Assistant], selected: str | None) -> None:
        self.selector.blockSignals(True)
        self.selector.clear()
        for assistant in assistants:
            self.selector.addItem(assistant.name, assistant.assistant_id)
        index = self.selector.findData(selected) if selected else -1
        self.selector.setCurrentIndex(index if index >= 0 else 0 if assistants else -1)
        self.selector.setEnabled(bool(assistants))
        if not assistants:
            self.selector.setPlaceholderText(self.tr("No assistants yet"))
        self.selector.blockSignals(False)

    def set_hardware(self, info: HardwareInfo | None) -> None:
        """The System info button; the GPU it found is in the tooltip."""
        if info is None:
            found = self.tr("Hardware unknown")
        elif info.device == "cuda" and info.total_memory_bytes:
            found = (
                self.tr("GPU: %1 · %2")
                .replace("%1", (info.device_name or "CUDA").replace("NVIDIA GeForce ", ""))
                .replace("%2", text.gigabytes(info.total_memory_bytes))
            )
        elif info.device == "mps":
            found = self.tr("Apple GPU (MPS)")
        else:
            found = self.tr("CPU only")
        self.hardware.setText(self.tr("System info"))
        self.hardware.setToolTip(
            found + "\n" + self.tr("This computer, SSH servers and the team server")
        )

    def set_servers(self, hosts: Sequence[str], state: str) -> None:
        """SSH servers: ``none``, ``checking``, ``connected`` or ``error`` (one is not
        reachable now). Connected shows a green dot, like the team server."""
        if not hosts or state == "none":
            self.server.setText(self.tr("Connect a server"))
            self.server.setToolTip(self.tr("Train on your own computer or server over SSH"))
            state = "off"
        elif state == "checking":
            self.server.setText(self.tr("● Checking the server…"))
        elif state == "connected":
            self.server.setText(
                self.tr("● Connected to %1").replace("%1", hosts[0])
                if len(hosts) == 1
                else self.tr("● Connected to %1 servers").replace("%1", text.integer(len(hosts)))
            )
            self.server.setToolTip(self.tr("Details in System info"))
        else:
            self.server.setText(self.tr("● Server unreachable"))
            self.server.setToolTip(self.tr("Details in System info"))
        self.server.setProperty("state", "off" if state == "checking" else state)
        self.server.style().unpolish(self.server)
        self.server.style().polish(self.server)

    def set_theme_name(self, name: str) -> None:
        """Show the theme the button switches to (the saved one, after a restart)."""
        self.theme.setText("☀" if name == "dark" else "☾")
        self.theme.setToolTip(
            self.tr("Switch to the light theme")
            if name == "dark"
            else self.tr("Switch to the dark theme")
        )

    def set_hub_state(self, state: str) -> None:
        """``off``, ``connected`` or ``error`` (set up, but not reachable right now)."""
        texts = {
            "connected": self.tr("● Connected to team server"),
            "error": self.tr("● Team server unreachable"),
            "off": self.tr("● Team server not connected"),
        }
        self.hub.setText(texts.get(state, texts["off"]))
        self.hub.setProperty("state", state)
        # Qt applies property selectors ([state="..."]) only when the widget is polished.
        self.hub.style().unpolish(self.hub)
        self.hub.style().polish(self.hub)

    def set_user(self, identity: LocalIdentity, color: str | None = None) -> None:
        if color is not None:
            self.avatar_color = color
        self.avatar.setText(initials(identity.display_name))
        self.avatar.setToolTip(self.tr("%1 · your profile").replace("%1", identity.display_name))
        self.avatar.setAccessibleName(self.tr("Your profile"))
        self.apply_colors()

    def apply_colors(self) -> None:
        """The avatar's chosen color, from the active theme (called on a theme switch)."""
        self.avatar.setStyleSheet(avatar_style(self.avatar_color, 28) + " font-size: 9pt;")

    def select_assistant(self, assistant_id: str) -> None:
        """Pick an assistant as if chosen in the list (``assistant_selected`` fires)."""
        index = self.selector.findData(assistant_id)
        if index >= 0:
            self.selector.setCurrentIndex(index)

    def _on_index_changed(self, index: int) -> None:
        assistant_id = self.selector.itemData(index)
        if assistant_id:
            self.assistant_selected.emit(str(assistant_id))


STEPS: tuple[str, ...] = ("overview", "prepare", "results")
"""Home, then the two workflow screens (see ``screens.py``)."""


class Sidebar(QWidget):
    step_selected = Signal(str)
    run_opened = Signal(str)
    compare_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(220)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(4)

        layout.addWidget(label(self.tr("WORKFLOW"), "SectionLabel"))
        titles = {
            "overview": self.tr("Home"),
            "prepare": self.tr("1  Prepare"),
            "results": self.tr("2  Results"),
        }
        self.buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for key in STEPS:
            button = QPushButton(titles[key])
            button.setObjectName("StepButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, k=key: self.step_selected.emit(k))
            self._group.addButton(button)
            self.buttons[key] = button
            layout.addWidget(button)
        self.buttons["overview"].setToolTip(self.tr("The latest run, versions and all runs"))
        self.buttons["prepare"].setToolTip(
            self.tr("Dataset, documents, base model and training settings")
        )
        self.buttons["results"].setToolTip(self.tr("Training, evaluation, export and publishing"))

        layout.addSpacing(16)
        recent_header = QHBoxLayout()
        recent_header.addWidget(label(self.tr("RECENT RUNS"), "SectionLabel"))
        recent_header.addStretch(1)
        self.compare = QPushButton(self.tr("Compare"))
        self.compare.setObjectName("LinkButton")
        self.compare.setToolTip(self.tr("Compare the settings and loss curves of runs"))
        self.compare.hide()
        self.compare.clicked.connect(self.compare_requested)
        recent_header.addWidget(self.compare)
        layout.addLayout(recent_header)
        self._recent = QVBoxLayout()
        self._recent.setSpacing(2)
        layout.addLayout(self._recent)
        layout.addStretch(1)
        self.buttons["overview"].setChecked(True)

    def select(self, step: str) -> None:
        self.buttons[step].setChecked(True)

    def set_steps_enabled(self, enabled: bool) -> None:
        for button in self.buttons.values():
            button.setEnabled(enabled)

    def set_recent_runs(self, runs: Sequence[RunSummary]) -> None:
        while self._recent.count():
            item = self._recent.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        self.compare.setVisible(sum(1 for run in runs if run.status == "finished") >= 2)
        if not runs:
            self._recent.addWidget(label(self.tr("No runs yet"), "RecentRun"))
            return
        for run in runs[:5]:
            detail = text.run_status(run.status)
            if run.status == "finished" and run.final_loss is not None:
                detail = self.tr("loss %1").replace("%1", text.number(run.final_loss))
            entry = QPushButton(f"{text.short_run(run.run_id)} · {detail}")
            entry.setObjectName("RecentRun")
            entry.setCursor(Qt.CursorShape.PointingHandCursor)
            entry.setToolTip(self.tr("Open run %1").replace("%1", run.run_id))
            entry.clicked.connect(lambda _=False, r=run.run_id: self.run_opened.emit(r))
            self._recent.addWidget(entry)


class TeamPanel(Card):
    """Who is online and what they are doing. Until a Hub exists: local activity only."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(290)
        header = QHBoxLayout()
        header.addWidget(label(self.tr("Team"), "CardTitle"))
        header.addStretch(1)
        self.status = label(self.tr("Offline"), "Badge")
        self.status.setStyleSheet(
            f"color: {COLORS['text_secondary']}; background: {COLORS['canvas']};"
        )
        header.addWidget(self.status)
        self.body.addLayout(header)
        self.description = label("", "Secondary", word_wrap=True)
        self.body.addWidget(self.description)
        self.members_title = label(self.tr("MEMBERS"), "SectionLabel")
        self.body.addSpacing(6)
        self.body.addWidget(self.members_title)
        self._members = QVBoxLayout()
        self._members.setSpacing(8)
        self.body.addLayout(self._members)
        self.body.addSpacing(10)
        self.body.addWidget(label(self.tr("RECENT ACTIVITY"), "SectionLabel"))
        feed = QWidget()
        feed.setObjectName("Feed")
        feed.setStyleSheet("QWidget#Feed { background: transparent; }")
        self._activity = QVBoxLayout(feed)
        self._activity.setContentsMargins(0, 0, 0, 0)
        self._activity.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.setWidget(feed)
        self.body.addWidget(scroll, 1)
        self.me: str | None = None
        self._shown: tuple[Sequence[TeamMember] | None, str, str] = (None, "off", "")
        self.set_team(None, "off")

    def apply_colors(self) -> None:
        self.set_team(*self._shown)

    def set_team(
        self, members: Sequence[TeamMember] | None, state: str, error_key: str = ""
    ) -> None:
        """Show the team from the Hub; ``members`` is None while not connected."""
        self._shown = (members, state, error_key)
        badges = {
            "connected": (self.tr("Online"), COLORS["success"], COLORS["success_soft"]),
            "error": (self.tr("Offline"), COLORS["danger"], COLORS["danger_soft"]),
            "off": (self.tr("Offline"), COLORS["text_secondary"], COLORS["canvas"]),
        }
        caption, foreground, background = badges.get(state, badges["off"])
        self.status.setText(caption)
        self.status.setStyleSheet(f"color: {foreground}; background: {background};")
        if state == "connected":
            self.description.setText(self.tr("Activity of this project is shared with the team."))
        elif state == "error":
            self.description.setText(
                text.error_message(error_key or "hub.unreachable")
                + " "
                + self.tr("Your activity is sent when the connection is back.")
            )
        else:
            self.description.setText(
                self.tr("Not connected to a team server. Your activity stays on this computer.")
            )

        while self._members.count():
            item = self._members.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        shown = state == "connected" and members is not None
        self.members_title.setVisible(shown)
        if not shown or members is None:
            return
        for member in members:
            self._members.addWidget(self._member_row(member))

    def _member_row(self, member: TeamMember) -> QWidget:
        row = QWidget()
        rows = QVBoxLayout(row)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        color = COLORS["success"] if member.online else COLORS["text_muted"]
        name = member.display_name
        if member.user_id == self.me:
            name = self.tr("%1 (you)").replace("%1", name)
        rows.addWidget(label(dot(color, name), word_wrap=True, rich=True))  # name escaped
        run = member.current_run
        if run is not None:
            parts = [
                self.tr("Training %1 %2")
                .replace("%1", run.assistant_name or run.assistant_id)
                .replace("%2", text.short_run(run.run_id))
            ]
            if run.step is not None and run.total_steps:
                parts.append(text.integer(round(100 * run.step / run.total_steps)) + "%")
            if run.loss is not None:
                parts.append(self.tr("loss %1").replace("%1", text.number(run.loss)))
            if run.eta_seconds is not None:
                parts.append(self.tr("%1 left").replace("%1", text.duration(run.eta_seconds)))
            detail = " · ".join(parts)
        elif member.online:
            detail = self.tr("Online")
        elif member.last_seen is not None:
            detail = self.tr("Last seen %1").replace("%1", text.relative_time(member.last_seen))
        else:
            detail = self.tr("Not seen yet")
        rows.addWidget(label(detail, "Muted", word_wrap=True))
        return row

    def set_activity(self, events: Sequence[Event], names: Mapping[str, str]) -> None:
        while self._activity.count():
            item = self._activity.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        if not events:
            self._activity.addWidget(label(self.tr("Nothing yet"), "Muted"))
            self._activity.addStretch(1)
            return
        for event in events:
            row = QWidget()
            rows = QVBoxLayout(row)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(0)
            rows.addWidget(label(text.describe_event(event, names), word_wrap=True))
            rows.addWidget(label(text.relative_time(event.timestamp), "Muted"))
            self._activity.addWidget(row)
        self._activity.addStretch(1)


__all__ = ["STEPS", "QLabel", "Sidebar", "TeamPanel", "TopBar", "initials"]
