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
from tunehive.studio import text
from tunehive.studio.theme import COLORS
from tunehive.studio.widgets import Card, label


def initials(name: str) -> str:
    parts = [p for p in name.replace("_", " ").split() if p]
    letters = "".join(p[0] for p in parts[:2]) or "?"
    return letters.upper()


class TopBar(QWidget):
    assistant_selected = Signal(str)
    new_assistant_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(52)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        self.brand = label("⬡  Tunehive", "Brand")
        self.project = label("", "TopBarMuted")
        self.selector = QComboBox()
        self.selector.setObjectName("AssistantSelector")
        self.selector.setToolTip(self.tr("Assistant"))
        self.new_button = QPushButton(self.tr("+ New assistant"))
        self.new_button.setObjectName("TopBarButton")
        self.hardware = label(self.tr("Detecting hardware…"), "TopBarMuted")
        self.hub = label("", "TopBarMuted")
        self.avatar = label("", "Avatar")
        self.avatar.setFixedSize(28, 28)
        self.avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(self.brand)
        layout.addSpacing(12)
        layout.addWidget(self.project)
        layout.addWidget(self.selector)
        layout.addWidget(self.new_button)
        layout.addStretch(1)
        layout.addWidget(self.hardware)
        layout.addSpacing(8)
        layout.addWidget(self.hub)
        layout.addSpacing(8)
        layout.addWidget(self.avatar)

        self.set_hub_connected(False)
        self.selector.currentIndexChanged.connect(self._on_index_changed)
        self.new_button.clicked.connect(self.new_assistant_requested)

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
        if info is None:
            self.hardware.setText(self.tr("Hardware unknown"))
        elif info.device == "cuda" and info.total_memory_bytes:
            self.hardware.setText(
                self.tr("GPU: %1 · %2")
                .replace("%1", (info.device_name or "CUDA").replace("NVIDIA GeForce ", ""))
                .replace("%2", text.gigabytes(info.total_memory_bytes))
            )
        elif info.device == "mps":
            self.hardware.setText(self.tr("Apple GPU (MPS)"))
        else:
            self.hardware.setText(self.tr("CPU only"))

    def set_hub_connected(self, connected: bool) -> None:
        color = COLORS["success"] if connected else COLORS["topbar_muted"]
        status = (
            self.tr("Connected to team server")
            if connected
            else self.tr("Team server not connected")
        )
        self.hub.setText(f'<span style="color:{color}">●</span> {status}')

    def set_user(self, identity: LocalIdentity) -> None:
        self.avatar.setText(initials(identity.display_name))
        self.avatar.setToolTip(identity.display_name)

    def _on_index_changed(self, index: int) -> None:
        assistant_id = self.selector.itemData(index)
        if assistant_id:
            self.assistant_selected.emit(str(assistant_id))


STEPS: tuple[str, ...] = ("overview", "dataset", "model", "training", "evaluation", "export")


class Sidebar(QWidget):
    step_selected = Signal(str)
    run_opened = Signal(str)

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
            "overview": self.tr("Overview"),
            "dataset": self.tr("1  Dataset"),
            "model": self.tr("2  Model"),
            "training": self.tr("3  Training"),
            "evaluation": self.tr("4  Evaluation"),
            "export": self.tr("5  Export"),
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

        layout.addSpacing(16)
        layout.addWidget(label(self.tr("RECENT RUNS"), "SectionLabel"))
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
        self.body.addWidget(
            label(
                self.tr("Not connected to a team server. Your activity stays on this computer."),
                "Secondary",
                word_wrap=True,
            )
        )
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
