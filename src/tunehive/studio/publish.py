"""The publish step: share versions with the team, review them, publish one.

Builders submit versions from their project to the team server. A reviewer (someone
else, unless an admin) approves or rejects them, and publishes an approved one; an
earlier version can be published again (a rollback). Every step is in the team's
activity log with who did it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from tunehive.core.assistants.versions import VersionRecord
from tunehive.protocol.registry import RegistryAssistant, RegistryVersion, Role
from tunehive.studio import text
from tunehive.studio.pages import page_header, page_layout, section_layout
from tunehive.studio.widgets import Badge, Card, EmptyState, label

Action = str
"""One of: submit, approve, reject, publish, rollback."""


@dataclass(frozen=True)
class PublishRow:
    version_id: str
    number: int
    local: VersionRecord | None
    remote: RegistryVersion | None

    @property
    def state(self) -> str:
        return self.remote.state if self.remote is not None else "local"


def publish_rows(
    local: Sequence[VersionRecord], registry: RegistryAssistant | None
) -> list[PublishRow]:
    """This project's versions and the team server's, newest first."""
    remote = {v.version_id: v for v in registry.versions} if registry else {}
    ids = {v.version_id: v.number for v in local} | {v: r.number for v, r in remote.items()}
    by_id = {v.version_id: v for v in local}
    return [
        PublishRow(version_id, number, by_id.get(version_id), remote.get(version_id))
        for version_id, number in sorted(ids.items(), key=lambda item: -item[1])
    ]


def allowed_actions(
    row: PublishRow, me: str | None, role: Role | None, published: str | None
) -> set[Action]:
    """What this user may do with a version, given its state and their role."""
    if me is None or role is None:
        return set()
    reviewer = role in ("reviewer", "admin")
    builder = role in ("builder", "reviewer", "admin")
    actions: set[Action] = set()
    if row.remote is None:
        if builder and row.local is not None:
            actions.add("submit")
        return actions
    state = row.remote.state
    if reviewer and state == "submitted":
        actions.add("reject")
        if row.remote.submitted_by != me or role == "admin":
            actions.add("approve")
    if reviewer and state == "approved":
        actions.add("publish")
    if reviewer and state == "retired" and published is not None:
        actions.add("rollback")
    return actions


class PublishPage(QWidget):
    refresh_requested = Signal()
    action_requested = Signal(str, str, object)
    """Action, version ID, review note (str or None)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.rows: list[PublishRow] = []
        self.me: str | None = None
        self.role: Role | None = None
        self.published: str | None = None
        self.names: Mapping[str, str] = {}

        layout = page_layout(self)
        header, _ = page_header(
            self.tr("Publish"),
            self.tr(
                "Share versions with the team. A reviewer approves a version, then publishes "
                "it; an earlier version can be published again at any time."
            ),
        )
        self.refresh = QPushButton(self.tr("Refresh"))
        header.addWidget(self.refresh, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        self.offline = EmptyState(
            self.tr("Not connected to a team server"),
            self.tr("Connect to your team server in the top bar to submit and publish versions."),
        )
        layout.addWidget(self.offline)
        self.empty = EmptyState(
            self.tr("No versions yet"),
            self.tr("Evaluate a run and turn it into a version; versions can be submitted."),
        )
        layout.addWidget(self.empty)

        self.content = QWidget()
        body = section_layout(self.content)
        self.summary = label("", "Secondary", word_wrap=True)
        body.addWidget(self.summary)

        table_card = Card()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("Version"),
                self.tr("State"),
                self.tr("Evaluation"),
                self.tr("Submitted by"),
                self.tr("Reviewed by"),
                self.tr("Note"),
            ]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(220)
        table_card.body.addWidget(self.table)
        body.addWidget(table_card)

        actions = Card()
        self.selected = label("", "CardTitle")
        actions.body.addWidget(self.selected)
        self.note = QLineEdit()
        self.note.setPlaceholderText(self.tr("Review note (optional, stays on the team server)"))
        self.note.setMaxLength(1000)
        actions.body.addWidget(self.note)
        row = QHBoxLayout()
        self.hint = label("", "Secondary", word_wrap=True)
        row.addWidget(self.hint, 1)
        self.buttons: dict[Action, QPushButton] = {
            "submit": QPushButton(self.tr("Submit to the team")),
            "reject": QPushButton(self.tr("Reject")),
            "approve": QPushButton(self.tr("Approve")),
            "publish": QPushButton(self.tr("Publish")),
            "rollback": QPushButton(self.tr("Publish this version again")),
        }
        self.buttons["reject"].setObjectName("Danger")
        for name in ("submit", "approve", "publish", "rollback"):
            self.buttons[name].setObjectName("Primary")
        for name, button in self.buttons.items():
            row.addWidget(button)
            button.clicked.connect(lambda _=False, n=name: self._act(n))
        actions.body.addLayout(row)
        body.addWidget(actions)
        layout.addWidget(self.content)
        layout.addStretch(1)

        self.refresh.clicked.connect(self.refresh_requested)
        self.table.itemSelectionChanged.connect(self._update_actions)
        self.set_data([], None, None, None, {}, connected=False)

    # --- data -----------------------------------------------------------------------------

    def set_data(
        self,
        local: Sequence[VersionRecord],
        registry: RegistryAssistant | None,
        me: str | None,
        role: Role | None,
        names: Mapping[str, str],
        connected: bool,
    ) -> None:
        selected = self.current_version()
        self.rows = publish_rows(local, registry) if connected else []
        self.me, self.role, self.names = me, role, names
        self.published = registry.published_version_id if registry else None
        self.offline.setVisible(not connected)
        self.empty.setVisible(connected and not self.rows)
        self.content.setVisible(connected and bool(self.rows))
        self.summary.setText(
            self.tr("Published: %1. Your role: %2.")
            .replace("%1", self.published or self.tr("none yet"))
            .replace("%2", text.role_name(role) if role else "—")
        )
        self.table.setRowCount(len(self.rows))
        for index, row in enumerate(self.rows):
            self._fill_row(index, row)
        self.table.resizeRowsToContents()
        if self.rows:
            ids = [r.version_id for r in self.rows]
            self.table.selectRow(ids.index(selected) if selected in ids else 0)
        self._update_actions()

    def current_version(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or rows[0].row() >= len(self.rows):
            return None
        return self.rows[rows[0].row()].version_id

    def set_busy(self, busy: bool) -> None:
        self.refresh.setEnabled(not busy)
        for button in self.buttons.values():
            button.setEnabled(not busy)
        if not busy:
            self._update_actions()

    # --- helpers --------------------------------------------------------------------------

    def _fill_row(self, index: int, row: PublishRow) -> None:
        version = row.version_id
        if row.version_id == self.published:
            version += "  ★"
        self.table.setItem(index, 0, QTableWidgetItem(version))
        self.table.setCellWidget(index, 1, _cell(Badge(text.version_state(row.state), row.state)))
        remote, local = row.remote, row.local
        if remote is not None:
            improved, regressed = remote.improved, remote.regressed
        elif local is not None:
            improved, regressed = local.eval_summary.improved, local.eval_summary.regressed
        else:
            improved = regressed = 0
        self.table.setItem(
            index,
            2,
            QTableWidgetItem(
                self.tr("%1 improved, %2 regressed")
                .replace("%1", text.integer(improved))
                .replace("%2", text.integer(regressed))
            ),
        )
        self.table.setItem(
            index, 3, QTableWidgetItem(self._name(remote.submitted_by if remote else None))
        )
        reviewer = self._name(remote.reviewed_by if remote else None)
        if remote is not None and remote.self_approved:
            reviewer += " " + self.tr("(own version)")
        self.table.setItem(index, 4, QTableWidgetItem(reviewer))
        self.table.setItem(index, 5, QTableWidgetItem(remote.review_note or "" if remote else ""))

    def _name(self, user_id: str | None) -> str:
        if user_id is None:
            return "—"
        if user_id == self.me:
            return self.tr("you")
        return self.names.get(user_id, user_id)

    def _update_actions(self) -> None:
        version = self.current_version()
        row = next((r for r in self.rows if r.version_id == version), None)
        allowed = allowed_actions(row, self.me, self.role, self.published) if row else set()
        for name, button in self.buttons.items():
            button.setVisible(name in allowed)
        self.note.setVisible(bool(allowed & {"approve", "reject"}))
        self.selected.setText(version or "")
        hints = {
            "local": self.tr("Only in this project. Submit it so a reviewer can look at it."),
            "submitted": self.tr("Waiting for a reviewer."),
            "approved": self.tr("Approved; a reviewer can publish it."),
            "rejected": self.tr("Rejected. Make a new version with the changes."),
            "published": self.tr("Published: this is the version the team uses."),
            "retired": self.tr("Published before; it can be published again."),
            "rolled_back": self.tr("Taken out of service by a rollback."),
        }
        hint = hints.get(row.state, "") if row else ""
        own_waiting = (
            row is not None
            and row.remote is not None
            and row.state == "submitted"
            and "approve" not in allowed
            and row.remote.submitted_by == self.me
        )
        if own_waiting:
            hint = self.tr("Waiting for a reviewer: someone else must approve your version.")
        self.hint.setText(hint)

    def _act(self, action: Action) -> None:
        version = self.current_version()
        if version is None:
            return
        note = self.note.text().strip() or None
        self.action_requested.emit(action, version, note)
        if action in ("approve", "reject"):
            self.note.clear()


def _cell(widget: QWidget) -> QWidget:
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(6, 2, 6, 2)
    row.addWidget(widget)
    row.addStretch(1)
    return holder
