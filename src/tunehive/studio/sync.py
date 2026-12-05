"""Studio's link to the Hub: heartbeats, the team panel and the offline queue.

Every few seconds, on a background thread: say "I'm here" (which returns the team
panel) and send the open project's unsent events. When the Hub can't be reached,
events simply stay in the local log and go out on a later tick. When the Hub asks
to slow down (a rate limit), the events wait as long as it says, without an error.
The UI thread never waits for the network.
"""

import contextlib
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.sync.client import HubClient, HubRateLimitedError, flush
from tunehive.core.sync.connection import HubConnection
from tunehive.protocol.hub_api import Team
from tunehive.protocol.registry import Role
from tunehive.studio.tasks import run_in_background

TICK_MS = 5_000
"""As often as training progress events are sent (at most one per 5 s)."""
GOODBYE_TIMEOUT = 2.0


class SyncClient(QObject):
    team_changed = Signal(object)
    """A :class:`~tunehive.protocol.hub_api.Team`."""
    status_changed = Signal(str, str)
    """State ("off", "connected", "error") and, for errors, a message key."""

    def __init__(self, connection: HubConnection | None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.connection: HubConnection | None = None
        self.state = "off"
        self.error_key = ""
        self.user_id: str | None = None
        self.role: Role | None = None
        """Your role on the team server (what you may do in the registry)."""
        """The user's ID on the Hub (it differs from the local ID)."""
        self._client: HubClient | None = None
        self._event_log: Path | None = None
        self._busy = False
        self._flush_after = 0.0
        """``time.monotonic()`` before which events are not sent (the Hub's Retry-After)."""
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self.tick)
        self.set_connection(connection)

    def set_connection(self, connection: HubConnection | None) -> None:
        """Use a new Hub connection (or none). Takes effect on the next tick."""
        if self._client is not None:
            self._client.close()
        self.connection = connection
        self.user_id = None
        self.role = None
        self._flush_after = 0.0
        self._client = HubClient(connection) if connection is not None else None
        if connection is None:
            self._timer.stop()
            self._set_state("off", "")
            self.team_changed.emit(None)
        else:
            self._timer.start()
            self.tick()

    def set_event_log(self, path: Path | None) -> None:
        """The open project's event log, whose unsent events are flushed."""
        self._event_log = path

    def tick(self) -> None:
        client, path = self._client, self._event_log
        if client is None or self._busy:
            return
        self._busy = True
        known = (self.user_id, self.role) if self.user_id and self.role else None
        send = path if time.monotonic() >= self._flush_after else None

        def work() -> tuple[Team, str, Role]:
            if known is None:
                me = client.me()
                user_id, role = me.user_id, me.role
            else:
                user_id, role = known
            team = client.heartbeat()
            if send is not None and send.exists():
                try:
                    with EventLog(send) as log:
                        flush(log, client)
                except HubRateLimitedError as exc:
                    # Not an error to show: the events stay queued and go out later.
                    self._flush_after = time.monotonic() + exc.retry_after
            return team, user_id, role

        run_in_background(
            work,
            lambda result: self._done(client, *result),
            lambda exc: self._failed(client, exc),
        )

    def _done(self, client: HubClient, team: Team, user_id: str, role: Role) -> None:
        self._busy = False
        if client is not self._client:
            return  # the connection changed meanwhile
        self.user_id = user_id
        self.role = role
        self._set_state("connected", "")
        self.team_changed.emit(team)

    def _failed(self, client: HubClient, exc: Exception) -> None:
        self._busy = False
        if client is not self._client:
            return
        if isinstance(exc, HubRateLimitedError):
            # The Hub is fine, it only asks us to wait: no error, try again later.
            self._flush_after = time.monotonic() + exc.retry_after
            return
        key = exc.key if isinstance(exc, TunehiveError) else "hub.unexpected_response"
        self._set_state("error", key)

    def _set_state(self, state: str, key: str) -> None:
        if (state, key) != (self.state, self.error_key):
            self.state, self.error_key = state, key
            self.status_changed.emit(state, key)

    def stop(self) -> None:
        """Studio is closing: send what is left and say goodbye (briefly, best effort)."""
        self._timer.stop()
        client, path = self._client, self._event_log
        if client is None or self.state != "connected":
            return

        def goodbye() -> None:
            with contextlib.suppress(TunehiveError, OSError):
                if path is not None and path.exists():
                    with EventLog(path) as log:
                        flush(log, client)
                client.goodbye()

        thread = threading.Thread(target=goodbye, name="tunehive-goodbye", daemon=True)
        thread.start()
        thread.join(GOODBYE_TIMEOUT)
