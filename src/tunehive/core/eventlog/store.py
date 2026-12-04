"""Local append-only event log in SQLite.

Every event Studio or the CLI sees is stored here first. Events not yet sent to the
Hub are marked unsynced, so they can be flushed when the Hub becomes reachable.
"""

import sqlite3
import threading
from pathlib import Path
from types import TracebackType
from typing import Self

from tunehive.protocol.events import Event, dump_event, parse_event

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id   TEXT NOT NULL UNIQUE,
    type       TEXT NOT NULL,
    run_id     TEXT,
    timestamp  TEXT NOT NULL,
    body       TEXT NOT NULL,
    synced     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS events_run_id ON events (run_id);
CREATE INDEX IF NOT EXISTS events_unsynced ON events (synced) WHERE synced = 0;
"""


class EventLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # With WAL, NORMAL is still crash-safe for the database; it only skips a disk
            # sync per commit (about 1 ms per event otherwise).
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)

    def append(self, event: Event, synced: bool = False) -> bool:
        """Store an event. Returns False if an event with the same ID already exists.

        ``synced``: the event came from the Hub, so it is not sent back there."""
        return self.append_many([event], synced)[0]

    def append_many(self, events: list[Event], synced: bool = False) -> list[bool]:
        """Store events in one transaction; for each, whether it was new."""
        added: list[bool] = []
        with self._lock, self._conn:
            for event in events:
                cursor = self._conn.execute(
                    "INSERT OR IGNORE INTO events (event_id, type, run_id, timestamp, body, "
                    "synced) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        str(event.event_id),
                        event.type,
                        event.run_id,
                        event.timestamp.isoformat(),
                        dump_event(event),
                        int(synced),
                    ),
                )
                added.append(cursor.rowcount == 1)
        return added

    def record(self, event: Event) -> None:
        """``append`` as an event sink: stores the event, ignores duplicates."""
        self.append(event)

    def events(self, run_id: str | None = None) -> list[Event]:
        """All stored events in the order they were stored, optionally for one run."""
        query = "SELECT body FROM events"
        params: tuple[str, ...] = ()
        if run_id is not None:
            query += " WHERE run_id = ?"
            params = (run_id,)
        with self._lock:
            rows = self._conn.execute(query + " ORDER BY seq", params).fetchall()
        return [parse_event(body) for (body,) in rows]

    def latest(self, limit: int, exclude_types: frozenset[str] = frozenset()) -> list[Event]:
        """The newest ``limit`` events, newest first, without ``exclude_types``: the
        activity list reads a dozen rows, not the whole log."""
        query = "SELECT body FROM events"
        params: list[str | int] = []
        if exclude_types:
            query += " WHERE type NOT IN (" + ", ".join("?" * len(exclude_types)) + ")"
            params += sorted(exclude_types)
        with self._lock:
            rows = self._conn.execute(
                query + " ORDER BY seq DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [parse_event(body) for (body,) in rows]

    def run_outline(self, run_id: str) -> list[Event]:
        """A run's events without its progress, plus its newest progress event, in order:
        enough to summarize a run without reading thousands of progress events."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, body FROM events WHERE run_id = ? AND type != 'training.progress' "
                "UNION ALL SELECT * FROM (SELECT seq, body FROM events WHERE run_id = ? "
                "AND type = 'training.progress' ORDER BY seq DESC LIMIT 1) ORDER BY seq",
                (run_id, run_id),
            ).fetchall()
        return [parse_event(body) for _seq, body in rows]

    def unsynced(self, limit: int = 500) -> list[tuple[int, Event]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, body FROM events WHERE synced = 0 ORDER BY seq LIMIT ?", (limit,)
            ).fetchall()
        return [(seq, parse_event(body)) for seq, body in rows]

    def mark_synced(self, seqs: list[int]) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE events SET synced = 1 WHERE seq = ?", [(s,) for s in seqs]
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
