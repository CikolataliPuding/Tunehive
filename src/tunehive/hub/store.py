"""The Hub's storage: users with hashed tokens, and the append-only activity log.

SQLite for development and small teams (PostgreSQL comes later). The events table
is append-only, enforced by triggers: rows can't be updated or deleted, even by a
bug in the Hub. Tokens are random and only their SHA-256 hash is stored.
"""

import hashlib
import logging
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Self

from tunehive.protocol.events import (
    AssistantCreated,
    Event,
    ReceivedEvent,
    TrainingProgress,
    TrainingStarted,
    UserOffline,
    UserOnline,
    UserOnlinePayload,
    dump_event,
    parse_event,
)
from tunehive.protocol.hub_api import CreatedUser, CurrentRun, Me, Team, TeamMember
from tunehive.protocol.registry import ROLES, Role

log = logging.getLogger("tunehive.hub")

_TRAINING_TYPES = (
    "'training.started', 'training.progress', 'training.finished', "
    "'training.failed', 'training.cancelled'"
)
"""For SQL (constants, never user input): an IN list can use the (actor, type) index."""

CLIENT_EVENT_TYPES = frozenset(
    {
        "assistant.created",
        "dataset.loaded",
        "dataset.masked",
        "training.started",
        "training.progress",
        "training.finished",
        "training.failed",
        "training.cancelled",
        "evaluation.done",
        "version.created",
        "knowledge.indexed",
        "questions.generated",
    }
)
"""What a client may send: what Studio and the CLI record themselves. The registry
(submitted, approved, published, rolled back) and feedback events are the Hub's own."""

TOKEN_PREFIX = "thub_"
ONLINE_WINDOW = timedelta(seconds=45)
"""A member counts as online if a heartbeat arrived this recently (Studio sends one
every few seconds)."""
STALE_RUN = timedelta(minutes=10)
"""A run of an offline member with no news for this long is no longer shown."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    token_hash   TEXT NOT NULL UNIQUE,
    is_admin     INTEGER NOT NULL DEFAULT 0,
    role         TEXT NOT NULL DEFAULT 'builder',
    disabled     INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    last_seen    TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id     TEXT NOT NULL UNIQUE,
    actor        TEXT NOT NULL,
    type         TEXT NOT NULL,
    assistant_id TEXT,
    run_id       TEXT,
    version_id   TEXT,
    client_time  TEXT NOT NULL,
    received_at  TEXT NOT NULL,
    body         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_actor_type ON events (actor, type, seq);
CREATE INDEX IF NOT EXISTS events_run ON events (run_id, seq);
CREATE INDEX IF NOT EXISTS events_type_assistant ON events (type, assistant_id, seq);
CREATE INDEX IF NOT EXISTS events_actor_seq ON events (actor, seq);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'the activity log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'the activity log is append-only'); END;
"""


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


@dataclass(frozen=True)
class User:
    user_id: str
    display_name: str
    is_admin: bool
    disabled: bool
    last_seen: datetime | None
    role: Role = "builder"

    def me(self) -> Me:
        return Me(
            user_id=self.user_id,
            display_name=self.display_name,
            is_admin=self.is_admin,
            role=self.role,
        )

    def can(self, *roles: Role) -> bool:
        """Admins can do everything; others need one of ``roles``."""
        return self.role == "admin" or self.role in roles


@dataclass(frozen=True)
class AppendResult:
    accepted: int
    duplicates: int
    last_seq: int | None


class HubStore:
    def __init__(self, path: Path | str) -> None:
        """``path`` may be ``":memory:"`` for tests."""
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock, self._conn:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(users)")}
            if "role" not in columns:  # a Hub database from before roles
                self._conn.execute(
                    "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'builder'"
                )
                self._conn.execute("UPDATE users SET role = 'admin' WHERE is_admin = 1")

    # --- users ----------------------------------------------------------------------------

    def create_user(
        self, display_name: str, is_admin: bool = False, role: Role | None = None
    ) -> CreatedUser:
        """A new user; ``role`` defaults to admin for ``is_admin``, else builder."""
        role = role or ("admin" if is_admin else "builder")
        is_admin = role == "admin"
        token = new_token()
        user_id = f"u_{secrets.token_hex(6)}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO users (user_id, display_name, token_hash, is_admin, role, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, display_name, hash_token(token), int(is_admin), role, _iso(_now())),
            )
        return CreatedUser(
            user_id=user_id, display_name=display_name, is_admin=is_admin, role=role, token=token
        )

    def set_role(self, user_id: str, role: Role) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE users SET role = ?, is_admin = ? WHERE user_id = ?",
                (role, int(role == "admin"), user_id),
            )
        return cursor.rowcount == 1

    def user_for_token(self, token: str) -> User | None:
        """The enabled user this token belongs to, or None."""
        if not token.startswith(TOKEN_PREFIX) or len(token) > 200:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, display_name, is_admin, disabled, last_seen, role FROM users "
                "WHERE token_hash = ?",
                (hash_token(token),),
            ).fetchone()
        user = _user(row) if row else None
        return user if user is not None and not user.disabled else None

    def get_user(self, user_id: str) -> User | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, display_name, is_admin, disabled, last_seen, role FROM users "
                "WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return _user(row) if row else None

    def list_users(self) -> list[User]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT user_id, display_name, is_admin, disabled, last_seen, role FROM users "
                "ORDER BY created_at"
            ).fetchall()
        return [_user(row) for row in rows]

    def set_display_name(self, user_id: str, display_name: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET display_name = ? WHERE user_id = ?", (display_name, user_id)
            )

    def set_disabled(self, user_id: str, disabled: bool) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE users SET disabled = ? WHERE user_id = ?", (int(disabled), user_id)
            )
        return cursor.rowcount == 1

    def reset_token(self, user_id: str) -> str | None:
        """A new token for the user; the old one stops working. None if no such user."""
        token = new_token()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE users SET token_hash = ? WHERE user_id = ?", (hash_token(token), user_id)
            )
        return token if cursor.rowcount == 1 else None

    # --- events ---------------------------------------------------------------------------

    def append(self, events: list[Event], actor: str, now: datetime | None = None) -> AppendResult:
        """Store events as sent by ``actor``: the Hub sets ``actor``, whatever the client
        sent, and adds its own receive time and sequence number. Duplicates (same event
        ID) are skipped, so a client can safely send a batch again."""
        received_at = _iso(now or _now())
        accepted = duplicates = 0
        last_seq: int | None = None
        with self._lock, self._conn:
            for event in events:
                stamped = event.model_copy(update={"actor": actor})
                cursor = self._conn.execute(
                    "INSERT OR IGNORE INTO events (event_id, actor, type, assistant_id, run_id, "
                    "version_id, client_time, received_at, body) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(stamped.event_id),
                        actor,
                        stamped.type,
                        stamped.assistant_id,
                        stamped.run_id,
                        stamped.version_id,
                        _iso(stamped.timestamp),
                        received_at,
                        dump_event(stamped),
                    ),
                )
                if cursor.rowcount == 1:
                    accepted += 1
                    last_seq = cursor.lastrowid
                else:
                    duplicates += 1
        return AppendResult(accepted=accepted, duplicates=duplicates, last_seq=last_seq)

    def run_owner(self, run_id: str) -> str | None:
        """Who a run belongs to: the owner of its Hub job, else the first user who sent
        an event for it."""
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT actor FROM jobs WHERE run_id = ?", (run_id,)
                ).fetchone()
            except sqlite3.OperationalError:  # no jobs table (a Hub without remote training)
                row = None
            if row is None:
                row = self._conn.execute(
                    "SELECT actor FROM events WHERE run_id = ? ORDER BY seq LIMIT 1", (run_id,)
                ).fetchone()
        return str(row[0]) if row is not None else None

    def append_from_client(
        self, events: list[Event], actor: str, now: datetime | None = None
    ) -> AppendResult:
        """Events a client sends: only the types a client records itself, and only for
        runs that are the client's own. The Hub emits the registry and feedback events;
        a run's events come from its owner (or the owner's training server, through the
        job). Refused events count as duplicates, so the client's queue moves on."""
        kept: list[Event] = []
        refused = 0
        owners: dict[str, str | None] = {}
        for event in events:
            if event.type not in CLIENT_EVENT_TYPES:
                refused += 1
                continue
            if event.run_id is not None:
                if event.run_id not in owners:
                    owners[event.run_id] = self.run_owner(event.run_id)
                owner = owners[event.run_id]
                if owner is not None and owner != actor:
                    refused += 1
                    continue
                owners[event.run_id] = actor  # the first event makes the run theirs
            kept.append(event)
        result = self.append(kept, actor, now)
        if refused:
            log.warning("refused %d events from %s (type or run not theirs)", refused, actor)
        return AppendResult(
            accepted=result.accepted,
            duplicates=result.duplicates + refused,
            last_seq=result.last_seq,
        )

    def events_after(self, after: int, limit: int) -> list[ReceivedEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, received_at, body FROM events WHERE seq > ? ORDER BY seq LIMIT ?",
                (after, limit),
            ).fetchall()
        return [
            ReceivedEvent(event=parse_event(body), received_at=_parse(received), seq=seq)
            for seq, received, body in rows
        ]

    def latest_events(self, limit: int) -> list[ReceivedEvent]:
        """The newest ``limit`` events, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, received_at, body FROM events ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            ReceivedEvent(event=parse_event(body), received_at=_parse(received), seq=seq)
            for seq, received, body in reversed(rows)
        ]

    def events_for_run(self, run_id: str, after: int, limit: int) -> list[ReceivedEvent]:
        """A run's events from its owner only (events others sent for it are ignored)."""
        owner = self.run_owner(run_id)
        if owner is None:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, received_at, body FROM events WHERE run_id = ? AND actor = ? "
                "AND seq > ? ORDER BY seq LIMIT ?",
                (run_id, owner, after, limit),
            ).fetchall()
        return [
            ReceivedEvent(event=parse_event(body), received_at=_parse(received), seq=seq)
            for seq, received, body in rows
        ]

    # --- presence and the team panel ------------------------------------------------------

    def heartbeat(self, user: User, now: datetime | None = None) -> None:
        """Mark the user as seen; log ``user.online`` if they were offline."""
        now = now or _now()
        was_online = user.last_seen is not None and now - user.last_seen <= ONLINE_WINDOW
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET last_seen = ? WHERE user_id = ?", (_iso(now), user.user_id)
            )
        if not was_online:
            online = UserOnline(
                actor=user.user_id,
                timestamp=now,
                payload=UserOnlinePayload(display_name=user.display_name),
            )
            self.append([online], user.user_id, now)

    def goodbye(self, user: User, now: datetime | None = None) -> None:
        """The client is closing: the user is offline now, not in 45 seconds."""
        now = now or _now()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET last_seen = NULL WHERE user_id = ?", (user.user_id,)
            )
        self.append([UserOffline(actor=user.user_id, timestamp=now)], user.user_id, now)

    def team(self, now: datetime | None = None) -> Team:
        now = now or _now()
        members: list[TeamMember] = []
        for user in self.list_users():
            if user.disabled:
                continue
            online = user.last_seen is not None and now - user.last_seen <= ONLINE_WINDOW
            current = self._current_run(user.user_id)
            if current is not None and not online and now - current.updated_at > STALE_RUN:
                current = None
            members.append(
                TeamMember(
                    user_id=user.user_id,
                    display_name=user.display_name,
                    online=online,
                    last_seen=user.last_seen,
                    current_run=current,
                )
            )
        members.sort(key=lambda m: (not m.online, m.display_name.casefold()))
        return Team(members=members, server_time=now)

    def _current_run(self, user_id: str) -> CurrentRun | None:
        """The user's run in progress: their newest training event, if it is not an end.

        Called for every member on every heartbeat, so it reads three rows, never a
        whole run: the newest training event, the run's start and its newest progress."""
        with self._lock:
            row = self._conn.execute(
                "SELECT run_id, type, body, received_at FROM events "
                f"WHERE actor = ? AND type IN ({_TRAINING_TYPES}) ORDER BY seq DESC LIMIT 1",
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            run_id, newest_type, newest_body, received = row
            if newest_type not in ("training.started", "training.progress"):
                return None
            newest = parse_event(newest_body)
            first = self._conn.execute(
                "SELECT body FROM events WHERE run_id = ? AND actor = ? "
                "AND type = 'training.started' ORDER BY seq LIMIT 1",
                (run_id, user_id),
            ).fetchone()
            events = [parse_event(first[0])] if first is not None else []
            events.append(newest)
            assistant_id = newest.assistant_id or ""
            created = self._conn.execute(
                "SELECT body FROM events WHERE type = 'assistant.created' AND assistant_id = ? "
                "ORDER BY seq DESC LIMIT 1",
                (assistant_id,),
            ).fetchone()
        name = None
        if created is not None:
            event = parse_event(created[0])
            if isinstance(event, AssistantCreated):
                name = event.payload.name
        started = next((e for e in events if isinstance(e, TrainingStarted)), None)
        progress = next((e for e in reversed(events) if isinstance(e, TrainingProgress)), None)
        return CurrentRun(
            assistant_id=assistant_id,
            assistant_name=name,
            run_id=run_id,
            state="running" if progress is not None else "preparing",
            base_model_id=started.payload.base_model_id if started else None,
            step=progress.payload.step if progress else None,
            total_steps=(
                progress.payload.total_steps
                if progress
                else started.payload.total_steps
                if started
                else None
            ),
            loss=progress.payload.loss if progress else None,
            eta_seconds=progress.payload.eta_seconds if progress else None,
            updated_at=_parse(received),
        )

    # --- lifecycle ------------------------------------------------------------------------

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


def _user(row: tuple[str, str, int, int, str | None, str]) -> User:
    user_id, display_name, is_admin, disabled, last_seen, role = row
    return User(
        user_id=user_id,
        display_name=display_name,
        is_admin=bool(is_admin),
        disabled=bool(disabled),
        last_seen=_parse(last_seen) if last_seen else None,
        role=next((r for r in ROLES if r == role), "member"),
    )


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value)
