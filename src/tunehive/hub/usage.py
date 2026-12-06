"""Who keeps how many bytes on the Hub: one row per stored file, with its owner.

A file counts against the user who uploaded it (a dataset, a version package) or whose
job produced it (a training result). A dataset is content-addressed and stored once,
so it counts for whoever uploaded it first. Paths are relative to the files folder.

A Hub database from before this table gets it filled once from what the registry and
the jobs already record (packages and results with their sizes); datasets stored
before then have no known owner and count for nobody.
"""

from dataclasses import dataclass
from datetime import datetime

from tunehive.hub.files import DATASETS, RESULTS, VERSIONS
from tunehive.hub.jobs import JobStore
from tunehive.hub.registry import RegistryStore
from tunehive.hub.store import HubStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stored_files (
    path      TEXT PRIMARY KEY,
    user_id   TEXT NOT NULL,
    kind      TEXT NOT NULL,
    bytes     INTEGER NOT NULL,
    stored_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS stored_files_user ON stored_files (user_id);
"""


@dataclass(frozen=True)
class UserUsage:
    user_id: str
    display_name: str
    stored_bytes: int
    files: int


def dataset_key(sha256: str, suffix: str) -> str:
    return f"{DATASETS}/{sha256}{suffix}"


def result_key(job_id: str) -> str:
    return f"{RESULTS}/{job_id}.zip"


def package_key(assistant_id: str, version_id: str) -> str:
    return f"{VERSIONS}/{assistant_id}/{version_id}.zip"


class UsageStore:
    def __init__(self, store: HubStore) -> None:
        # The registry and jobs tables must exist for the one-time fill below.
        JobStore(store)
        RegistryStore(store)
        self._conn = store._conn
        self._lock = store._lock
        with self._lock, self._conn:
            existed = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'stored_files'"
            ).fetchone()
            self._conn.executescript(_SCHEMA)
            if not existed:
                self._fill_from_records()

    def _fill_from_records(self) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO stored_files (path, user_id, kind, bytes, stored_at) "
            "SELECT ? || assistant_id || '/' || version_id || '.zip', "
            "submitted_by, 'package', package_bytes, submitted_at FROM registry_versions",
            (f"{VERSIONS}/",),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO stored_files (path, user_id, kind, bytes, stored_at) "
            "SELECT ? || job_id || '.zip', actor, 'result', result_bytes, "
            "COALESCE(ended_at, created_at) FROM jobs WHERE result_bytes IS NOT NULL",
            (f"{RESULTS}/",),
        )

    def used(self, user_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(bytes), 0) FROM stored_files WHERE user_id = ?", (user_id,)
            ).fetchone()
        return int(row[0])

    def size_of(self, path: str) -> int:
        """Bytes recorded for the file at ``path`` (0 if none): replacing it frees them."""
        with self._lock:
            row = self._conn.execute(
                "SELECT bytes FROM stored_files WHERE path = ?", (path,)
            ).fetchone()
        return int(row[0]) if row else 0

    def record(self, path: str, user_id: str, kind: str, size: int, now: datetime) -> None:
        """Count a stored file for ``user_id``; a file stored again replaces its row."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO stored_files (path, user_id, kind, bytes, stored_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (path, user_id, kind, size, now.isoformat()),
            )

    def by_user(self) -> list[UserUsage]:
        """Every user's stored bytes, the largest first (users with none included)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT u.user_id, u.display_name, COALESCE(SUM(f.bytes), 0), COUNT(f.path) "
                "FROM users u LEFT JOIN stored_files f ON f.user_id = u.user_id "
                "GROUP BY u.user_id, u.display_name ORDER BY 3 DESC, u.user_id"
            ).fetchall()
        return [UserUsage(str(r[0]), str(r[1]), int(r[2]), int(r[3])) for r in rows]
