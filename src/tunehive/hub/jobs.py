"""Workers and the training job queue, stored next to users and events.

A job is queued by a user, claimed by one worker, and ends finished, failed or
cancelled. Training events of a job are stored in the normal activity log with the
submitting user as actor, so the team panel, the audit trail and Studio see remote
runs exactly like local ones. When a worker goes silent in the middle of a job, the
Hub ends the job as failed and logs ``training.failed`` on its behalf.
"""

import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta

from tunehive.hub.store import HubStore, _iso, _now, _parse, hash_token, new_token
from tunehive.protocol.events import (
    Event,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFailed,
    TrainingFailedPayload,
    TrainingProgress,
)
from tunehive.protocol.jobs import (
    TERMINAL_STATES,
    ClaimedJob,
    CreatedWorker,
    JobInfo,
    JobProgress,
    JobRequest,
    JobUpdate,
    RemoteTraining,
    WorkerHardware,
    WorkerHello,
    WorkerInfo,
)

WORKER_TOKEN_PREFIX = "thub_w_"
WORKER_ONLINE = timedelta(seconds=45)
WORKER_LOST = timedelta(minutes=3)
"""A running job whose worker has not been heard from for this long has failed."""
JOB_EVENT_TYPES = frozenset(
    {
        "dataset.loaded",
        "evaluation.done",  # validation passes during training
        "training.started",
        "training.progress",
        "training.finished",
        "training.failed",
        "training.cancelled",
    }
)
_TERMINAL_EVENTS = frozenset({"training.finished", "training.failed", "training.cancelled"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    worker_id      TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    token_hash     TEXT NOT NULL UNIQUE,
    disabled       INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    last_seen      TEXT,
    hardware       TEXT,
    running_job_id TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id           TEXT PRIMARY KEY,
    actor            TEXT NOT NULL,
    assistant_id     TEXT NOT NULL,
    run_id           TEXT NOT NULL UNIQUE,
    target_worker    TEXT,
    worker_id        TEXT,
    state            TEXT NOT NULL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    error_code       TEXT,
    training         TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    started_at       TEXT,
    ended_at         TEXT,
    progress         TEXT,
    terminal_event   INTEGER NOT NULL DEFAULT 0,
    result_sha256    TEXT,
    result_bytes     INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state, created_at);
"""

_JOB_COLUMNS = (
    "job_id, actor, assistant_id, run_id, worker_id, state, cancel_requested, error_code, "
    "created_at, started_at, ended_at, progress, result_sha256, result_bytes"
)


@dataclass(frozen=True)
class Worker:
    worker_id: str
    name: str
    disabled: bool
    last_seen: datetime | None
    hardware: WorkerHardware | None
    running_job_id: str | None


class JobError(Exception):
    """A request that doesn't fit the job's state; the API answers 409."""


class JobStore:
    def __init__(self, store: HubStore) -> None:
        self.store = store
        self._conn = store._conn
        self._lock = store._lock
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # --- workers --------------------------------------------------------------------------

    def create_worker(self, name: str) -> CreatedWorker:
        token = WORKER_TOKEN_PREFIX + new_token().removeprefix("thub_")
        worker_id = f"w_{secrets.token_hex(6)}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO workers (worker_id, name, token_hash, created_at) VALUES (?, ?, ?, ?)",
                (worker_id, name, hash_token(token), _iso(_now())),
            )
        return CreatedWorker(worker_id=worker_id, name=name, token=token)

    def worker_for_token(self, token: str) -> Worker | None:
        if not token.startswith(WORKER_TOKEN_PREFIX) or len(token) > 200:
            return None
        worker = self._worker_where("token_hash = ?", hash_token(token))
        return worker if worker is not None and not worker.disabled else None

    def get_worker(self, worker_id: str) -> Worker | None:
        return self._worker_where("worker_id = ?", worker_id)

    def list_workers(self) -> list[Worker]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT worker_id, name, disabled, last_seen, hardware, running_job_id "
                "FROM workers ORDER BY created_at"
            ).fetchall()
        return [_worker(row) for row in rows]

    def set_worker_disabled(self, worker_id: str, disabled: bool) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE workers SET disabled = ? WHERE worker_id = ?", (int(disabled), worker_id)
            )
        return cursor.rowcount == 1

    def reset_worker_token(self, worker_id: str) -> str | None:
        token = WORKER_TOKEN_PREFIX + new_token().removeprefix("thub_")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE workers SET token_hash = ? WHERE worker_id = ?",
                (hash_token(token), worker_id),
            )
        return token if cursor.rowcount == 1 else None

    def worker_heartbeat(self, worker: Worker, hello: WorkerHello, now: datetime) -> list[str]:
        """Record that the worker is alive; returns its jobs that should be cancelled."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE workers SET last_seen = ?, hardware = ?, running_job_id = ? "
                "WHERE worker_id = ?",
                (
                    _iso(now),
                    hello.hardware.model_dump_json(),
                    hello.running_job_id,
                    worker.worker_id,
                ),
            )
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE worker_id = ? AND state = 'running' "
                "AND cancel_requested = 1",
                (worker.worker_id,),
            ).fetchall()
            stop = [job_id for (job_id,) in rows]
            if hello.running_job_id is not None and hello.running_job_id not in stop:
                # A job the Hub already ended (for example as lost while the server
                # slept) or that isn't this worker's: the worker should stop it.
                row = self._conn.execute(
                    "SELECT state, worker_id FROM jobs WHERE job_id = ?", (hello.running_job_id,)
                ).fetchone()
                if row is None or row[0] in TERMINAL_STATES or row[1] != worker.worker_id:
                    stop.append(hello.running_job_id)
        return stop

    def worker_infos(self, now: datetime) -> list[WorkerInfo]:
        self.expire_lost(now)
        infos: list[WorkerInfo] = []
        for worker in self.list_workers():
            if worker.disabled:
                continue
            with self._lock:
                (queued,) = self._conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE state = 'queued' "
                    "AND (target_worker IS NULL OR target_worker = ?)",
                    (worker.worker_id,),
                ).fetchone()
            online = worker.last_seen is not None and now - worker.last_seen <= WORKER_ONLINE
            infos.append(
                WorkerInfo(
                    worker_id=worker.worker_id,
                    name=worker.name,
                    online=online,
                    last_seen=worker.last_seen,
                    hardware=worker.hardware,
                    running_job_id=worker.running_job_id if online else None,
                    queued_jobs=queued,
                )
            )
        return infos

    # --- jobs -----------------------------------------------------------------------------

    def create_job(self, actor: str, request: JobRequest, now: datetime) -> JobInfo:
        if request.worker_id is not None and self.get_worker(request.worker_id) is None:
            raise KeyError(request.worker_id)
        job_id = f"j_{secrets.token_hex(8)}"
        with self._lock, self._conn:
            exists = self._conn.execute(
                "SELECT 1 FROM jobs WHERE run_id = ?", (request.run_id,)
            ).fetchone()
            if exists:
                raise JobError("run already submitted")
            self._conn.execute(
                "INSERT INTO jobs (job_id, actor, assistant_id, run_id, target_worker, state, "
                "training, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)",
                (
                    job_id,
                    actor,
                    request.assistant_id,
                    request.run_id,
                    request.worker_id,
                    request.training.model_dump_json(),
                    _iso(now),
                ),
            )
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> JobInfo | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._job(row) if row else None

    def job_for_run(self, run_id: str) -> JobInfo | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_JOB_COLUMNS} FROM jobs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return self._job(row) if row else None

    def list_jobs(self, actor: str | None, limit: int = 50) -> list[JobInfo]:
        query = f"SELECT {_JOB_COLUMNS} FROM jobs"
        params: tuple[object, ...] = ()
        if actor is not None:
            query += " WHERE actor = ?"
            params = (actor,)
        query += " ORDER BY created_at DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(query, (*params, limit)).fetchall()
        return [self._job(row) for row in rows]

    def training(self, job_id: str) -> RemoteTraining:
        with self._lock:
            (body,) = self._conn.execute(
                "SELECT training FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return RemoteTraining.model_validate_json(body)

    def claim(self, worker: Worker, now: datetime) -> ClaimedJob | None:
        """Give the worker the oldest job queued for it (or for any worker)."""
        with self._lock, self._conn:
            busy = self._conn.execute(
                "SELECT 1 FROM jobs WHERE worker_id = ? AND state = 'running'",
                (worker.worker_id,),
            ).fetchone()
            if busy:
                return None
            row = self._conn.execute(
                "SELECT job_id FROM jobs WHERE state = 'queued' "
                "AND (target_worker IS NULL OR target_worker = ?) ORDER BY created_at LIMIT 1",
                (worker.worker_id,),
            ).fetchone()
            if row is None:
                return None
            (job_id,) = row
            self._conn.execute(
                "UPDATE jobs SET state = 'running', worker_id = ?, started_at = ? "
                "WHERE job_id = ? AND state = 'queued'",
                (worker.worker_id, _iso(now), job_id),
            )
            self._conn.execute(
                "UPDATE workers SET running_job_id = ?, last_seen = ? WHERE worker_id = ?",
                (job_id, _iso(now), worker.worker_id),
            )
        job = self.get_job(job_id)
        assert job is not None
        return ClaimedJob(job=job, training=self.training(job_id))

    def record_events(self, job: JobInfo, events: list[Event], now: datetime) -> int:
        """Store a worker's training events for ``job``; returns how many were new.

        Only training events of this job's run are accepted, and they are stored with
        the submitting user as actor: a worker can't speak for anyone else. Events for
        a job that has already ended are refused (``JobError``).
        """
        if job.state in TERMINAL_STATES:
            raise JobError("job already ended")
        for event in events:
            if (
                event.type not in JOB_EVENT_TYPES
                or event.run_id != job.run_id
                or event.assistant_id != job.assistant_id
            ):
                raise ValueError("event does not belong to this job")
        result = self.store.append(events, job.actor, now)
        progress = next((e for e in reversed(events) if isinstance(e, TrainingProgress)), None)
        terminal = any(e.type in _TERMINAL_EVENTS for e in events)
        with self._lock, self._conn:
            if progress is not None:
                p = progress.payload
                self._conn.execute(
                    "UPDATE jobs SET progress = ? WHERE job_id = ?",
                    (
                        JobProgress(
                            step=p.step,
                            total_steps=p.total_steps,
                            loss=p.loss,
                            eta_seconds=p.eta_seconds,
                        ).model_dump_json(),
                        job.job_id,
                    ),
                )
            if terminal:
                self._conn.execute(
                    "UPDATE jobs SET terminal_event = 1 WHERE job_id = ?", (job.job_id,)
                )
        return result.accepted

    def update(self, worker: Worker, job: JobInfo, update: JobUpdate, now: datetime) -> JobInfo:
        if job.state in TERMINAL_STATES:
            raise JobError("job already ended")
        with self._lock, self._conn:
            if update.state == "running":
                pass  # claiming already made it running
            else:
                self._conn.execute(
                    "UPDATE jobs SET state = ?, error_code = ?, ended_at = ? WHERE job_id = ?",
                    (update.state, update.error_code, _iso(now), job.job_id),
                )
                self._conn.execute(
                    "UPDATE workers SET running_job_id = NULL WHERE worker_id = ?",
                    (worker.worker_id,),
                )
        if update.state in ("failed", "cancelled"):
            self._end_run_if_open(job.job_id, update.state, update.error_code, now)
        updated = self.get_job(job.job_id)
        assert updated is not None
        return updated

    def set_result(self, job_id: str, sha256: str, size: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET result_sha256 = ?, result_bytes = ? WHERE job_id = ?",
                (sha256, size, job_id),
            )

    def request_cancel(self, job: JobInfo, now: datetime) -> JobInfo:
        """A queued job ends at once; a running one is told to stop at its next step."""
        if job.state in TERMINAL_STATES:
            return job
        if job.state == "queued":
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE jobs SET state = 'cancelled', cancel_requested = 1, ended_at = ? "
                    "WHERE job_id = ? AND state = 'queued'",
                    (_iso(now), job.job_id),
                )
            self._end_run_if_open(job.job_id, "cancelled", None, now)
        else:
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE jobs SET cancel_requested = 1 WHERE job_id = ?", (job.job_id,)
                )
        updated = self.get_job(job.job_id)
        assert updated is not None
        return updated

    def expire_lost(self, now: datetime) -> None:
        """Fail running jobs whose worker has been silent for ``WORKER_LOST``."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT j.job_id, w.last_seen FROM jobs j JOIN workers w "
                "ON j.worker_id = w.worker_id WHERE j.state = 'running'"
            ).fetchall()
        for job_id, last_seen in rows:
            if last_seen is None or now - _parse(last_seen) > WORKER_LOST:
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE jobs SET state = 'failed', error_code = 'job.worker_lost', "
                        "ended_at = ? WHERE job_id = ? AND state = 'running'",
                        (_iso(now), job_id),
                    )
                self._end_run_if_open(job_id, "failed", "job.worker_lost", now)

    def _end_run_if_open(
        self, job_id: str, state: str, error_code: str | None, now: datetime
    ) -> None:
        """Log the run's terminal event for the worker if it never sent one."""
        with self._lock:
            row = self._conn.execute(
                "SELECT actor, assistant_id, run_id, terminal_event, progress FROM jobs "
                "WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        actor, assistant_id, run_id, terminal, progress = row
        if terminal:
            return
        step = JobProgress.model_validate_json(progress).step if progress else 0
        ids = {"actor": actor, "assistant_id": assistant_id, "run_id": run_id, "timestamp": now}
        event: Event = (
            TrainingCancelled(**ids, payload=TrainingCancelledPayload(step=step))
            if state == "cancelled"
            else TrainingFailed(
                **ids,
                payload=TrainingFailedPayload(
                    error_code=error_code or "training.process_crashed", step=step
                ),
            )
        )
        self.store.append([event], actor, now)
        with self._lock, self._conn:
            self._conn.execute("UPDATE jobs SET terminal_event = 1 WHERE job_id = ?", (job_id,))

    # --- helpers --------------------------------------------------------------------------

    def _worker_where(self, clause: str, value: str) -> Worker | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT worker_id, name, disabled, last_seen, hardware, running_job_id "
                f"FROM workers WHERE {clause}",
                (value,),
            ).fetchone()
        return _worker(row) if row else None

    def _job(self, row: tuple[object, ...]) -> JobInfo:
        (
            job_id,
            actor,
            assistant_id,
            run_id,
            worker_id,
            state,
            cancel_requested,
            error_code,
            created_at,
            started_at,
            ended_at,
            progress,
            result_sha256,
            result_bytes,
        ) = row
        worker = self.get_worker(str(worker_id)) if worker_id else None
        return JobInfo.model_validate(
            {
                "job_id": job_id,
                "actor": actor,
                "assistant_id": assistant_id,
                "run_id": run_id,
                "worker_id": worker_id,
                "worker_name": worker.name if worker else None,
                "state": state,
                "cancel_requested": bool(cancel_requested),
                "error_code": error_code,
                "created_at": created_at,
                "started_at": started_at,
                "ended_at": ended_at,
                "progress": json.loads(str(progress)) if progress else None,
                "result_sha256": result_sha256,
                "result_bytes": result_bytes,
            }
        )


def _worker(row: tuple[str, str, int, str | None, str | None, str | None]) -> Worker:
    worker_id, name, disabled, last_seen, hardware, running_job_id = row
    return Worker(
        worker_id=worker_id,
        name=name,
        disabled=bool(disabled),
        last_seen=_parse(last_seen) if last_seen else None,
        hardware=WorkerHardware.model_validate_json(hardware) if hardware else None,
        running_job_id=running_job_id,
    )
