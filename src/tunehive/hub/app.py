"""The Hub's HTTP API: events in, the activity log and the team panel out, and the
queue of remote training jobs that workers take.

Every request except ``/health`` needs ``Authorization: Bearer <token>``. The Hub
takes the user from the token and ignores the ``actor`` a client sends. Errors are
``{"key", "message"}`` bodies with a translatable message key; they never echo the
request back. The interactive API docs are off: fewer surfaces to review.
"""

import logging
import re
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as Path_
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from tunehive.core.errors import TunehiveError, render_message
from tunehive.hub.files import FileStore, UploadMismatchError, UploadTooLargeError
from tunehive.hub.jobs import JobError, JobStore, Worker
from tunehive.hub.limits import HubLimits, RateLimiter, RouteGroup
from tunehive.hub.registry import RegistryError, RegistryStore, check_package, read_report
from tunehive.hub.serving import Answerer, ChatStore
from tunehive.hub.store import HubStore, User
from tunehive.hub.usage import UsageStore, dataset_key, package_key, result_key
from tunehive.protocol.events import SCHEMA_VERSION
from tunehive.protocol.hub_api import (
    API_PREFIX,
    MAX_REQUEST_BYTES,
    BatchResult,
    CreatedUser,
    ErrorBody,
    EventBatch,
    EventPage,
    Health,
    Heartbeat,
    Me,
    NewUser,
    Team,
    UpdateMe,
)
from tunehive.protocol.jobs import (
    MAX_UPLOAD_BYTES,
    SHA256_HEADER,
    SUFFIX_HEADER,
    ClaimedJob,
    CreatedWorker,
    DatasetStatus,
    JobInfo,
    JobList,
    JobRequest,
    JobUpdate,
    NewWorker,
    WorkerHello,
    WorkerInfo,
    WorkerTick,
)
from tunehive.protocol.registry import (
    Registry,
    RegistryAssistant,
    RegistryVersion,
    Review,
    RoleChange,
    Rollback,
)
from tunehive.protocol.serving import (
    ChatRequest,
    ChatResponse,
    Choice,
    ChoiceMessage,
    Feedback,
    FeedbackList,
    GenerateRequest,
    ModelCard,
    ModelList,
    TunehiveInfo,
    Usage,
)

log = logging.getLogger("tunehive.hub")

Clock = Callable[[], datetime]
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HubError(Exception):
    def __init__(self, status: int, key: str, retry_after: int | None = None) -> None:
        super().__init__(key)
        self.status = status
        self.key = key
        self.retry_after = retry_after


def _error(status: int, key: str, retry_after: int | None = None) -> JSONResponse:
    body = ErrorBody(key=key, message=render_message(key))
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


TOO_LARGE = "hub.request_too_large"
OVER_QUOTA = "hub.quota_exceeded"
UPLOAD_PATHS = (
    f"{API_PREFIX}/datasets/",
    f"{API_PREFIX}/worker/jobs/",
    f"{API_PREFIX}/registry/",
)
"""Routes that take file uploads (raw ``PUT`` bodies); they get the larger upload limit."""
_SHA256 = r"^[0-9a-f]{64}$"
_ID = r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$"
"""IDs in URL paths that become file names: no colon, which Windows reads as a drive."""
CHAT_DIR = Path(__file__).parent / "chat"
LOGO_FILE = Path(__file__).parent.parent / "assets" / "logo.svg"
CHAT_HEADERS = {
    # Only this server's own files: no inline scripts, no other origins, no framing.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
PANEL_DIR = Path(__file__).parent / "panel"
PANEL_HEADERS = {
    **CHAT_HEADERS,
    # Chat's policy, plus the app manifest and the service worker that keeps the files.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; manifest-src 'self'; worker-src 'self'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'self'"
    ),
}
MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webmanifest": "application/manifest+json",
}
"""Media types of the static pages' files, by suffix."""
PANEL_INDEX = "index.html"
PANEL_FILES = (
    PANEL_INDEX,
    "app.js",
    "app.css",
    "sw.js",
    "manifest.webmanifest",
    "icon-192.png",
    "icon-512.png",
    "apple-touch-icon.png",
)
"""The files in PANEL_DIR, each served at /panel/<name> (the index at /panel/). The logo
comes from the assets."""
_PANEL_ORIGIN = re.compile(
    r"^(https://[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*"
    r"|http://(localhost|127\.0\.0\.1))(:[0-9]{1,5})?$"
)


def check_panel_origin(origin: str) -> str:
    """An origin allowed to host Tunehive Panel elsewhere (e.g. ``https://panel.example.com``).

    Only exact ``https`` origins (plain ``http`` only on this computer): no wildcards, paths
    or credentials. Raises ``ValueError`` otherwise.
    """
    if not _PANEL_ORIGIN.fullmatch(origin):
        raise ValueError(f"not an https origin: {origin!r}")
    return origin


class BodyLimit:
    """Refuse request bodies over ``limit`` bytes, also when no Content-Length is sent.

    File uploads (``PUT`` under :data:`UPLOAD_PATHS`) get ``upload_limit`` instead.
    """

    def __init__(self, app: ASGIApp, limit: int, upload_limit: int = MAX_UPLOAD_BYTES) -> None:
        self.app = app
        self.default_limit = limit
        self.upload_limit = upload_limit

    def _limit(self, scope: Scope) -> int:
        upload = scope.get("method") == "PUT" and str(scope.get("path", "")).startswith(
            UPLOAD_PATHS
        )
        return self.upload_limit if upload else self.default_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit(scope)
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > limit):
            await _error(413, TOO_LARGE)(scope, receive, send)
            return
        exchange = _LimitedExchange(scope, receive, send, limit)
        try:
            await self.app(scope, exchange.receive, exchange.send)
        except HubError as exc:
            if not exchange.answered:
                await _error(exc.status, exc.key)(scope, receive, send)


class _LimitedExchange:
    """One request under :class:`BodyLimit`: counts the body as it arrives and, once it
    is too large, answers 413 whatever the app says (FastAPI turns an error while reading
    a JSON body into its own 400)."""

    def __init__(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        self._scope = scope
        self._receive = receive
        self._send = send
        self._limit = limit
        self._seen = 0
        self.too_large = False
        self.answered = False

    async def receive(self) -> Message:
        message = await self._receive()
        if message["type"] == "http.request":
            self._seen += len(message.get("body", b""))
            if self._seen > self._limit:
                self.too_large = True
                raise HubError(413, TOO_LARGE)
        return message

    async def send(self, message: Message) -> None:
        if not self.too_large:
            await self._send(message)
        elif not self.answered:
            self.answered = True
            await _error(413, TOO_LARGE)(self._scope, self._receive, self._send)


def _static_file(
    body: bytes, media_type: str, headers: dict[str, str] = CHAT_HEADERS
) -> Callable[[], Response]:
    """An endpoint that always returns the same file, with locked-down headers."""

    def serve() -> Response:
        return Response(body, media_type=media_type, headers=headers)

    return serve


def create_app(
    store: HubStore,
    clock: Clock | None = None,
    files: FileStore | None = None,
    upload_limit: int = MAX_UPLOAD_BYTES,
    serving: Answerer | None = None,
    panel_origins: Sequence[str] = (),
    limits: HubLimits | None = None,
    rate_clock: Callable[[], float] | None = None,
) -> FastAPI:
    """``files`` holds uploaded datasets, results and version packages; without it,
    remote training and the registry are off. ``serving`` answers with published
    versions (the OpenAI-compatible API and Tunehive Chat); without it, that is off.
    ``panel_origins`` are other sites allowed to call the API from a browser (Tunehive
    Panel hosted elsewhere); the Hub's own ``/panel/`` needs none. ``limits`` are the
    request rates and the storage quota per user (defaults: :class:`HubLimits`)."""
    origins = [check_panel_origin(origin) for origin in panel_origins]
    now: Clock = clock or (lambda: datetime.now(UTC))
    jobs = JobStore(store)
    registry = RegistryStore(store)
    chats = ChatStore(store)
    usage = UsageStore(store)
    limits = limits or HubLimits()
    limiter = RateLimiter(limits, rate_clock) if rate_clock else RateLimiter(limits)
    app = FastAPI(title="Tunehive Hub", docs_url=None, redoc_url=None, openapi_url=None)
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(HubError)
    async def _hub_error(_request: Request, exc: HubError) -> JSONResponse:
        return _error(exc.status, exc.key, exc.retry_after)

    @app.exception_handler(RegistryError)
    async def _registry_error(_request: Request, exc: RegistryError) -> JSONResponse:
        return _error(exc.status, exc.key)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error(422, "hub.invalid_request")

    @app.exception_handler(HTTPException)
    async def _http(_request: Request, exc: HTTPException) -> JSONResponse:
        keys = {401: "hub.unauthorized", 403: "hub.forbidden", 404: "hub.not_found"}
        return _error(exc.status_code, keys.get(exc.status_code, "hub.invalid_request"))

    def current_user(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> User:
        user = store.user_for_token(credentials.credentials) if credentials else None
        if user is None:
            raise HubError(401, "hub.unauthorized")
        return user

    def admin(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.is_admin:
            raise HubError(403, "hub.forbidden")
        return user

    def current_worker(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Worker:
        worker = jobs.worker_for_token(credentials.credentials) if credentials else None
        if worker is None:
            raise HubError(401, "hub.unauthorized")
        return worker

    def file_store() -> FileStore:
        if files is None:
            raise HubError(404, "hub.not_found")
        return files

    def builder(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.can("builder", "reviewer"):
            raise HubError(403, "hub.role_required")
        return user

    def reviewer(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.can("reviewer"):
            raise HubError(403, "hub.role_required")
        return user

    refused: set[tuple[str, RouteGroup]] = set()
    """Who is being turned away now: logged once, not for every refused request."""

    def take(principal: str, group: RouteGroup) -> None:
        wait = limiter.take(principal, group)
        if wait is None:
            refused.discard((principal, group))
            return
        if (principal, group) not in refused:
            refused.add((principal, group))
            log.warning("rate limit: %s has to wait (%s)", principal, group)
        raise HubError(429, "hub.rate_limited", retry_after=wait)

    def user_rate(group: RouteGroup) -> Any:
        """A dependency: the user's bucket for ``group`` must have room."""

        def check(user: Annotated[User, Depends(current_user)]) -> None:
            take(user.user_id, group)

        return Depends(check)

    def worker_rate(group: RouteGroup) -> Any:
        """A dependency: the worker's bucket for ``group`` must have room."""

        def check(worker: Annotated[Worker, Depends(current_worker)]) -> None:
            take(worker.worker_id, group)

        return Depends(check)

    CurrentUser = Annotated[User, Depends(current_user)]  # noqa: N806 (a type alias)
    Admin = Annotated[User, Depends(admin)]  # noqa: N806
    Builder = Annotated[User, Depends(builder)]  # noqa: N806
    Reviewer = Annotated[User, Depends(reviewer)]  # noqa: N806
    AssistantId = Annotated[str, Path_(pattern=_ID)]  # noqa: N806
    VersionId = Annotated[str, Path_(pattern=_ID)]  # noqa: N806
    CurrentWorker = Annotated[Worker, Depends(current_worker)]  # noqa: N806
    JobId = Annotated[str, Path_(pattern=_ID)]  # noqa: N806 (validated: safe to log)
    Files = Annotated[FileStore, Depends(file_store)]  # noqa: N806

    def own_job(job_id: str, user: User) -> JobInfo:
        """The job, if it exists and the user may see it (its owner or an admin)."""
        job = jobs.get_job(job_id)
        if job is None or (job.actor != user.user_id and not user.is_admin):
            raise HubError(404, "hub.not_found")
        return job

    def worker_job(job_id: str, worker: Worker) -> JobInfo:
        """The job, if this worker is the one running it."""
        job = jobs.get_job(job_id)
        if job is None or job.worker_id != worker.worker_id:
            raise HubError(404, "hub.not_found")
        return job

    def quota_room(request: Request, owner: str, key: str) -> int | None:
        """Bytes ``owner`` may still store in the file ``key`` (None: no quota).

        Refuses at once when the announced size can't fit: before a byte is stored.
        """
        if limits.quota_bytes == 0:
            return None
        room = limits.quota_bytes - usage.used(owner) + usage.size_of(key)
        declared = request.headers.get("content-length", "")
        if room <= 0 or (declared.isdigit() and int(declared) > room):
            log.warning("upload refused: %s is over their storage quota", owner)
            raise HubError(413, OVER_QUOTA)
        return room

    async def receive_upload(
        request: Request, store_: FileStore, target: Path, sha: str, room: int | None
    ) -> int:
        try:
            return await store_.receive(request.stream(), target, sha, room)
        except UploadTooLargeError as exc:
            over_quota = room is not None and room < store_.max_bytes
            key = OVER_QUOTA if over_quota else TOO_LARGE
            raise HubError(413, key) from exc
        except UploadMismatchError as exc:
            raise HubError(422, "job.dataset_mismatch") from exc

    @app.get(f"{API_PREFIX}/health")
    def health() -> Health:
        return Health(event_schema_versions=[SCHEMA_VERSION])

    @app.get(f"{API_PREFIX}/me")
    def me(user: CurrentUser) -> Me:
        return user.me()

    @app.patch(f"{API_PREFIX}/me")
    def update_me(update: UpdateMe, user: CurrentUser) -> Me:
        store.set_display_name(user.user_id, update.display_name)
        return Me(
            user_id=user.user_id,
            display_name=update.display_name,
            is_admin=user.is_admin,
            role=user.role,
        )

    @app.post(f"{API_PREFIX}/events", dependencies=[user_rate("events")])
    def post_events(batch: EventBatch, user: CurrentUser) -> BatchResult:
        result = store.append_from_client(list(batch.events), user.user_id, now())
        log.info(
            "events from %s: %d accepted, %d duplicates",
            user.user_id,
            result.accepted,
            result.duplicates,
        )
        return BatchResult(
            accepted=result.accepted, duplicates=result.duplicates, last_seq=result.last_seq
        )

    @app.get(f"{API_PREFIX}/events")
    def get_events(
        _user: CurrentUser,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> EventPage:
        events = store.events_after(after, limit)
        more = len(events) == limit
        return EventPage(events=events, next_after=events[-1].seq if more else None)

    @app.get(f"{API_PREFIX}/events/latest")
    def latest_events(
        _user: CurrentUser, limit: Annotated[int, Query(ge=1, le=200)] = 50
    ) -> EventPage:
        """The newest events, oldest first: the activity list of Tunehive Panel."""
        return EventPage(events=store.latest_events(limit), next_after=None)

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/events")
    def run_events(
        run_id: Annotated[str, Path_(pattern=_ID)],
        _user: CurrentUser,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    ) -> EventPage:
        """One run's events (its loss curve), wherever it trains; the team sees all events."""
        events = store.events_for_run(run_id, after, limit)
        more = len(events) == limit
        return EventPage(events=events, next_after=events[-1].seq if more else None)

    @app.post(f"{API_PREFIX}/presence")
    def heartbeat(_beat: Heartbeat, user: CurrentUser) -> Team:
        """Say "I'm here"; returns the team panel, so one request per tick is enough."""
        moment = now()
        store.heartbeat(user, moment)
        return with_workers(store.team(moment))

    @app.delete(f"{API_PREFIX}/presence", status_code=204)
    def goodbye(user: CurrentUser) -> None:
        store.goodbye(user, now())

    def with_workers(panel: Team) -> Team:
        """Name the training server of each remote run, so the team sees where it runs."""
        members = []
        for member in panel.members:
            run = member.current_run
            job = jobs.job_for_run(run.run_id) if run is not None else None
            if run is not None and job is not None and job.worker_name is not None:
                member = member.model_copy(
                    update={"current_run": run.model_copy(update={"worker_name": job.worker_name})}
                )
            members.append(member)
        return panel.model_copy(update={"members": members})

    @app.get(f"{API_PREFIX}/team")
    def team(_user: CurrentUser) -> Team:
        return with_workers(store.team(now()))

    @app.get(f"{API_PREFIX}/users")
    def users(_admin: Admin) -> list[Me]:
        return [u.me() for u in store.list_users() if not u.disabled]

    @app.post(f"{API_PREFIX}/users", status_code=201)
    def create_user(new: NewUser, _admin: Admin) -> CreatedUser:
        return store.create_user(new.display_name, new.is_admin, new.role)

    # --- remote training: clients ---------------------------------------------------------

    @app.get(f"{API_PREFIX}/workers")
    def workers(_user: CurrentUser) -> list[WorkerInfo]:
        return jobs.worker_infos(now())

    @app.post(f"{API_PREFIX}/workers", status_code=201)
    def create_worker(new: NewWorker, _admin: Admin) -> CreatedWorker:
        return jobs.create_worker(new.name)

    @app.get(f"{API_PREFIX}/datasets/{{sha256}}")
    def dataset_status(
        sha256: Annotated[str, Path_(pattern=_SHA256)],
        suffix: Annotated[str, Query(pattern=r"^\.(jsonl|csv|parquet)$")],
        _user: CurrentUser,
        store_: Files,
    ) -> DatasetStatus:
        return DatasetStatus(sha256=sha256, present=store_.has_dataset(sha256, suffix))

    @app.put(f"{API_PREFIX}/datasets/{{sha256}}", dependencies=[user_rate("uploads")])
    async def upload_dataset(
        sha256: Annotated[str, Path_(pattern=_SHA256)],
        request: Request,
        user: Builder,
        store_: Files,
    ) -> DatasetStatus:
        suffix = request.headers.get(SUFFIX_HEADER, "")
        if suffix not in (".jsonl", ".csv", ".parquet"):
            raise HubError(422, "hub.invalid_request")
        if not store_.has_dataset(sha256, suffix):
            key = dataset_key(sha256, suffix)
            room = quota_room(request, user.user_id, key)
            target = store_.dataset_path(sha256, suffix)
            size = await receive_upload(request, store_, target, sha256, room)
            usage.record(key, user.user_id, "dataset", size, now())
            log.info("dataset %s%s stored", sha256[:12], suffix)
        return DatasetStatus(sha256=sha256, present=True)

    @app.post(f"{API_PREFIX}/jobs", status_code=201, dependencies=[user_rate("jobs")])
    def submit_job(request: JobRequest, user: Builder, store_: Files) -> JobInfo:
        training = request.training
        if not store_.has_dataset(training.dataset_sha256, training.dataset_suffix):
            raise HubError(409, "job.dataset_mismatch")
        try:
            job = jobs.create_job(user.user_id, request, now())
        except KeyError as exc:
            raise HubError(404, "hub.not_found") from exc
        except JobError as exc:
            raise HubError(409, "hub.conflict") from exc
        log.info("job %s queued by %s (run %s)", job.job_id, user.user_id, job.run_id)
        return job

    @app.get(f"{API_PREFIX}/jobs")
    def list_jobs(
        user: CurrentUser, everyone: Annotated[bool, Query(alias="all")] = False
    ) -> JobList:
        jobs.expire_lost(now())
        actor = None if everyone and user.is_admin else user.user_id
        return JobList(jobs=jobs.list_jobs(actor))

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}")
    def get_job(job_id: JobId, user: CurrentUser) -> JobInfo:
        jobs.expire_lost(now())
        return own_job(job_id, user)

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/job")
    def job_for_run(run_id: Annotated[str, Path_(pattern=_ID)], user: CurrentUser) -> JobInfo:
        jobs.expire_lost(now())
        job = jobs.job_for_run(run_id)
        if job is None:
            raise HubError(404, "hub.not_found")
        return own_job(job.job_id, user)

    @app.post(f"{API_PREFIX}/jobs/{{job_id}}/cancel", dependencies=[user_rate("jobs")])
    def cancel_job(job_id: JobId, user: CurrentUser) -> JobInfo:
        job = own_job(job_id, user)
        log.info("cancel of job %s requested by %s", job_id, user.user_id)
        return jobs.request_cancel(job, now())

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/events")
    def job_events(
        job_id: JobId,
        user: CurrentUser,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    ) -> EventPage:
        job = own_job(job_id, user)
        events = store.events_for_run(job.run_id, after, limit)
        more = len(events) == limit
        return EventPage(events=events, next_after=events[-1].seq if more else None)

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/result")
    def job_result(job_id: JobId, user: CurrentUser, store_: Files) -> FileResponse:
        job = own_job(job_id, user)
        path = store_.result_path(job.job_id)
        if job.result_sha256 is None or not path.is_file():
            raise HubError(404, "job.result_missing")
        return FileResponse(
            path, media_type="application/zip", headers={SHA256_HEADER: job.result_sha256}
        )

    # --- remote training: workers ---------------------------------------------------------

    @app.post(f"{API_PREFIX}/worker/heartbeat")
    def worker_heartbeat(hello: WorkerHello, worker: CurrentWorker) -> WorkerTick:
        moment = now()
        cancel = jobs.worker_heartbeat(worker, hello, moment)
        jobs.expire_lost(moment)
        return WorkerTick(cancel_job_ids=cancel)

    @app.post(f"{API_PREFIX}/worker/claim", response_model=None)
    def worker_claim(worker: CurrentWorker, _files: Files) -> ClaimedJob | Response:
        claimed = jobs.claim(worker, now())
        if claimed is None:
            return Response(status_code=204)
        log.info("job %s claimed by worker %s", claimed.job.job_id, worker.worker_id)
        return claimed

    @app.get(f"{API_PREFIX}/worker/jobs/{{job_id}}/dataset")
    def worker_dataset(job_id: JobId, worker: CurrentWorker, store_: Files) -> FileResponse:
        job = worker_job(job_id, worker)
        training = jobs.training(job.job_id)
        path = store_.dataset_path(training.dataset_sha256, training.dataset_suffix)
        if not path.is_file():
            raise HubError(404, "hub.not_found")
        return FileResponse(path, media_type="application/octet-stream")

    @app.post(f"{API_PREFIX}/worker/jobs/{{job_id}}/events", dependencies=[worker_rate("events")])
    def worker_events(job_id: JobId, batch: EventBatch, worker: CurrentWorker) -> BatchResult:
        job = worker_job(job_id, worker)
        try:
            accepted = jobs.record_events(job, list(batch.events), now())
        except JobError as exc:
            raise HubError(409, "hub.conflict") from exc
        except ValueError as exc:
            raise HubError(422, "hub.invalid_request") from exc
        return BatchResult(
            accepted=accepted, duplicates=len(batch.events) - accepted, last_seq=None
        )

    @app.post(f"{API_PREFIX}/worker/jobs/{{job_id}}/update", dependencies=[worker_rate("jobs")])
    def worker_update(job_id: JobId, update: JobUpdate, worker: CurrentWorker) -> JobInfo:
        job = worker_job(job_id, worker)
        try:
            updated = jobs.update(worker, job, update, now())
        except JobError as exc:
            raise HubError(409, "hub.conflict") from exc
        log.info("job %s is %s", job_id, updated.state)
        return updated

    @app.put(f"{API_PREFIX}/worker/jobs/{{job_id}}/result", dependencies=[worker_rate("uploads")])
    async def worker_result(
        job_id: JobId, request: Request, worker: CurrentWorker, store_: Files
    ) -> JobInfo:
        job = worker_job(job_id, worker)
        sha = request.headers.get(SHA256_HEADER, "")
        if not re.fullmatch(_SHA256, sha):
            raise HubError(422, "hub.invalid_request")
        # The result counts against the job's owner: they asked for it.
        key = result_key(job.job_id)
        room = quota_room(request, job.actor, key)
        size = await receive_upload(request, store_, store_.result_path(job.job_id), sha, room)
        usage.record(key, job.actor, "result", size, now())
        jobs.set_result(job.job_id, sha, size)
        updated = jobs.get_job(job.job_id)
        assert updated is not None
        return updated

    # --- users and roles -----------------------------------------------------------------

    @app.patch(f"{API_PREFIX}/users/{{user_id}}")
    def change_role(user_id: AssistantId, change: RoleChange, _admin: Admin) -> Me:
        if not store.set_role(user_id, change.role):
            raise HubError(404, "hub.not_found")
        changed = store.get_user(user_id)
        assert changed is not None
        log.info("user %s is now %s", user_id, change.role)
        return changed.me()

    # --- the registry ---------------------------------------------------------------------

    @app.get(f"{API_PREFIX}/registry")
    def get_registry(_user: CurrentUser) -> Registry:
        return registry.registry()

    @app.get(f"{API_PREFIX}/registry/{{assistant_id}}")
    def get_registry_assistant(assistant_id: AssistantId, _user: CurrentUser) -> RegistryAssistant:
        return registry.assistant(assistant_id)

    @app.put(
        f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}",
        dependencies=[user_rate("uploads")],
    )
    async def submit_version(
        assistant_id: AssistantId,
        version_id: VersionId,
        request: Request,
        user: Builder,
        store_: Files,
    ) -> RegistryVersion:
        sha = request.headers.get(SHA256_HEADER, "")
        if not re.fullmatch(_SHA256, sha):
            raise HubError(422, "hub.invalid_request")
        key = package_key(assistant_id, version_id)
        room = quota_room(request, user.user_id, key)
        incoming = store_.incoming_path()
        try:
            size = await receive_upload(request, store_, incoming, sha, room)
            # Hashing a large package takes seconds: off the event loop.
            package = await anyio.to_thread.run_sync(check_package, incoming)
            manifest = package.manifest
            if (manifest.assistant_id, manifest.version_id) != (assistant_id, version_id):
                raise HubError(422, "registry.invalid_package")
            version, new = registry.submit(user, package, sha, size, now())
            if new:
                target = store_.package_path(assistant_id, version_id)
                target.parent.mkdir(parents=True, exist_ok=True)
                incoming.replace(target)
                usage.record(key, user.user_id, "package", size, now())
                log.info("version %s/%s submitted by %s", assistant_id, version_id, user.user_id)
            return version
        finally:
            incoming.unlink(missing_ok=True)

    @app.get(f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}/report")
    def version_report(
        assistant_id: AssistantId, version_id: VersionId, _user: Builder, store_: Files
    ) -> Response:
        registry.version(assistant_id, version_id)
        path = store_.package_path(assistant_id, version_id)
        if not path.is_file():
            raise HubError(404, "hub.not_found")
        return Response(read_report(path), media_type="application/json")

    @app.get(f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}/package")
    def version_package(
        assistant_id: AssistantId, version_id: VersionId, _user: Builder, store_: Files
    ) -> FileResponse:
        version = registry.version(assistant_id, version_id)
        path = store_.package_path(assistant_id, version_id)
        if not path.is_file():
            raise HubError(404, "hub.not_found")
        return FileResponse(
            path, media_type="application/zip", headers={SHA256_HEADER: version.package_sha256}
        )

    @app.post(f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}/approve")
    def approve_version(
        assistant_id: AssistantId, version_id: VersionId, review: Review, user: Reviewer
    ) -> RegistryVersion:
        log.info("version %s/%s approved by %s", assistant_id, version_id, user.user_id)
        return registry.review(user, assistant_id, version_id, True, review.note, now())

    @app.post(f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}/reject")
    def reject_version(
        assistant_id: AssistantId, version_id: VersionId, review: Review, user: Reviewer
    ) -> RegistryVersion:
        log.info("version %s/%s rejected by %s", assistant_id, version_id, user.user_id)
        return registry.review(user, assistant_id, version_id, False, review.note, now())

    @app.post(f"{API_PREFIX}/registry/{{assistant_id}}/versions/{{version_id}}/publish")
    def publish_version(
        assistant_id: AssistantId, version_id: VersionId, user: Reviewer
    ) -> RegistryAssistant:
        log.info("version %s/%s published by %s", assistant_id, version_id, user.user_id)
        return registry.publish(user, assistant_id, version_id, now())

    @app.post(f"{API_PREFIX}/registry/{{assistant_id}}/rollback")
    def rollback(assistant_id: AssistantId, request: Rollback, user: Reviewer) -> RegistryAssistant:
        log.info("%s rolled back to %s/%s", user.user_id, assistant_id, request.to_version_id)
        return registry.rollback(user, assistant_id, request.to_version_id, now())

    # --- answering: OpenAI-compatible API (base URL /v1) ----------------------------------

    def published_package(assistant_id: str, store_: FileStore) -> tuple[str, str, Path]:
        """(name, published version, package) of an assistant, or a 404."""
        try:
            assistant = registry.assistant(assistant_id)
        except RegistryError as exc:
            raise HubError(404, "hub.not_found") from exc
        version_id = assistant.published_version_id
        if version_id is None:
            raise HubError(404, "registry.nothing_published")
        package = store_.package_path(assistant_id, version_id)
        if not package.is_file():
            raise HubError(404, "hub.not_found")
        return assistant.name, version_id, package

    @app.get("/v1/models")
    def models(_user: CurrentUser) -> ModelList:
        cards = []
        for assistant in registry.registry().assistants:
            published = assistant.published_version_id
            version = next((v for v in assistant.versions if v.version_id == published), None)
            if version is None or version.published_at is None:
                continue
            cards.append(
                ModelCard(
                    id=assistant.assistant_id,
                    created=int(version.published_at.timestamp()),
                    name=assistant.name,
                    version_id=version.version_id,
                )
            )
        return ModelList(data=cards)

    @app.post("/v1/chat/completions", dependencies=[user_rate("chat")])
    def chat_completions(request: ChatRequest, user: CurrentUser, store_: Files) -> ChatResponse:
        if serving is None:
            raise HubError(503, "serving.off")
        if request.stream:
            raise HubError(422, "serving.no_stream")
        _name, version_id, package = published_package(request.model, store_)
        budget = request.max_completion_tokens or request.max_tokens or 512
        try:
            result = serving.answer(
                request.model,
                version_id,
                package,
                GenerateRequest(
                    messages=list(request.messages),
                    max_new_tokens=budget,
                    temperature=request.temperature or 0.0,
                ),
            )
        except TunehiveError as exc:
            log.warning("serving %s/%s failed: %s", request.model, version_id, exc.key)
            raise HubError(503, exc.key) from exc
        moment = now()
        completion_id = chats.record_answer(
            user, request.model, version_id, list(request.messages), result.text, moment
        )
        return ChatResponse(
            id=completion_id,
            created=int(moment.timestamp()),
            model=request.model,
            choices=[
                Choice(
                    message=ChoiceMessage(content=result.text), finish_reason=result.finish_reason
                )
            ],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            tunehive=TunehiveInfo(
                assistant_id=request.model, version_id=version_id, sources=result.sources
            ),
        )

    @app.post(f"{API_PREFIX}/feedback", status_code=204, dependencies=[user_rate("chat")])
    def give_feedback(feedback: Feedback, user: CurrentUser) -> None:
        if not chats.rate(user, feedback.completion_id, feedback.rating, feedback.comment, now()):
            raise HubError(404, "hub.not_found")

    @app.get(f"{API_PREFIX}/feedback")
    def read_feedback(
        _user: Builder,
        assistant_id: Annotated[str | None, Query(pattern=_ID)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> FeedbackList:
        return FeedbackList(items=chats.feedback(assistant_id, limit))

    # --- Tunehive Chat (a static page that uses the API above) ----------------------------

    # A fixed route per file, read once at startup: no part of a request picks a file.
    for route, path, media_type in (
        ("/chat", CHAT_DIR / "index.html", MEDIA_TYPES[".html"]),
        ("/chat/app.js", CHAT_DIR / "app.js", MEDIA_TYPES[".js"]),
        ("/chat/app.css", CHAT_DIR / "app.css", MEDIA_TYPES[".css"]),
        ("/chat/logo.svg", LOGO_FILE, MEDIA_TYPES[".svg"]),
    ):
        app.add_api_route(
            route, _static_file(path.read_bytes(), media_type), include_in_schema=False
        )

    # --- Tunehive Panel (a phone app: an installable page that uses the API above) --------

    def to_panel() -> RedirectResponse:
        return RedirectResponse("/panel/", status_code=308)

    app.add_api_route("/panel", to_panel, include_in_schema=False)
    panel_files = [(name, PANEL_DIR / name) for name in PANEL_FILES]
    panel_files.append(("logo.svg", LOGO_FILE))
    for name, path in panel_files:
        app.add_api_route(
            "/panel/" if name == PANEL_INDEX else f"/panel/{name}",
            _static_file(path.read_bytes(), MEDIA_TYPES[path.suffix], PANEL_HEADERS),
            include_in_schema=False,
        )

    app.add_middleware(BodyLimit, limit=MAX_REQUEST_BYTES, upload_limit=upload_limit)
    if origins:
        # Bearer tokens, never cookies: no credentials mode, and only the listed origins.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization"],
            allow_credentials=False,
            max_age=600,
        )
    return app
