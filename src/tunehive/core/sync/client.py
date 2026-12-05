"""A small HTTP client for the Hub API, and flushing the local event log to it.

Synchronous (``httpx2``): Studio calls it from a background thread, the CLI directly.
Errors become ``TunehiveError`` with a ``hub.*`` message key; the token never appears
in messages or logs. :class:`HubClient` speaks for a user, :class:`WorkerClient` for a
training server.
"""

import hashlib
import json
import os
import ssl
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.sync.connection import HubConnection, ca_context
from tunehive.protocol.events import dump_event
from tunehive.protocol.hub_api import (
    API_PREFIX,
    MAX_EVENTS_PER_BATCH,
    BatchResult,
    EventPage,
    Health,
    Heartbeat,
    Me,
    Team,
    UpdateMe,
)
from tunehive.protocol.jobs import (
    MAX_UPLOAD_BYTES,
    SHA256_HEADER,
    SUFFIX_HEADER,
    ClaimedJob,
    DatasetStatus,
    JobInfo,
    JobList,
    JobRequest,
    JobUpdate,
    WorkerHello,
    WorkerInfo,
    WorkerTick,
)
from tunehive.protocol.registry import (
    Registry,
    RegistryAssistant,
    RegistryVersion,
    Review,
    Role,
    RoleChange,
    Rollback,
)
from tunehive.protocol.serving import FeedbackList

T = TypeVar("T", bound=BaseModel)
DEFAULT_TIMEOUT = 10.0
TRANSFER_TIMEOUT = httpx2.Timeout(10.0, read=600.0, write=600.0)
"""Uploads and downloads of datasets and results can take minutes."""
MAX_DOWNLOAD_BYTES = 4 * MAX_UPLOAD_BYTES
"""A dataset or result from the Hub; results can be larger than one upload."""
CHUNK = 1024 * 1024
_STATUS_KEYS = {
    401: "hub.unauthorized",
    403: "hub.forbidden",
    404: "hub.not_found",
    409: "hub.conflict",
    413: "hub.request_too_large",
    422: "hub.invalid_request",
    429: "hub.rate_limited",
}
DEFAULT_RETRY_AFTER = 30
MAX_RETRY_AFTER = 3600


class HubRateLimitedError(TunehiveError):
    """The Hub asked us to slow down (``429``): try again after ``retry_after`` seconds."""

    def __init__(self, retry_after: int) -> None:
        super().__init__("hub.rate_limited")
        self.retry_after = retry_after


def open_http(base_url: str, timeout: float) -> httpx2.Client:
    """The HTTP client used when none is given (tests replace this). ``https://`` is
    verified against the system's certificates."""
    return httpx2.Client(base_url=base_url, timeout=timeout)


def open_http_trusting(base_url: str, timeout: float, ca: ssl.SSLContext) -> httpx2.Client:
    """The HTTP client for a Hub whose certificate comes from the organization's own CA."""
    return httpx2.Client(base_url=base_url, timeout=timeout, verify=ca)


def _unreachable_key(exc: BaseException) -> str:
    """``hub.certificate_invalid`` if TLS verification failed, else ``hub.unreachable``."""
    seen: BaseException | None = exc
    for _ in range(10):  # the cause chain is short; never loop forever
        if seen is None:
            break
        if isinstance(seen, ssl.SSLCertVerificationError):
            return "hub.certificate_invalid"
        seen = seen.__cause__ or seen.__context__
    return "hub.unreachable"


def _http_error(response: httpx2.Response) -> TunehiveError:
    if response.status_code == 429:
        return HubRateLimitedError(_retry_after(response))
    return TunehiveError(_error_key(response))


def _retry_after(response: httpx2.Response) -> int:
    value = response.headers.get("Retry-After", "")
    seconds = int(value) if value.isdigit() and len(value) <= 6 else DEFAULT_RETRY_AFTER
    return min(max(seconds, 1), MAX_RETRY_AFTER)


class _HubHttp:
    """Shared plumbing: requests with a bearer token, errors as message keys."""

    max_rate_wait: float = 0.0
    """How long, in all, a request may wait and retry when the Hub answers ``429``; 0
    raises :class:`HubRateLimitedError` at once (the caller retries later)."""

    def __init__(
        self,
        connection: HubConnection,
        http: httpx2.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """``http`` lets tests pass FastAPI's TestClient (an ``httpx2.Client``)."""
        self.connection = connection
        self._owned = http is None
        self._sleep = sleep
        if http is not None:
            self._http = http
        elif connection.ca_bundle is None:
            self._http = open_http(connection.url, timeout)
        else:
            ca = ca_context(Path(connection.ca_bundle))
            self._http = open_http_trusting(connection.url, timeout, ca)
        self._auth = {"Authorization": f"Bearer {connection.token}"}
        # Long transfers get longer timeouts; a client passed in (tests) keeps its own.
        self._transfer_timeout: Any = TRANSFER_TIMEOUT if self._owned else httpx2.USE_CLIENT_DEFAULT

    # --- plumbing -------------------------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        model: type[T],
        authenticated: bool = True,
        json: Any = None,
        content: bytes | None = None,
        content_type: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> T:
        response = self._send(method, path, authenticated, json, content, content_type, params)
        try:
            return model.model_validate_json(response.content)
        except ValidationError as exc:
            raise TunehiveError("hub.unexpected_response") from exc

    def _send(
        self,
        method: str,
        path: str,
        authenticated: bool = True,
        json: Any = None,
        content: bytes | None = None,
        content_type: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx2.Response:
        headers = dict(self._auth) if authenticated else {}
        if content_type:
            headers["Content-Type"] = content_type
        return self._retrying(
            lambda: self._http.request(
                method,
                API_PREFIX + path,
                headers=headers,
                json=json,
                content=content,
                params=params,
            )
        )

    def _retrying(self, call: Callable[[], httpx2.Response]) -> httpx2.Response:
        """Make the request; on ``429`` wait and repeat while ``max_rate_wait`` allows."""
        waited = 0.0
        while True:
            try:
                response = call()
            except httpx2.HTTPError as exc:
                raise TunehiveError(_unreachable_key(exc)) from exc
            if response.status_code < 400:
                return response
            error = _http_error(response)
            if not isinstance(error, HubRateLimitedError):
                raise error
            if waited + error.retry_after > self.max_rate_wait:
                raise error
            self._sleep(error.retry_after)
            waited += error.retry_after

    def _upload(self, path: str, source: Path, headers: dict[str, str], model: type[T]) -> T:
        """Stream a file to the Hub with ``PUT``."""

        def chunks() -> Iterator[bytes]:
            with source.open("rb") as handle:
                while block := handle.read(CHUNK):
                    yield block

        all_headers = {
            **self._auth,
            **headers,
            "Content-Type": "application/octet-stream",
            "Content-Length": str(source.stat().st_size),
        }
        response = self._retrying(
            lambda: self._http.request(
                "PUT",
                API_PREFIX + path,
                headers=all_headers,
                content=chunks(),  # a fresh stream for each try
                timeout=self._transfer_timeout,
            )
        )
        try:
            return model.model_validate_json(response.content)
        except ValidationError as exc:
            raise TunehiveError("hub.unexpected_response") from exc

    def _download(self, path: str, target: Path, expected_sha256: str | None = None) -> str:
        """Stream a file from the Hub into ``target``; returns its SHA-256.

        The file only appears at ``target`` when complete and, if ``expected_sha256``
        is given (or the Hub sends one), when its hash matches.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=".partial")
        digest = hashlib.sha256()
        try:
            with (
                os.fdopen(handle, "wb") as out,
                self._http.stream(
                    "GET", API_PREFIX + path, headers=self._auth, timeout=self._transfer_timeout
                ) as response,
            ):
                if response.status_code >= 400:
                    response.read()
                    raise _http_error(response)
                announced = response.headers.get(SHA256_HEADER)
                size = 0
                for block in response.iter_bytes(CHUNK):
                    size += len(block)
                    if size > MAX_DOWNLOAD_BYTES:  # a Hub can't fill this disk
                        raise TunehiveError("job.result_invalid")
                    digest.update(block)
                    out.write(block)
            expected = expected_sha256 or announced
            if expected is not None and digest.hexdigest() != expected:
                raise TunehiveError("job.dataset_mismatch")
            os.replace(temporary, target)
        except httpx2.HTTPError as exc:
            Path(temporary).unlink(missing_ok=True)
            raise TunehiveError(_unreachable_key(exc)) from exc
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return digest.hexdigest()

    def close(self) -> None:
        if self._owned:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class HubClient(_HubHttp):
    """The Hub API as a user (Studio, the CLI)."""

    def health(self) -> Health:
        return self._request("GET", "/health", Health, authenticated=False)

    def me(self) -> Me:
        return self._request("GET", "/me", Me)

    def set_display_name(self, name: str) -> Me:
        return self._request("PATCH", "/me", Me, json=UpdateMe(display_name=name).model_dump())

    def heartbeat(self) -> Team:
        """Tell the Hub we're here; returns the team panel."""
        return self._request("POST", "/presence", Team, json=Heartbeat().model_dump())

    def goodbye(self) -> None:
        self._send("DELETE", "/presence")

    def team(self) -> Team:
        return self._request("GET", "/team", Team)

    def push(self, events_json: list[str]) -> BatchResult:
        """Send serialized events (at most ``MAX_EVENTS_PER_BATCH``)."""
        payload = '{"events":[' + ",".join(events_json) + "]}"
        return self._request(
            "POST",
            "/events",
            BatchResult,
            content=payload.encode("utf-8"),
            content_type="application/json",
        )

    # --- remote training ------------------------------------------------------------------

    def workers(self) -> list[WorkerInfo]:
        response = self._send("GET", "/workers")
        try:
            return [WorkerInfo.model_validate(item) for item in response.json()]
        except (ValueError, ValidationError) as exc:
            raise TunehiveError("hub.unexpected_response") from exc

    def dataset_status(self, sha256: str, suffix: str) -> DatasetStatus:
        return self._request("GET", f"/datasets/{sha256}", DatasetStatus, params={"suffix": suffix})

    def upload_dataset(self, path: Path, sha256: str) -> DatasetStatus:
        return self._upload(
            f"/datasets/{sha256}", path, {SUFFIX_HEADER: path.suffix.lower()}, DatasetStatus
        )

    def submit_job(self, request: JobRequest) -> JobInfo:
        return self._request("POST", "/jobs", JobInfo, json=request.model_dump(mode="json"))

    def jobs(self, everyone: bool = False) -> list[JobInfo]:
        params = {"all": "true"} if everyone else None
        return self._request("GET", "/jobs", JobList, params=params).jobs

    def job(self, job_id: str) -> JobInfo:
        return self._request("GET", f"/jobs/{job_id}", JobInfo)

    def job_for_run(self, run_id: str) -> JobInfo:
        return self._request("GET", f"/runs/{run_id}/job", JobInfo)

    def cancel_job(self, job_id: str) -> JobInfo:
        return self._request("POST", f"/jobs/{job_id}/cancel", JobInfo)

    def job_events(self, job_id: str, after: int = 0) -> EventPage:
        return self._request("GET", f"/jobs/{job_id}/events", EventPage, params={"after": after})

    def download_result(self, job: JobInfo, target: Path) -> str:
        if job.result_sha256 is None:
            raise TunehiveError("job.result_missing")
        return self._download(f"/jobs/{job.job_id}/result", target, job.result_sha256)

    # --- the registry ---------------------------------------------------------------------

    def registry(self) -> Registry:
        return self._request("GET", "/registry", Registry)

    def registry_assistant(self, assistant_id: str) -> RegistryAssistant:
        return self._request("GET", f"/registry/{assistant_id}", RegistryAssistant)

    def submit_version(
        self, assistant_id: str, version_id: str, package: Path, sha256: str
    ) -> RegistryVersion:
        return self._upload(
            f"/registry/{assistant_id}/versions/{version_id}",
            package,
            {SHA256_HEADER: sha256},
            RegistryVersion,
        )

    def review_version(
        self, assistant_id: str, version_id: str, approve: bool, note: str | None = None
    ) -> RegistryVersion:
        action = "approve" if approve else "reject"
        return self._request(
            "POST",
            f"/registry/{assistant_id}/versions/{version_id}/{action}",
            RegistryVersion,
            json=Review(note=note).model_dump(),
        )

    def publish_version(self, assistant_id: str, version_id: str) -> RegistryAssistant:
        return self._request(
            "POST", f"/registry/{assistant_id}/versions/{version_id}/publish", RegistryAssistant
        )

    def rollback(self, assistant_id: str, to_version_id: str) -> RegistryAssistant:
        return self._request(
            "POST",
            f"/registry/{assistant_id}/rollback",
            RegistryAssistant,
            json=Rollback(to_version_id=to_version_id).model_dump(),
        )

    def version_report(self, assistant_id: str, version_id: str) -> bytes:
        """The version's evaluation report (JSON), for reviewing it."""
        return self._send("GET", f"/registry/{assistant_id}/versions/{version_id}/report").content

    def feedback(self, assistant_id: str | None = None) -> FeedbackList:
        """Rated answers (builders and reviewers), to improve the next dataset."""
        params = {"assistant_id": assistant_id} if assistant_id else None
        return self._request("GET", "/feedback", FeedbackList, params=params)

    def set_role(self, user_id: str, role: Role) -> Me:
        return self._request(
            "PATCH", f"/users/{user_id}", Me, json=RoleChange(role=role).model_dump()
        )


class WorkerClient(_HubHttp):
    """The Hub API as a training server (``tunehive-worker``).

    A worker has nobody to retry for it, so it waits out the Hub's rate limits (up to
    five minutes) rather than losing a result."""

    max_rate_wait = 300.0

    def heartbeat(self, hello: WorkerHello) -> WorkerTick:
        return self._request(
            "POST", "/worker/heartbeat", WorkerTick, json=hello.model_dump(mode="json")
        )

    def claim(self) -> ClaimedJob | None:
        response = self._send("POST", "/worker/claim")
        if response.status_code == 204:
            return None
        try:
            return ClaimedJob.model_validate_json(response.content)
        except ValidationError as exc:
            raise TunehiveError("hub.unexpected_response") from exc

    def download_dataset(self, job_id: str, target: Path, sha256: str) -> None:
        self._download(f"/worker/jobs/{job_id}/dataset", target, sha256)

    def push_events(self, job_id: str, events_json: list[str]) -> BatchResult:
        payload = '{"events":[' + ",".join(events_json) + "]}"
        return self._request(
            "POST",
            f"/worker/jobs/{job_id}/events",
            BatchResult,
            content=payload.encode("utf-8"),
            content_type="application/json",
        )

    def update(self, job_id: str, update: JobUpdate) -> JobInfo:
        return self._request(
            "POST", f"/worker/jobs/{job_id}/update", JobInfo, json=update.model_dump(mode="json")
        )

    def upload_result(self, job_id: str, path: Path, sha256: str) -> JobInfo:
        return self._upload(f"/worker/jobs/{job_id}/result", path, {SHA256_HEADER: sha256}, JobInfo)


def _error_key(response: httpx2.Response) -> str:
    """The Hub's own message key if it is one we know, else one from the status."""
    try:
        key = json.loads(response.content).get("key")
    except (ValueError, AttributeError):
        key = None
    if isinstance(key, str) and (
        key.startswith(("hub.", "job.", "registry.", "export.")) and key in MESSAGES
    ):
        return key  # only keys this client can show: never free text from the server
    return _STATUS_KEYS.get(response.status_code, "hub.unexpected_response")


def flush(log: EventLog, client: HubClient, batch_size: int = MAX_EVENTS_PER_BATCH) -> int:
    """Send every unsynced event of a local log to the Hub; returns how many were sent.

    Events are marked synced only after the Hub confirmed them, so an interrupted flush
    just sends some events again later, which the Hub ignores as duplicates.
    """
    sent = 0
    while True:
        pending = log.unsynced(limit=batch_size)
        if not pending:
            return sent
        client.push([dump_event(event) for _seq, event in pending])
        log.mark_synced([seq for seq, _event in pending])
        sent += len(pending)
