"""A small HTTP client for the Hub API, and flushing the local event log to it.

Synchronous (``httpx2``): Studio calls it from a background thread, the CLI directly.
Errors become ``TunehiveError`` with a ``hub.*`` message key; the token never appears
in messages or logs.
"""

import json
from types import TracebackType
from typing import Any, Self, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

from tunehive.core.errors import TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.sync.connection import HubConnection
from tunehive.protocol.events import dump_event
from tunehive.protocol.hub_api import (
    API_PREFIX,
    MAX_EVENTS_PER_BATCH,
    BatchResult,
    Health,
    Heartbeat,
    Me,
    Team,
    UpdateMe,
)

T = TypeVar("T", bound=BaseModel)
DEFAULT_TIMEOUT = 10.0
_STATUS_KEYS = {
    401: "hub.unauthorized",
    403: "hub.forbidden",
    404: "hub.not_found",
    413: "hub.request_too_large",
    422: "hub.invalid_request",
}


def open_http(base_url: str, timeout: float) -> httpx2.Client:
    """The HTTP client used when none is given (tests replace this)."""
    return httpx2.Client(base_url=base_url, timeout=timeout)


class HubClient:
    def __init__(
        self,
        connection: HubConnection,
        http: httpx2.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """``http`` lets tests pass FastAPI's TestClient (an ``httpx2.Client``)."""
        self.connection = connection
        self._owned = http is None
        self._http = http or open_http(connection.url, timeout)
        self._auth = {"Authorization": f"Bearer {connection.token}"}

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
    ) -> T:
        response = self._send(method, path, authenticated, json, content, content_type)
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
    ) -> httpx2.Response:
        headers = dict(self._auth) if authenticated else {}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            response = self._http.request(
                method, API_PREFIX + path, headers=headers, json=json, content=content
            )
        except httpx2.HTTPError as exc:
            raise TunehiveError("hub.unreachable") from exc
        if response.status_code >= 400:
            raise TunehiveError(_error_key(response))
        return response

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


def _error_key(response: httpx2.Response) -> str:
    """The Hub's own message key if it is one we know, else one from the status."""
    try:
        key = json.loads(response.content).get("key")
    except (ValueError, AttributeError):
        key = None
    if isinstance(key, str) and key in _STATUS_KEYS.values():
        return key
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
