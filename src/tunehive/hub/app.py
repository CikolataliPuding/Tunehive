"""The Hub's HTTP API: events in, the activity log and the team panel out.

Every request except ``/health`` needs ``Authorization: Bearer <token>``. The Hub
takes the user from the token and ignores the ``actor`` a client sends. Errors are
``{"key", "message"}`` bodies with a translatable message key; they never echo the
request back. The interactive API docs are off: fewer surfaces to review.
"""

import logging
from collections.abc import Awaitable, Callable, MutableMapping
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from tunehive.core.errors import render_message
from tunehive.hub.store import HubStore, User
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

log = logging.getLogger("tunehive.hub")

Clock = Callable[[], datetime]
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HubError(Exception):
    def __init__(self, status: int, key: str) -> None:
        super().__init__(key)
        self.status = status
        self.key = key


def _error(status: int, key: str) -> JSONResponse:
    body = ErrorBody(key=key, message=render_message(key))
    return JSONResponse(body.model_dump(), status_code=status)


class BodyLimit:
    """Refuse request bodies over ``limit`` bytes, also when no Content-Length is sent."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.limit):
            await _error(413, "hub.request_too_large")(scope, receive, send)
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.limit:
                    raise HubError(413, "hub.request_too_large")
            return message

        try:
            await self.app(scope, limited, send)
        except HubError as exc:
            await _error(exc.status, exc.key)(scope, receive, send)


def create_app(store: HubStore, clock: Clock | None = None) -> FastAPI:
    now: Clock = clock or (lambda: datetime.now(UTC))
    app = FastAPI(title="Tunehive Hub", docs_url=None, redoc_url=None, openapi_url=None)
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(HubError)
    async def _hub_error(_request: Request, exc: HubError) -> JSONResponse:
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

    CurrentUser = Annotated[User, Depends(current_user)]  # noqa: N806 (a type alias)
    Admin = Annotated[User, Depends(admin)]  # noqa: N806

    @app.get(f"{API_PREFIX}/health")
    def health() -> Health:
        return Health(event_schema_versions=[SCHEMA_VERSION])

    @app.get(f"{API_PREFIX}/me")
    def me(user: CurrentUser) -> Me:
        return user.me()

    @app.patch(f"{API_PREFIX}/me")
    def update_me(update: UpdateMe, user: CurrentUser) -> Me:
        store.set_display_name(user.user_id, update.display_name)
        return Me(user_id=user.user_id, display_name=update.display_name, is_admin=user.is_admin)

    @app.post(f"{API_PREFIX}/events")
    def post_events(batch: EventBatch, user: CurrentUser) -> BatchResult:
        result = store.append(list(batch.events), user.user_id, now())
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

    @app.post(f"{API_PREFIX}/presence")
    def heartbeat(_beat: Heartbeat, user: CurrentUser) -> Team:
        """Say "I'm here"; returns the team panel, so one request per tick is enough."""
        moment = now()
        store.heartbeat(user, moment)
        return store.team(moment)

    @app.delete(f"{API_PREFIX}/presence", status_code=204)
    def goodbye(user: CurrentUser) -> None:
        store.goodbye(user, now())

    @app.get(f"{API_PREFIX}/team")
    def team(_user: CurrentUser) -> Team:
        return store.team(now())

    @app.get(f"{API_PREFIX}/users")
    def users(_admin: Admin) -> list[Me]:
        return [u.me() for u in store.list_users() if not u.disabled]

    @app.post(f"{API_PREFIX}/users", status_code=201)
    def create_user(new: NewUser, _admin: Admin) -> CreatedUser:
        return store.create_user(new.display_name, new.is_admin)

    app.add_middleware(BodyLimit, limit=MAX_REQUEST_BYTES)
    return app
