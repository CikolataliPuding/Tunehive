"""What one user may ask of the Hub: request rates, stored bytes and request sizes."""

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from tunehive.hub.app import UPLOAD_PATHS, create_app
from tunehive.hub.files import FileStore
from tunehive.hub.jobs import JobStore
from tunehive.hub.limits import HubLimits, Rate, RateLimiter, format_size, parse_size
from tunehive.hub.store import HubStore
from tunehive.hub.usage import UsageStore
from tunehive.protocol.events import TrainingProgress, TrainingProgressPayload, dump_event
from tunehive.protocol.hub_api import MAX_REQUEST_BYTES

API = "/api/v1"
T0 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
UPLOAD_LIMIT = 10_000
RETRY_AFTER = "Retry-After"


class Ticker:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Hub:
    def __init__(self, tmp_path: Path, limits: HubLimits) -> None:
        self.ticker = Ticker()
        self.store = HubStore(":memory:")
        self.files = FileStore(tmp_path / "files", max_bytes=UPLOAD_LIMIT)
        self.app = create_app(
            self.store,
            lambda: T0,
            files=self.files,
            upload_limit=UPLOAD_LIMIT,
            limits=limits,
            rate_clock=self.ticker,
        )
        self.http = TestClient(self.app)
        self.ayse = self.store.create_user("Ayşe")
        self.ali = self.store.create_user("Ali")
        self.worker = JobStore(self.store).create_worker("GPU server")

    def auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def post_events(self, token: str, run_id: str = "r1") -> Any:
        event = TrainingProgress(
            actor="u_x",
            assistant_id="support",
            run_id=run_id,
            timestamp=T0,
            payload=TrainingProgressPayload(step=1, total_steps=10, loss=1.0),
        )
        body = {"events": [json.loads(dump_event(event))]}
        return self.http.post(f"{API}/events", json=body, headers=self.auth(token))

    def upload(self, token: str, data: bytes) -> Any:
        sha = hashlib.sha256(data).hexdigest()
        return self.http.put(
            f"{API}/datasets/{sha}",
            content=data,
            headers={**self.auth(token), "X-Tunehive-Suffix": ".jsonl"},
        )


@pytest.fixture
def make_hub(tmp_path: Path) -> Iterator[Any]:
    hubs: list[Hub] = []

    def make(**limits: Any) -> Hub:
        hub = Hub(tmp_path / str(len(hubs)), HubLimits(**limits))
        hubs.append(hub)
        return hub

    yield make
    for hub in hubs:
        hub.store.close()


# --- the token bucket ------------------------------------------------------------------


def test_a_bucket_allows_a_burst_then_refills() -> None:
    ticker = Ticker()
    limiter = RateLimiter(HubLimits(events=Rate(per_minute=60, burst=3)), ticker)
    allowed = [limiter.take("u_1", "events") for _ in range(3)]
    assert allowed == [None, None, None]
    assert limiter.take("u_1", "events") == 1  # one a second: wait a second
    assert limiter.take("u_2", "events") is None  # another user has their own bucket
    ticker.now += 1
    assert limiter.take("u_1", "events") is None


def test_retry_after_says_how_long_to_wait() -> None:
    limiter = RateLimiter(HubLimits(uploads=Rate(per_minute=2, burst=1)), Ticker())
    limiter.take("u_1", "uploads")
    assert limiter.take("u_1", "uploads") == 30


def test_a_rate_of_zero_is_no_limit() -> None:
    limiter = RateLimiter(HubLimits(chat=Rate(per_minute=0, burst=1)), Ticker())
    assert all(limiter.take("u_1", "chat") is None for _ in range(100))


def test_full_buckets_are_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    from tunehive.hub import limits as limits_module

    monkeypatch.setattr(limits_module, "MAX_BUCKETS", 5)
    ticker = Ticker()
    limiter = RateLimiter(HubLimits(), ticker)
    for n in range(5):
        limiter.take(f"u_{n}", "events")
    ticker.now += 3600  # everyone's bucket is full again
    limiter.take("u_new", "events")
    assert len(limiter._buckets) <= 1


# --- rate limits on the API ------------------------------------------------------------


def test_posting_events_too_fast_gets_429_with_retry_after(make_hub: Any) -> None:
    hub = make_hub(events=Rate(per_minute=6, burst=2))
    assert hub.post_events(hub.ayse.token).status_code == 200
    assert hub.post_events(hub.ayse.token).status_code == 200
    refused = hub.post_events(hub.ayse.token)
    assert refused.status_code == 429
    assert refused.json()["key"] == "hub.rate_limited"
    assert refused.headers[RETRY_AFTER] == "10"
    assert hub.post_events(hub.ali.token).status_code == 200  # per user
    hub.ticker.now += 10
    assert hub.post_events(hub.ayse.token).status_code == 200


def test_reading_is_not_limited(make_hub: Any) -> None:
    hub = make_hub(events=Rate(per_minute=1, burst=1))
    hub.post_events(hub.ayse.token)
    for _ in range(5):
        assert hub.http.get(f"{API}/events", headers=hub.auth(hub.ayse.token)).status_code == 200


def test_a_refused_request_stores_nothing(make_hub: Any) -> None:
    hub = make_hub(events=Rate(per_minute=1, burst=1))
    hub.post_events(hub.ayse.token, run_id="r1")
    assert hub.post_events(hub.ayse.token, run_id="r2").status_code == 429
    runs = {e.event.run_id for e in hub.store.events_after(0, 10)}
    assert runs == {"r1"}


def test_uploads_are_limited_per_user(make_hub: Any) -> None:
    hub = make_hub(uploads=Rate(per_minute=1, burst=1))
    assert hub.upload(hub.ayse.token, b'{"a": 1}\n').status_code == 200
    refused = hub.upload(hub.ayse.token, b'{"a": 2}\n')
    assert (refused.status_code, refused.headers[RETRY_AFTER]) == (429, "60")
    assert not hub.files.has_dataset(hashlib.sha256(b'{"a": 2}\n').hexdigest(), ".jsonl")


def test_answers_and_ratings_are_limited(make_hub: Any) -> None:
    hub = make_hub(chat=Rate(per_minute=1, burst=1))
    rating = {"completion_id": "chatcmpl-x", "rating": "up"}
    first = hub.http.post(f"{API}/feedback", json=rating, headers=hub.auth(hub.ayse.token))
    assert first.status_code == 404  # no such answer, but the request counted
    second = hub.http.post(f"{API}/feedback", json=rating, headers=hub.auth(hub.ayse.token))
    assert second.status_code == 429


def test_job_requests_are_limited(make_hub: Any) -> None:
    hub = make_hub(jobs=Rate(per_minute=1, burst=1))
    path = f"{API}/jobs/j_nope/cancel"
    assert hub.http.post(path, headers=hub.auth(hub.ayse.token)).status_code == 404
    assert hub.http.post(path, headers=hub.auth(hub.ayse.token)).status_code == 429


def test_workers_are_limited_by_their_own_token(make_hub: Any) -> None:
    hub = make_hub(events=Rate(per_minute=1, burst=1))
    headers = hub.auth(hub.worker.token)
    path = f"{API}/worker/jobs/j_nope/events"
    assert hub.http.post(path, json={"events": []}, headers=headers).status_code == 404
    assert hub.http.post(path, json={"events": []}, headers=headers).status_code == 429


def test_without_a_token_the_answer_is_401_not_429(make_hub: Any) -> None:
    hub = make_hub(events=Rate(per_minute=1, burst=1))
    for _ in range(3):
        assert hub.http.post(f"{API}/events", json={"events": []}).status_code == 401


# --- storage quota ---------------------------------------------------------------------


def test_an_upload_over_the_quota_is_refused_before_it_is_stored(make_hub: Any) -> None:
    hub = make_hub(quota_bytes=100)
    data = b"x" * 150
    refused = hub.upload(hub.ayse.token, data)
    assert (refused.status_code, refused.json()["key"]) == (413, "hub.quota_exceeded")
    assert not hub.files.has_dataset(hashlib.sha256(data).hexdigest(), ".jsonl")
    assert list((hub.files.root / "incoming").iterdir()) == []


def test_the_quota_is_also_checked_while_streaming(make_hub: Any) -> None:
    hub = make_hub(quota_bytes=100)
    data = b"y" * 150

    def chunks() -> Iterator[bytes]:  # no Content-Length: sent chunked
        yield data[:80]
        yield data[80:]

    sha = hashlib.sha256(data).hexdigest()
    refused = hub.http.put(
        f"{API}/datasets/{sha}",
        content=chunks(),
        headers={**hub.auth(hub.ayse.token), "X-Tunehive-Suffix": ".jsonl"},
    )
    assert (refused.status_code, refused.json()["key"]) == (413, "hub.quota_exceeded")
    assert not hub.files.has_dataset(sha, ".jsonl")


def test_stored_files_count_against_their_uploader(make_hub: Any) -> None:
    hub = make_hub(quota_bytes=100)
    first = b"a" * 60
    assert hub.upload(hub.ayse.token, first).status_code == 200
    assert hub.upload(hub.ali.token, first).status_code == 200  # stored already: free
    assert hub.upload(hub.ali.token, b"b" * 60).status_code == 200
    refused = hub.upload(hub.ayse.token, b"c" * 60)  # 120 of 100
    assert refused.json()["key"] == "hub.quota_exceeded"
    usage = {row.user_id: row.stored_bytes for row in UsageStore(hub.store).by_user()}
    assert usage == {hub.ayse.user_id: 60, hub.ali.user_id: 60}


def test_a_quota_of_zero_is_no_quota(make_hub: Any) -> None:
    hub = make_hub(quota_bytes=0)
    assert hub.upload(hub.ayse.token, b"z" * 5_000).status_code == 200


def test_a_training_result_counts_against_the_jobs_owner(make_hub: Any) -> None:
    hub = make_hub(quota_bytes=1_000)
    data = b'{"instruction": "a", "output": "b"}\n'
    assert hub.upload(hub.ayse.token, data).status_code == 200
    job = {
        "assistant_id": "support",
        "run_id": "r1",
        "training": {
            "model": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "dataset_suffix": ".jsonl",
        },
    }
    submitted = hub.http.post(f"{API}/jobs", json=job, headers=hub.auth(hub.ayse.token))
    assert submitted.status_code == 201, submitted.text
    claimed = hub.http.post(f"{API}/worker/claim", headers=hub.auth(hub.worker.token)).json()
    job_id = claimed["job"]["job_id"]
    result = b"r" * 2_000
    refused = hub.http.put(
        f"{API}/worker/jobs/{job_id}/result",
        content=result,
        headers={
            **hub.auth(hub.worker.token),
            "X-Tunehive-Sha256": hashlib.sha256(result).hexdigest(),
        },
    )
    assert (refused.status_code, refused.json()["key"]) == (413, "hub.quota_exceeded")
    small = b"r" * 500
    stored = hub.http.put(
        f"{API}/worker/jobs/{job_id}/result",
        content=small,
        headers={
            **hub.auth(hub.worker.token),
            "X-Tunehive-Sha256": hashlib.sha256(small).hexdigest(),
        },
    )
    assert stored.status_code == 200
    usage = UsageStore(hub.store)
    assert usage.used(hub.ayse.user_id) == len(data) + len(small)


def test_old_hub_databases_count_what_the_registry_and_jobs_recorded() -> None:
    with HubStore(":memory:") as store:
        jobs = JobStore(store)
        UsageStore(store)
        user = store.create_user("Ayşe")
        with store._lock, store._conn:
            store._conn.execute("DROP TABLE stored_files")  # as before quotas
            store._conn.execute(
                "INSERT INTO jobs (job_id, actor, assistant_id, run_id, state, training, "
                "created_at, result_sha256, result_bytes) VALUES "
                "('j_1', ?, 'support', 'r1', 'finished', '{}', ?, ?, 1234)",
                (user.user_id, T0.isoformat(), "a" * 64),
            )
        assert jobs.get_job("j_1") is not None  # a well-formed job
        usage = UsageStore(store)
        assert usage.used(user.user_id) == 1234
        assert usage.size_of("results/j_1.zip") == 1234


# --- request sizes ---------------------------------------------------------------------


def _body_routes(app: Any) -> list[tuple[str, str]]:
    routes = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in (route.methods or set()) & {"POST", "PUT", "PATCH"}:
                path = route.path.replace("{", "").replace("}", "")
                routes.append((method, path))
    return routes


def test_every_endpoint_that_takes_a_body_has_a_maximum(make_hub: Any) -> None:
    hub = make_hub()
    routes = _body_routes(hub.app)
    assert len(routes) > 15  # the check sees the whole API
    for method, path in routes:
        upload = method == "PUT" and path.startswith(UPLOAD_PATHS)
        too_big = (UPLOAD_LIMIT if upload else MAX_REQUEST_BYTES) + 1
        response = hub.http.request(
            method,
            path,
            content=b"{",
            headers={**hub.auth(hub.ayse.token), "Content-Length": str(too_big)},
        )
        assert response.status_code == 413, (method, path)


def test_bodies_without_a_length_are_cut_off_too(make_hub: Any) -> None:
    hub = make_hub()

    def chunks() -> Iterator[bytes]:
        for _ in range(3):
            yield b" " * (MAX_REQUEST_BYTES // 2)

    response = hub.http.post(f"{API}/events", content=chunks(), headers=hub.auth(hub.ayse.token))
    assert response.status_code == 413


# --- sizes on the command line ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "size"),
    [("0", 0), ("500MB", 500 * 1024**2), ("50GB", 50 * 1024**3), ("2.5 GiB", int(2.5 * 1024**3))],
)
def test_sizes_are_read(text: str, size: int) -> None:
    assert parse_size(text) == size


@pytest.mark.parametrize("text", ["", "GB", "-1GB", "1XB", "nan", "inf", "1e400GB", "12 parsecs"])
def test_bad_sizes_are_refused(text: str) -> None:
    with pytest.raises(ValueError, match="size"):
        parse_size(text)


def test_sizes_are_shown_for_people() -> None:
    assert (format_size(512), format_size(1536), format_size(3 * 1024**3)) == (
        "512 B",
        "1.5 KiB",
        "3.0 GiB",
    )


def test_a_flood_of_refusals_is_logged_once_without_the_token(
    make_hub: Any, caplog: pytest.LogCaptureFixture
) -> None:
    hub = make_hub(events=Rate(per_minute=1, burst=1))
    with caplog.at_level("WARNING", logger="tunehive.hub"):
        for _ in range(5):
            hub.post_events(hub.ayse.token)
    warnings = [r.getMessage() for r in caplog.records if "rate limit" in r.getMessage()]
    assert warnings == [f"rate limit: {hub.ayse.user_id} has to wait (events)"]
    assert hub.ayse.token not in caplog.text
