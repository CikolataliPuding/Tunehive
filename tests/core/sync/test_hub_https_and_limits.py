"""Clients and the Hub's limits and HTTPS: slowing down on 429, verifying certificates,
and the organization's own CA kept next to the token."""

import os
import ssl
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from tunehive.core.errors import MESSAGES, TunehiveError
from tunehive.core.eventlog.store import EventLog
from tunehive.core.sync.client import HubClient, HubRateLimitedError, WorkerClient, flush
from tunehive.core.sync.connection import (
    CA_FILE,
    HubConnection,
    ca_context,
    install_ca_bundle,
    load_connection,
    save_connection,
)
from tunehive.hub.app import create_app
from tunehive.hub.jobs import JobStore
from tunehive.hub.limits import HubLimits, Rate
from tunehive.hub.store import HubStore
from tunehive.protocol.events import AssistantCreated, AssistantCreatedPayload

TEST_CA = Path(__file__).parents[2] / "fixtures" / "tls" / "test-ca.pem"
URL = "http://testserver"
HTTPS_URL = "https://hub.example.test"
TOKEN = "thub_whatever1"


@pytest.fixture
def store() -> Iterator[HubStore]:
    with HubStore(":memory:") as store:
        yield store


def created(i: int) -> AssistantCreated:
    return AssistantCreated(
        actor="u_local", assistant_id=f"a{i}", payload=AssistantCreatedPayload(name=f"A{i}")
    )


def slow_hub(store: HubStore) -> TestClient:
    """A Hub that takes one batch of events a minute."""
    return TestClient(create_app(store, limits=HubLimits(events=Rate(per_minute=1, burst=1))))


def test_a_rate_limited_client_is_told_how_long_to_wait(store: HubStore, tmp_path: Path) -> None:
    user = store.create_user("Ayşe")
    client = HubClient(HubConnection(url=URL, token=user.token), http=slow_hub(store))
    with EventLog(tmp_path / "events.sqlite") as log:
        log.record(created(1))
        assert flush(log, client) == 1
        log.record(created(2))
        with pytest.raises(HubRateLimitedError) as caught:
            flush(log, client)
        assert caught.value.key == "hub.rate_limited"
        assert caught.value.retry_after == 60
        assert len(log.unsynced()) == 1  # kept for later: the offline queue


def test_a_worker_waits_out_the_limit_instead_of_failing(store: HubStore) -> None:
    worker = JobStore(store).create_worker("GPU")
    clock = [0.0]
    limits = HubLimits(events=Rate(per_minute=60, burst=1))
    http = TestClient(create_app(store, limits=limits, rate_clock=lambda: clock[0]))
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        clock[0] += seconds

    client = WorkerClient(HubConnection(url=URL, token=worker.token), http=http, sleep=sleep)
    for _ in range(2):  # no such job: 404s, but each one counts
        with pytest.raises(TunehiveError, match="no such item"):
            client.push_events("j_nope", [])
    assert waits == [1]  # the second waited a second, then went through
    client.max_rate_wait = 0  # a client that doesn't wait gets the 429 at once
    with pytest.raises(HubRateLimitedError):
        client.push_events("j_nope", [])


def test_a_worker_retries_after_the_wait() -> None:
    answers = iter([429, 429, 200])
    waits: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        status = next(answers)
        if status == 429:
            return httpx2.Response(429, headers={"Retry-After": "7"}, json={"key": "x"})
        return httpx2.Response(200, json={"accepted": 0, "duplicates": 0, "last_seq": None})

    http = httpx2.Client(base_url=URL, transport=httpx2.MockTransport(handler))
    client = WorkerClient(
        HubConnection(url=URL, token="thubw_whatever1"), http=http, sleep=waits.append
    )
    assert client.push_events("j_1", []).accepted == 0
    assert waits == [7, 7]


@pytest.mark.parametrize(("header", "seconds"), [("5", 5), ("", 30), ("soon", 30), ("0", 1)])
def test_retry_after_is_read_carefully(header: str, seconds: int) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, headers={"Retry-After": header})

    http = httpx2.Client(base_url=URL, transport=httpx2.MockTransport(handler))
    client = HubClient(HubConnection(url=URL, token=TOKEN), http=http)
    with pytest.raises(HubRateLimitedError) as caught:
        client.me()
    assert caught.value.retry_after == seconds


def test_quota_errors_reach_the_user_as_a_plain_message() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(413, json={"key": "hub.quota_exceeded", "message": "x"})

    http = httpx2.Client(base_url=URL, transport=httpx2.MockTransport(handler))
    client = HubClient(HubConnection(url=URL, token=TOKEN), http=http)
    with pytest.raises(TunehiveError) as caught:
        client.me()
    assert caught.value.key == "hub.quota_exceeded"
    assert "storage space" in MESSAGES[caught.value.key]


# --- HTTPS ----------------------------------------------------------------------------


def test_an_unverifiable_certificate_has_its_own_message() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        try:
            raise ssl.SSLCertVerificationError("self-signed certificate")
        except ssl.SSLCertVerificationError as exc:
            raise httpx2.ConnectError("TLS failed", request=request) from exc

    http = httpx2.Client(base_url=URL, transport=httpx2.MockTransport(handler))
    client = HubClient(HubConnection(url=URL, token=TOKEN), http=http)
    with pytest.raises(TunehiveError) as caught:
        client.me()
    assert caught.value.key == "hub.certificate_invalid"


def test_other_connection_failures_stay_unreachable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    http = httpx2.Client(base_url=URL, transport=httpx2.MockTransport(handler))
    client = HubClient(HubConnection(url=URL, token=TOKEN), http=http)
    with pytest.raises(TunehiveError) as caught:
        client.me()
    assert caught.value.key == "hub.unreachable"


def test_https_is_verified_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    real = httpx2.Client

    def spy(**kwargs: object) -> httpx2.Client:
        seen.update(kwargs)
        return real(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx2, "Client", spy)
    HubClient(HubConnection(url=HTTPS_URL, token=TOKEN)).close()
    assert seen.get("verify", True) is True


def test_a_custom_ca_is_the_only_one_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    real = httpx2.Client

    def spy(**kwargs: object) -> httpx2.Client:
        seen.update(kwargs)
        return real(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx2, "Client", spy)
    connection = HubConnection(url=HTTPS_URL, token=TOKEN, ca_bundle=str(TEST_CA))
    HubClient(connection).close()
    context = seen["verify"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    subjects = [str(ca["subject"]) for ca in context.get_ca_certs()]
    assert len(subjects) == 1
    assert "Tunehive Test CA" in subjects[0]


def test_a_missing_or_broken_ca_never_turns_verification_off(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pem"
    broken.write_text("-----BEGIN CERTIFICATE-----\nnot a certificate\n", encoding="utf-8")
    for path in (tmp_path / "missing.pem", broken):
        connection = HubConnection(url=HTTPS_URL, token=TOKEN, ca_bundle=str(path))
        with pytest.raises(TunehiveError) as caught:
            HubClient(connection)
        assert caught.value.key == "hub.ca_bundle_invalid"


def test_the_ca_is_kept_next_to_the_token(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installed = install_ca_bundle(TEST_CA, home)
    assert installed == home / CA_FILE
    assert ca_context(installed).get_ca_certs() == ca_context(TEST_CA).get_ca_certs()
    assert ca_context(installed).get_ca_certs()
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(installed).st_mode) & 0o077 == 0
    assert install_ca_bundle(installed, home) == installed  # already there
    connection = HubConnection(url="https://hub.test", token=TOKEN, ca_bundle=str(installed))
    save_connection(connection, home)
    assert load_connection(home) == connection


def test_the_ca_path_must_be_absolute() -> None:
    with pytest.raises(ValueError, match="absolute"):
        HubConnection(url="https://hub.test", token=TOKEN, ca_bundle="ca.pem")


def test_a_huge_file_is_not_a_ca(tmp_path: Path) -> None:
    huge = tmp_path / "huge.pem"
    huge.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(TunehiveError, match="CA certificate"):
        ca_context(huge)
