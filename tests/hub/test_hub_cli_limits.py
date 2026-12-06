"""``tunehive-hub serve`` with HTTPS and limits, ``tunehive-hub usage``, and connecting
the clients to an https Hub with the organization's own CA."""

import hashlib
import io
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tunehive.cli import main as cli_main
from tunehive.core.identity import tunehive_home
from tunehive.core.sync import client as client_module
from tunehive.core.sync.connection import CA_FILE, load_connection
from tunehive.hub.app import create_app
from tunehive.hub.cli import main as hub_main
from tunehive.hub.files import FileStore
from tunehive.hub.store import HubStore

TEST_CA = Path(__file__).parents[1] / "fixtures" / "tls" / "test-ca.pem"


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What ``serve`` would hand to uvicorn (nothing is started)."""
    seen: dict[str, Any] = {}

    def run(app: Any, **kwargs: Any) -> None:
        seen["app"] = app
        seen.update(kwargs)

    import uvicorn

    from tunehive.core.jobs import awake

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(awake, "stay_awake", lambda reason: None)
    return seen


def serve(tmp_path: Path, *extra: str) -> int:
    return hub_main(["--db", str(tmp_path / "hub.sqlite"), "serve", *extra])


def test_serve_is_plain_http_by_default_and_warns_off_this_computer(
    tmp_path: Path, served: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert serve(tmp_path, "--host", "0.0.0.0") == 0
    assert served["ssl_certfile"] is None
    assert served["ssl_keyfile"] is None
    output = capsys.readouterr()
    assert "http://0.0.0.0:8765" in output.out
    assert "--certfile" in output.err


def test_serve_needs_both_certificate_and_key(
    tmp_path: Path, served: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert serve(tmp_path, "--certfile", str(TEST_CA)) == 2
    assert "go together" in capsys.readouterr().err
    assert served == {}


def test_serve_refuses_a_key_that_doesnt_fit(
    tmp_path: Path, served: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "key.pem"
    key.write_text("-----BEGIN PRIVATE KEY-----\nsecret\n", encoding="utf-8")
    assert serve(tmp_path, "--certfile", str(TEST_CA), "--keyfile", str(key)) == 2
    err = capsys.readouterr().err
    assert "can't be read" in err
    assert "secret" not in err
    assert served == {}


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl to make a key")
def test_serve_speaks_https_with_a_certificate(
    tmp_path: Path, served: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-newkey", "ec"),
            *("-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"),
            *("-keyout", str(key), "-out", str(cert), "-days", "1", "-subj", "/CN=localhost"),
        ],
        check=True,
        capture_output=True,
    )
    assert serve(tmp_path, "--host", "0.0.0.0", "--certfile", str(cert), "--keyfile", str(key)) == 0
    assert (served["ssl_certfile"], served["ssl_keyfile"]) == (str(cert), str(key))
    output = capsys.readouterr()
    assert "https://0.0.0.0:8765" in output.out
    assert "plain HTTP" not in output.err


def test_limits_come_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with HubStore(tmp_path / "hub.sqlite") as hub_store:
        token = hub_store.create_user("Ali").token
    statuses: list[int] = []

    def run(app: Any, **_kwargs: Any) -> None:  # while the Hub is "up"
        http = TestClient(app)
        auth = {"Authorization": f"Bearer {token}"}
        for _ in range(3):
            response = http.post("/api/v1/events", json={"events": []}, headers=auth)
            statuses.append(response.status_code)

    import uvicorn

    from tunehive.core.jobs import awake

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(awake, "stay_awake", lambda reason: None)
    assert serve(tmp_path, "--rate-events", "2", "--rate-chat", "0", "--quota", "1GB") == 0
    assert "no rate limit for chat" in capsys.readouterr().err
    assert statuses == [200, 200, 429]  # 2 a minute, a burst of 2


@pytest.mark.parametrize(
    "flags", [["--rate-events", "-1"], ["--rate-uploads", "nan"], ["--quota", "lots"]]
)
def test_bad_limits_are_refused(tmp_path: Path, served: dict[str, Any], flags: list[str]) -> None:
    with pytest.raises(SystemExit):
        serve(tmp_path, *flags)
    assert served == {}


def test_usage_shows_what_each_user_stores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "hub.sqlite"
    files = tmp_path / "files"
    with HubStore(db) as store:
        ayse = store.create_user("Ayşe")
        store.create_user("Ali")
        http = TestClient(create_app(store, files=FileStore(files)))
        data = b'{"a": 1}\n' * 100
        response = http.put(
            f"/api/v1/datasets/{hashlib.sha256(data).hexdigest()}",
            content=data,
            headers={"Authorization": f"Bearer {ayse.token}", "X-Tunehive-Suffix": ".jsonl"},
        )
        assert response.status_code == 200
    (files / "datasets" / "old.jsonl").write_bytes(b"x" * 2048)  # from before quotas

    assert hub_main(["--db", str(db), "usage", "--quota", "1GB"]) == 0
    out = capsys.readouterr().out
    assert "Quota per user: 1.0 GiB" in out
    lines = out.splitlines()
    assert "Ayşe" in lines[1]
    assert "900 B" in lines[1]
    assert "1 files" in lines[1]
    assert "Ali" in lines[2]
    assert "0 B" in lines[2]
    assert "Not counted for anyone" in out
    assert "2.0 KiB" in out
    assert ayse.token not in out


# --- clients with the organization's CA ------------------------------------------------


def test_hub_connect_keeps_the_ca_next_to_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HubStore(":memory:")
    user = store.create_user("Ayşe")
    app = create_app(store)
    used: list[Any] = []

    def trusting(url: str, timeout: float, ca: Any) -> TestClient:
        used.append(ca)
        return TestClient(app, base_url=url)

    monkeypatch.setattr(client_module, "open_http_trusting", trusting)
    monkeypatch.setattr("sys.stdin", io.StringIO(user.token + "\n"))
    url = "https://hub.example.test"
    assert cli_main(["hub", "connect", url, "--token-stdin", "--ca-bundle", str(TEST_CA)]) == 0
    assert used, "the CA was used to check the connection"
    connection = load_connection()
    assert connection is not None
    assert connection.ca_bundle == str(tunehive_home() / CA_FILE)
    assert "BEGIN CERTIFICATE" in (tunehive_home() / CA_FILE).read_text(encoding="ascii")
    assert user.token not in capsys.readouterr().out
    store.close()


def test_hub_connect_refuses_a_broken_ca_before_asking_for_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "ca.pem"
    broken.write_text("not a certificate", encoding="utf-8")
    monkeypatch.setattr("sys.stdin", io.StringIO("thub_never_read\n"))
    assert (
        cli_main(
            ["hub", "connect", "https://hub.test", "--token-stdin", "--ca-bundle", str(broken)]
        )
        == 1
    )
    assert "CA certificate file can't be used" in capsys.readouterr().err
    assert load_connection() is None
