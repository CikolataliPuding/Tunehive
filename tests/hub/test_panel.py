"""Tunehive Panel: the phone app's files, its two read endpoints and the origin allow-list."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tunehive.hub.app import PANEL_DIR, check_panel_origin, create_app
from tunehive.hub.cli import main as hub_main
from tunehive.hub.store import HubStore
from tunehive.protocol.events import (
    AssistantCreated,
    AssistantCreatedPayload,
    Event,
    TrainingProgress,
    TrainingProgressPayload,
    dump_event,
)

API = "/api/v1"


@pytest.fixture
def store() -> Iterator[HubStore]:
    with HubStore(":memory:") as store:
        yield store


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def progress(step: int, run_id: str) -> TrainingProgress:
    return TrainingProgress(
        actor="x",
        assistant_id="lab",
        run_id=run_id,
        payload=TrainingProgressPayload(step=step, total_steps=10, loss=2.0 - step / 10),
    )


def test_the_panel_is_served_locked_down_and_installable(store: HubStore) -> None:
    client = TestClient(create_app(store))
    redirect = client.get("/panel", follow_redirects=False)
    assert redirect.status_code == 308
    assert redirect.headers["location"] == "/panel/"

    page = client.get("/panel/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    policy = page.headers["content-security-policy"]
    assert "script-src 'self'" in policy
    assert "connect-src 'self'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "<script>" not in page.text
    assert 'src="app.js"' in page.text

    manifest = client.get("/panel/manifest.webmanifest")
    assert manifest.headers["content-type"] == "application/manifest+json"
    icons = json.loads(manifest.text)["icons"]
    for icon in icons:
        assert client.get(f"/panel/{icon['src']}").status_code == 200
    assert client.get("/panel/sw.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/panel/logo.svg").headers["content-type"] == "image/svg+xml"
    # Fixed routes only: no request picks a file.
    assert client.get("/panel/../app.py").status_code == 404
    assert client.get("/panel/secrets.txt").status_code == 404


def test_every_panel_file_is_routed() -> None:
    from tunehive.hub.app import PANEL_FILES

    routed = set(PANEL_FILES)
    assert routed == {p.name for p in PANEL_DIR.iterdir() if p.is_file()}


def test_the_service_worker_never_caches_the_api() -> None:
    worker = (PANEL_DIR / "sw.js").read_text(encoding="utf-8")
    assert '"/api/"' in worker
    assert "url.origin !== self.location.origin" in worker


def test_latest_events_and_one_runs_events(store: HubStore) -> None:
    client = TestClient(create_app(store))
    token = store.create_user("Ayşe").token
    created = [
        AssistantCreated(actor="x", assistant_id=f"a{i}", payload=AssistantCreatedPayload(name="A"))
        for i in range(3)
    ]
    events: list[Event] = [*created, progress(1, "r1"), progress(1, "r2"), progress(2, "r1")]
    batch = {"events": [json.loads(dump_event(e)) for e in events]}
    client.post(f"{API}/events", json=batch, headers=auth(token))

    latest = client.get(f"{API}/events/latest?limit=2", headers=auth(token)).json()
    assert [e["seq"] for e in latest["events"]] == [5, 6]
    assert latest["next_after"] is None

    run = client.get(f"{API}/runs/r1/events", headers=auth(token)).json()
    assert [e["event"]["payload"]["step"] for e in run["events"]] == [1, 2]
    page = client.get(f"{API}/runs/r1/events?after=4&limit=1", headers=auth(token)).json()
    assert [e["seq"] for e in page["events"]] == [6]

    assert client.get(f"{API}/events/latest").status_code == 401
    assert client.get(f"{API}/runs/r1/events").status_code == 401
    assert client.get(f"{API}/runs/bad%20id/events", headers=auth(token)).status_code == 422
    assert client.get(f"{API}/events/latest?limit=999", headers=auth(token)).status_code == 422


def test_only_listed_origins_may_call_the_api_from_a_browser(store: HubStore) -> None:
    token = store.create_user("Ayşe").token
    preflight = {
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
    }

    closed = TestClient(create_app(store))
    response = closed.get(
        f"{API}/me", headers={**auth(token), "Origin": "https://panel.example.com"}
    )
    assert "access-control-allow-origin" not in response.headers

    client = TestClient(create_app(store, panel_origins=["https://panel.example.com"]))
    allowed = client.options(
        f"{API}/team", headers={**preflight, "Origin": "https://panel.example.com"}
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://panel.example.com"
    assert "access-control-allow-credentials" not in allowed.headers
    other = client.options(f"{API}/team", headers={**preflight, "Origin": "https://evil.example"})
    assert other.status_code == 400
    assert "access-control-allow-origin" not in other.headers

    me = client.get(f"{API}/me", headers={**auth(token), "Origin": "https://panel.example.com"})
    assert me.status_code == 200
    assert me.headers["access-control-allow-origin"] == "https://panel.example.com"


@pytest.mark.parametrize(
    "origin",
    [
        "https://panel.example.com",
        "https://tunehive.vercel.app",
        "https://hub.tail1234.ts.net:8443",
        "http://localhost:5173",
    ],
)
def test_panel_origins_that_are_accepted(origin: str) -> None:
    assert check_panel_origin(origin) == origin


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "http://panel.example.com",
        "https://panel.example.com/",
        "https://panel.example.com/path",
        "https://*.vercel.app",
        "https://user:pass@panel.example.com",
        "null",
        "https://Panel.Example.com",
    ],
)
def test_panel_origins_that_are_refused(origin: str) -> None:
    with pytest.raises(ValueError, match="not an https origin"):
        check_panel_origin(origin)
    with pytest.raises(ValueError):
        create_app(HubStore(":memory:"), panel_origins=[origin])


def test_serve_refuses_a_bad_panel_origin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "hub.sqlite")
    assert hub_main(["--db", db, "serve", "--panel-origin", "http://panel.example.com"]) == 2
    assert "--panel-origin" in capsys.readouterr().err


def test_the_static_build_has_the_app_and_hosted_headers(tmp_path: Path) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "build_panel.py"
    spec = importlib.util.spec_from_file_location("build_panel", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out = tmp_path / "panel"
    files = module.build(out)
    assert sorted(p.name for p in out.iterdir()) == sorted(files)
    config = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    headers = {h["key"]: h["value"] for h in config["headers"][0]["headers"]}
    policy = headers["Content-Security-Policy"]
    assert "connect-src https:" in policy
    assert "script-src 'self'" in policy
    assert "unsafe-inline" not in policy
    assert "frame-ancestors 'none'" in policy
    pages = (out / "_headers").read_text(encoding="utf-8")
    assert pages.startswith("/*\n")
    assert f"  Content-Security-Policy: {policy}\n" in pages
