"""Remote training on the Hub: workers, the job queue, uploads and results."""

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.jobs import JobStore
from tunehive.hub.store import HubStore
from tunehive.protocol.events import (
    Event,
    TrainingFinished,
    TrainingFinishedPayload,
    TrainingProgress,
    TrainingProgressPayload,
    dump_event,
)

API = "/api/v1"
T0 = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
DATA = b'{"instruction": "Basin\\u00e7?", "output": "10 bar"}\n'
DATA_SHA = hashlib.sha256(DATA).hexdigest()
HELLO = {"hardware": {"device": "cuda", "device_name": "RTX 4090", "total_memory_bytes": 24}}


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


class Hub:
    """A Hub with an admin, a second user and one worker, ready for requests."""

    def __init__(self, tmp_path: Path) -> None:
        self.clock = Clock()
        self.store = HubStore(":memory:")
        self.files = FileStore(tmp_path / "files", max_bytes=10_000)
        self.http = TestClient(
            create_app(self.store, self.clock, files=self.files, upload_limit=10_000)
        )
        self.admin = self.store.create_user("Admin", is_admin=True)
        self.ayse = self.store.create_user("Ayşe")
        self.ali = self.store.create_user("Ali")
        self.worker = JobStore(self.store).create_worker("GPU server")

    def user(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def upload(self, token: str, data: bytes = DATA, sha: str = DATA_SHA) -> Any:
        return self.http.put(
            f"{API}/datasets/{sha}",
            content=data,
            headers={**self.user(token), "X-Tunehive-Suffix": ".jsonl"},
        )

    def submit(self, token: str, run_id: str = "r1", **extra: Any) -> Any:
        request = {
            "assistant_id": "support",
            "run_id": run_id,
            "training": {
                "model": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
                "dataset_name": "bakim",
                "dataset_sha256": DATA_SHA,
                "dataset_suffix": ".jsonl",
                "max_length": 1024,
            },
            **extra,
        }
        return self.http.post(f"{API}/jobs", json=request, headers=self.user(token))

    def as_worker(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {**self.user(self.worker.token), **kwargs.pop("headers", {})}
        return self.http.request(method, f"{API}{path}", headers=headers, **kwargs)


@pytest.fixture
def hub(tmp_path: Path) -> Iterator[Hub]:
    hub = Hub(tmp_path)
    yield hub
    hub.store.close()


def events_body(*events: Event) -> dict[str, Any]:
    return {"events": [json.loads(dump_event(e)) for e in events]}


def progress(step: int, run_id: str = "r1", assistant_id: str = "support") -> TrainingProgress:
    return TrainingProgress(
        actor="u_forged",
        assistant_id=assistant_id,
        run_id=run_id,
        payload=TrainingProgressPayload(
            step=step, total_steps=100, epoch=0.1, loss=1.5, eta_seconds=600
        ),
    )


def queued_and_claimed(hub: Hub) -> dict[str, Any]:
    assert hub.upload(hub.ayse.token).status_code == 200
    job = hub.submit(hub.ayse.token).json()
    claimed = hub.as_worker("POST", "/worker/claim")
    assert claimed.status_code == 200
    assert claimed.json()["job"]["job_id"] == job["job_id"]
    return dict(claimed.json())


# --- datasets --------------------------------------------------------------------------


def test_datasets_are_stored_once_by_content_hash(hub: Hub) -> None:
    status = hub.http.get(
        f"{API}/datasets/{DATA_SHA}", params={"suffix": ".jsonl"}, headers=hub.user(hub.ali.token)
    )
    assert status.json() == {"sha256": DATA_SHA, "present": False}
    assert hub.upload(hub.ali.token).json() == {"sha256": DATA_SHA, "present": True}
    assert hub.files.dataset_path(DATA_SHA, ".jsonl").read_bytes() == DATA
    assert hub.upload(hub.ayse.token).status_code == 200  # already there: nothing to do


def test_uploads_are_checked(hub: Hub) -> None:
    wrong = hub.upload(hub.ali.token, data=b"something else")
    assert (wrong.status_code, wrong.json()["key"]) == (422, "job.dataset_mismatch")
    assert not hub.files.has_dataset(DATA_SHA, ".jsonl")
    big = hub.upload(hub.ali.token, data=b"x" * 20_000)
    assert big.status_code == 413
    assert list((hub.files.root / "incoming").iterdir()) == []
    anonymous = hub.http.put(f"{API}/datasets/{DATA_SHA}", content=DATA)
    assert anonymous.status_code == 401
    other_suffix = hub.http.put(
        f"{API}/datasets/{DATA_SHA}",
        content=DATA,
        headers={**hub.user(hub.ali.token), "X-Tunehive-Suffix": ".py"},
    )
    assert other_suffix.status_code == 422


def test_normal_requests_keep_the_small_limit(hub: Hub) -> None:
    hub.upload(hub.ayse.token)
    huge = hub.submit(hub.ayse.token, worker_id="w_" + "x" * 3_000_000)
    assert huge.status_code == 413


# --- jobs ------------------------------------------------------------------------------


def test_a_job_needs_its_dataset_and_a_new_run(hub: Hub) -> None:
    missing = hub.submit(hub.ayse.token)
    assert (missing.status_code, missing.json()["key"]) == (409, "job.dataset_mismatch")
    hub.upload(hub.ayse.token)
    job = hub.submit(hub.ayse.token)
    assert job.status_code == 201
    assert job.json()["state"] == "queued"
    assert job.json()["actor"] == hub.ayse.user_id
    assert hub.submit(hub.ayse.token).status_code == 409  # the same run twice
    unknown = hub.submit(hub.ayse.token, run_id="r2", worker_id="w_nobody")
    assert unknown.status_code == 404


def test_paths_are_not_accepted_as_model_ids(hub: Hub) -> None:
    hub.upload(hub.ayse.token)
    request = {
        "assistant_id": "support",
        "run_id": "r1",
        "training": {
            "model": {"model_id": "C:\\Users\\ayse\\models\\qwen"},
            "dataset_sha256": DATA_SHA,
            "dataset_suffix": ".jsonl",
        },
    }
    answer = hub.http.post(f"{API}/jobs", json=request, headers=hub.user(hub.ayse.token))
    assert answer.status_code == 422


def test_jobs_are_private_to_their_owner_and_admins(hub: Hub) -> None:
    hub.upload(hub.ayse.token)
    job_id = hub.submit(hub.ayse.token).json()["job_id"]
    assert hub.http.get(f"{API}/jobs/{job_id}", headers=hub.user(hub.ali.token)).status_code == 404
    assert (
        hub.http.post(f"{API}/jobs/{job_id}/cancel", headers=hub.user(hub.ali.token)).status_code
        == 404
    )
    assert (
        hub.http.get(f"{API}/jobs/{job_id}", headers=hub.user(hub.admin.token)).status_code == 200
    )
    mine = hub.http.get(f"{API}/jobs", headers=hub.user(hub.ali.token)).json()["jobs"]
    assert mine == []
    everyone = hub.http.get(
        f"{API}/jobs", params={"all": "true"}, headers=hub.user(hub.admin.token)
    ).json()["jobs"]
    assert [j["job_id"] for j in everyone] == [job_id]
    by_run = hub.http.get(f"{API}/runs/r1/job", headers=hub.user(hub.ayse.token))
    assert by_run.json()["job_id"] == job_id


def test_user_tokens_are_not_worker_tokens(hub: Hub) -> None:
    as_user = hub.http.post(f"{API}/worker/claim", headers=hub.user(hub.admin.token))
    assert as_user.status_code == 401
    as_worker = hub.http.get(f"{API}/jobs", headers=hub.user(hub.worker.token))
    assert as_worker.status_code == 401


def test_a_worker_trains_a_job_end_to_end(hub: Hub) -> None:
    claimed = queued_and_claimed(hub)
    job_id = claimed["job"]["job_id"]
    assert claimed["training"]["max_length"] == 1024
    assert claimed["job"]["state"] == "running"
    assert hub.as_worker("POST", "/worker/claim").status_code == 204  # one job at a time

    dataset = hub.as_worker("GET", f"/worker/jobs/{job_id}/dataset")
    assert dataset.content == DATA

    sent = hub.as_worker("POST", f"/worker/jobs/{job_id}/events", json=events_body(progress(10)))
    assert sent.json()["accepted"] == 1
    info = hub.http.get(f"{API}/jobs/{job_id}", headers=hub.user(hub.ayse.token)).json()
    assert info["progress"] == {"step": 10, "total_steps": 100, "loss": 1.5, "eta_seconds": 600.0}
    assert info["worker_name"] == "GPU server"

    page = hub.http.get(f"{API}/jobs/{job_id}/events", headers=hub.user(hub.ayse.token)).json()
    assert [e["event"]["actor"] for e in page["events"]] == [hub.ayse.user_id]  # not forged
    team = hub.http.get(f"{API}/team", headers=hub.user(hub.ali.token)).json()
    ayse = next(m for m in team["members"] if m["user_id"] == hub.ayse.user_id)
    assert ayse["current_run"]["run_id"] == "r1"  # remote runs show in the team panel
    assert ayse["current_run"]["worker_name"] == "GPU server"  # and where they run

    result = b"PK fake zip"
    sha = hashlib.sha256(result).hexdigest()
    upload = hub.as_worker(
        "PUT",
        f"/worker/jobs/{job_id}/result",
        content=result,
        headers={"X-Tunehive-SHA256": sha},
    )
    assert upload.json()["result_sha256"] == sha
    finished = TrainingFinished(
        actor="x",
        assistant_id="support",
        run_id="r1",
        payload=TrainingFinishedPayload(final_loss=0.5, total_steps=100, duration_seconds=60),
    )
    hub.as_worker("POST", f"/worker/jobs/{job_id}/events", json=events_body(finished))
    done = hub.as_worker("POST", f"/worker/jobs/{job_id}/update", json={"state": "finished"})
    assert done.json()["state"] == "finished"
    again = hub.as_worker("POST", f"/worker/jobs/{job_id}/update", json={"state": "failed"})
    assert again.status_code == 409

    download = hub.http.get(f"{API}/jobs/{job_id}/result", headers=hub.user(hub.ayse.token))
    assert download.content == result
    assert download.headers["X-Tunehive-SHA256"] == sha
    assert hub.as_worker("POST", "/worker/claim").status_code == 204  # nothing left


def test_workers_only_report_their_own_runs(hub: Hub) -> None:
    job_id = queued_and_claimed(hub)["job"]["job_id"]
    other_run = hub.as_worker(
        "POST", f"/worker/jobs/{job_id}/events", json=events_body(progress(1, run_id="r9"))
    )
    assert other_run.status_code == 422
    other_assistant = hub.as_worker(
        "POST",
        f"/worker/jobs/{job_id}/events",
        json=events_body(progress(1, assistant_id="hr")),
    )
    assert other_assistant.status_code == 422
    second = JobStore(hub.store).create_worker("Other server")
    foreign = hub.http.get(f"{API}/worker/jobs/{job_id}/dataset", headers=hub.user(second.token))
    assert foreign.status_code == 404


def test_cancelling_a_queued_job_ends_its_run(hub: Hub) -> None:
    hub.upload(hub.ayse.token)
    job_id = hub.submit(hub.ayse.token).json()["job_id"]
    cancelled = hub.http.post(f"{API}/jobs/{job_id}/cancel", headers=hub.user(hub.ayse.token))
    assert cancelled.json()["state"] == "cancelled"
    page = hub.http.get(f"{API}/jobs/{job_id}/events", headers=hub.user(hub.ayse.token)).json()
    assert [e["event"]["type"] for e in page["events"]] == ["training.cancelled"]
    assert hub.as_worker("POST", "/worker/claim").status_code == 204


def test_cancelling_a_running_job_tells_its_worker(hub: Hub) -> None:
    job_id = queued_and_claimed(hub)["job"]["job_id"]
    assert hub.as_worker("POST", "/worker/heartbeat", json=HELLO).json() == {"cancel_job_ids": []}
    info = hub.http.post(f"{API}/jobs/{job_id}/cancel", headers=hub.user(hub.ayse.token)).json()
    assert (info["state"], info["cancel_requested"]) == ("running", True)
    tick = hub.as_worker("POST", "/worker/heartbeat", json=HELLO).json()
    assert tick == {"cancel_job_ids": [job_id]}
    hub.as_worker("POST", f"/worker/jobs/{job_id}/update", json={"state": "cancelled"})
    page = hub.http.get(f"{API}/jobs/{job_id}/events", headers=hub.user(hub.ayse.token)).json()
    assert page["events"][-1]["event"]["type"] == "training.cancelled"


def test_a_silent_worker_fails_its_job(hub: Hub) -> None:
    job_id = queued_and_claimed(hub)["job"]["job_id"]
    hub.as_worker("POST", f"/worker/jobs/{job_id}/events", json=events_body(progress(40)))
    hub.clock.now = T0 + timedelta(minutes=10)
    info = hub.http.get(f"{API}/jobs/{job_id}", headers=hub.user(hub.ayse.token)).json()
    assert (info["state"], info["error_code"]) == ("failed", "job.worker_lost")
    page = hub.http.get(f"{API}/jobs/{job_id}/events", headers=hub.user(hub.ayse.token)).json()
    last = page["events"][-1]["event"]
    assert last["type"] == "training.failed"
    assert last["payload"] == {"error_code": "job.worker_lost", "step": 40}


def test_worker_list_shows_hardware_and_queue(hub: Hub) -> None:
    hub.as_worker("POST", "/worker/heartbeat", json=HELLO)
    hub.upload(hub.ayse.token)
    hub.submit(hub.ayse.token)
    workers = hub.http.get(f"{API}/workers", headers=hub.user(hub.ali.token)).json()
    assert workers[0]["name"] == "GPU server"
    assert workers[0]["online"] is True
    assert workers[0]["hardware"]["device_name"] == "RTX 4090"
    assert workers[0]["queued_jobs"] == 1
    hub.clock.now = T0 + timedelta(minutes=5)
    assert (
        hub.http.get(f"{API}/workers", headers=hub.user(hub.ali.token)).json()[0]["online"] is False
    )


def test_only_admins_register_workers(hub: Hub) -> None:
    denied = hub.http.post(f"{API}/workers", json={"name": "x"}, headers=hub.user(hub.ali.token))
    assert denied.status_code == 403
    created = hub.http.post(
        f"{API}/workers", json={"name": "Lab GPU"}, headers=hub.user(hub.admin.token)
    )
    assert created.status_code == 201
    assert created.json()["token"].startswith("thub_w_")
    token = created.json()["token"]
    assert (
        hub.http.post(f"{API}/worker/heartbeat", json=HELLO, headers=hub.user(token)).status_code
        == 200
    )
    stored = hub.store._conn.execute("SELECT token_hash FROM workers").fetchall()
    assert all(token not in row[0] for row in stored)


def test_without_a_file_folder_remote_training_is_off(tmp_path: Path) -> None:
    with HubStore(":memory:") as store:
        user = store.create_user("Ayşe")
        http = TestClient(create_app(store))
        answer = http.get(
            f"{API}/datasets/{DATA_SHA}",
            params={"suffix": ".jsonl"},
            headers={"Authorization": f"Bearer {user.token}"},
        )
        assert answer.status_code == 404


def test_a_worker_back_from_sleep_is_told_to_stop(hub: Hub) -> None:
    job_id = queued_and_claimed(hub)["job"]["job_id"]
    hub.clock.now = T0 + timedelta(minutes=10)  # the server slept; the Hub gave up on it
    hub.http.get(f"{API}/jobs/{job_id}", headers=hub.user(hub.ayse.token))
    late = hub.as_worker("POST", f"/worker/jobs/{job_id}/events", json=events_body(progress(9)))
    assert (late.status_code, late.json()["key"]) == (409, "hub.conflict")
    hello = {**HELLO, "running_job_id": job_id}
    tick = hub.as_worker("POST", "/worker/heartbeat", json=hello).json()
    assert tick == {"cancel_job_ids": [job_id]}
    page = hub.http.get(f"{API}/jobs/{job_id}/events", headers=hub.user(hub.ayse.token)).json()
    assert [e["event"]["type"] for e in page["events"]] == ["training.failed"]


def test_validation_results_of_a_job_are_accepted(hub: Hub) -> None:
    from tunehive.protocol.events import EvaluationDone, EvaluationDonePayload

    job_id = queued_and_claimed(hub)["job"]["job_id"]
    validated = EvaluationDone(
        actor="x",
        assistant_id="support",
        run_id="r1",
        payload=EvaluationDonePayload(metrics={"val_loss": 1.2, "step": 10}),
    )
    sent = hub.as_worker("POST", f"/worker/jobs/{job_id}/events", json=events_body(validated))
    assert sent.json()["accepted"] == 1
