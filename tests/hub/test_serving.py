"""Answering with published versions: the OpenAI-compatible API, feedback and Chat."""

import re
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tunehive.core.assistants.project import Project
from tunehive.core.errors import TunehiveError
from tunehive.core.sync.client import HubClient
from tunehive.core.sync.connection import HubConnection
from tunehive.core.sync.registry import submit_version
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.serving import unpack_for_serving
from tunehive.hub.store import HubStore
from tunehive.protocol.serving import GenerateRequest, GenerateResult

API = "/api/v1"
MakeVersion = Callable[..., str]


class FakeServing:
    """Answers without a model, and remembers what it was asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, GenerateRequest]] = []
        self.fail = False

    def answer(
        self, assistant_id: str, version_id: str, package: Path, request: GenerateRequest
    ) -> GenerateResult:
        if self.fail:
            raise TunehiveError("serving.unavailable")
        assert package.is_file()
        self.calls.append((assistant_id, version_id, request))
        return GenerateResult(
            text="En fazla 10 bar.", prompt_tokens=12, completion_tokens=5, finish_reason="stop"
        )

    def stop(self) -> None:
        pass


class Team:
    def __init__(self, tmp_path: Path, make_version: MakeVersion) -> None:
        self.store = HubStore(":memory:")
        self.files = FileStore(tmp_path / "files")
        self.serving = FakeServing()
        self.http = TestClient(create_app(self.store, files=self.files, serving=self.serving))
        self.builder = self.store.create_user("Ayşe", role="builder")
        self.reviewer = self.store.create_user("Rıza", role="reviewer")
        self.member = self.store.create_user("Mehmet", role="member")
        project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
        with project.event_log() as log:
            project.create_assistant("Bakım asistanı", actor="u_local", sink=log.record)
        self.assistant_id = project.list_assistants()[0].assistant_id
        self.version_id = make_version(project, self.assistant_id, 1, b"weights")
        submit_version(self.client(self.builder.token), project, self.assistant_id, "v1")

    def client(self, token: str) -> HubClient:
        return HubClient(HubConnection(url="http://testserver", token=token), http=self.http)

    def publish(self) -> None:
        reviewer = self.client(self.reviewer.token)
        reviewer.review_version(self.assistant_id, "v1", approve=True)
        reviewer.publish_version(self.assistant_id, "v1")

    def auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def ask(self, token: str, question: str = "Basınç kaç bar?", **extra: object) -> Any:
        return self.http.post(
            "/v1/chat/completions",
            json={
                "model": self.assistant_id,
                "messages": [{"role": "user", "content": question}],
                **extra,
            },
            headers=self.auth(token),
        )


@pytest.fixture
def team(tmp_path: Path, make_version: MakeVersion) -> Iterator[Team]:
    team = Team(tmp_path, make_version)
    yield team
    team.store.close()


def test_only_published_assistants_answer(team: Team) -> None:
    models = team.http.get("/v1/models", headers=team.auth(team.member.token)).json()
    assert models == {"object": "list", "data": []}
    unpublished = team.ask(team.member.token)
    assert unpublished.status_code == 404
    assert unpublished.json()["key"] == "registry.nothing_published"

    team.publish()
    models = team.http.get("/v1/models", headers=team.auth(team.member.token)).json()
    assert [(m["id"], m["name"], m["version_id"]) for m in models["data"]] == [
        (team.assistant_id, "Bakım asistanı", "v1")
    ]


def test_a_member_asks_and_rates_an_answer(team: Team) -> None:
    team.publish()
    response = team.ask(team.member.token, temperature=0, max_tokens=64, top_p=0.9, user="x")
    body = response.json()
    assert response.status_code == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "En fazla 10 bar."}
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    assert body["tunehive"] == {
        "assistant_id": team.assistant_id,
        "version_id": "v1",
        "sources": [],
    }
    assistant_id, version_id, request = team.serving.calls[0]
    assert (assistant_id, version_id, request.max_new_tokens) == (team.assistant_id, "v1", 64)

    rated = team.http.post(
        f"{API}/feedback",
        json={"completion_id": body["id"], "rating": "down", "comment": "Birim yanlış."},
        headers=team.auth(team.member.token),
    )
    assert rated.status_code == 204
    event = [e.event for e in team.store.events_after(0, 100)][-1]
    assert event.type == "feedback.received"
    assert (event.actor, event.version_id) == (team.member.user_id, "v1")
    assert event.payload.model_dump() == {"rating": "down", "has_comment": True}
    assert "Birim" not in event.model_dump_json() and "bar" not in event.model_dump_json()

    listing = team.http.get(
        f"{API}/feedback",
        params={"assistant_id": team.assistant_id},
        headers=team.auth(team.builder.token),
    ).json()["items"]
    assert [(i["question"], i["answer"], i["rating"], i["comment"]) for i in listing] == [
        ("Basınç kaç bar?", "En fazla 10 bar.", "down", "Birim yanlış.")
    ]
    hidden = team.http.get(f"{API}/feedback", headers=team.auth(team.member.token))
    assert hidden.status_code == 403  # questions and answers: the builders' material


def test_only_the_asker_rates_an_answer(team: Team) -> None:
    team.publish()
    completion = team.ask(team.member.token).json()["id"]
    other = team.http.post(
        f"{API}/feedback",
        json={"completion_id": completion, "rating": "up"},
        headers=team.auth(team.builder.token),
    )
    assert other.status_code == 404


def test_requests_are_checked(team: Team) -> None:
    team.publish()
    assert team.ask(team.member.token, stream=True).json()["key"] == "serving.no_stream"
    too_long = team.ask(team.member.token, max_tokens=100_000)
    assert too_long.status_code == 422
    bad_role = team.http.post(
        "/v1/chat/completions",
        json={"model": team.assistant_id, "messages": [{"role": "tool", "content": "x"}]},
        headers=team.auth(team.member.token),
    )
    assert bad_role.status_code == 422
    anonymous = team.http.post("/v1/chat/completions", json={"model": "x", "messages": []})
    assert anonymous.status_code == 401
    team.serving.fail = True
    failed = team.ask(team.member.token)
    assert (failed.status_code, failed.json()["key"]) == (503, "serving.unavailable")


def test_without_serving_the_api_says_so(tmp_path: Path) -> None:
    with HubStore(":memory:") as store:
        user = store.create_user("A")
        http = TestClient(create_app(store, files=FileStore(tmp_path / "f")))
        answer = http.post(
            "/v1/chat/completions",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {user.token}"},
        )
        assert (answer.status_code, answer.json()["key"]) == (503, "serving.off")


def test_the_chat_page_is_locked_down(team: Team) -> None:
    page = team.http.get("/chat")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]
    assert page.headers["X-Content-Type-Options"] == "nosniff"
    assert '<script src="/chat/app.js"' in page.text
    assert not re.search(r"<script>(?!</script>)", page.text)  # no inline scripts
    script = team.http.get("/chat/app.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert ".innerHTML" not in script.text  # answers are shown as text only
    logo = team.http.get("/chat/logo.svg")
    assert logo.headers["content-type"] == "image/svg+xml"
    assert "<script" not in logo.text
    assert team.http.get("/chat/secrets.txt").status_code == 404
    assert team.http.get("/chat/../hub.sqlite").status_code == 404


def test_only_the_adapter_and_record_are_unpacked_for_serving(tmp_path: Path) -> None:
    package = tmp_path / "p.zip"
    with zipfile.ZipFile(package, "w") as zipped:
        zipped.writestr("version.json", "{}")
        zipped.writestr("adapter/adapter_model.safetensors", "w")
        zipped.writestr("eval_report.json", "{}")
        zipped.writestr("../escape.txt", "x")
    target = tmp_path / "out"
    unpack_for_serving(package, target)
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert files == [".unpacked", "adapter/adapter_model.safetensors", "version.json"]
    assert not (tmp_path / "escape.txt").exists()
