"""The model registry: submitting packages, review, publication, rollback and roles."""

import sqlite3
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
from tunehive.core.sync.registry import build_package, submit_version
from tunehive.hub.app import create_app
from tunehive.hub.files import FileStore
from tunehive.hub.store import HubStore

API = "/api/v1"
MakeVersion = Callable[..., str]


class Team:
    def __init__(self, tmp_path: Path) -> None:
        self.store = HubStore(":memory:")
        self.files = FileStore(tmp_path / "files")
        self.http = TestClient(create_app(self.store, files=self.files))
        self.admin = self.store.create_user("Admin", role="admin")
        self.ayse = self.store.create_user("Ayşe", role="builder")
        self.rev = self.store.create_user("Reviewer", role="reviewer")
        self.member = self.store.create_user("Member", role="member")
        self.project = Project.init(tmp_path / "proj", name="Bakım", actor="u_local")
        with self.project.event_log() as log:
            self.project.create_assistant("Destek", actor="u_local", sink=log.record)
        self.tmp = tmp_path

    def client(self, token: str) -> HubClient:
        return HubClient(HubConnection(url="http://testserver", token=token), http=self.http)

    def auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def event_types(self) -> list[str]:
        return [e.event.type for e in self.store.events_after(0, 100)]


@pytest.fixture
def team(tmp_path: Path) -> Iterator[Team]:
    team = Team(tmp_path)
    yield team
    team.store.close()


def test_a_version_goes_from_submitted_to_published(team: Team, make_version: MakeVersion) -> None:
    v1 = make_version(team.project, "destek", 1, b"weights-1")
    submitted = submit_version(team.client(team.ayse.token), team.project, "destek", v1)
    assert (submitted.state, submitted.submitted_by) == ("submitted", team.ayse.user_id)
    assert (submitted.improved, submitted.regressed, submitted.method) == (5, 1, "qlora")
    assert team.files.package_path("destek", v1).is_file()

    reviewer = team.client(team.rev.token)
    approved = reviewer.review_version("destek", v1, approve=True, note="Looks right.")
    assert (approved.state, approved.reviewed_by, approved.review_note) == (
        "approved",
        team.rev.user_id,
        "Looks right.",
    )
    published = reviewer.publish_version("destek", v1)
    assert published.published_version_id == v1
    assert published.name == "Destek"
    assert team.event_types() == ["version.submitted", "version.approved", "version.published"]
    actors = [e.event.actor for e in team.store.events_after(0, 100)]
    assert actors == [team.ayse.user_id, team.rev.user_id, team.rev.user_id]
    assert all("Looks right" not in e.model_dump_json() for e in team.store.events_after(0, 100))


def test_a_documents_only_version_is_reviewed_and_published(
    team: Team, make_version: MakeVersion, make_documents_version: MakeVersion
) -> None:
    """Day one: the base model with the documents, no training; a trained one follows."""
    ayse, reviewer = team.client(team.ayse.token), team.client(team.rev.token)
    v1 = make_documents_version(team.project, "destek", 1)
    submitted = submit_version(ayse, team.project, "destek", v1)
    assert (submitted.kind, submitted.run_id, submitted.method) == ("documents", None, None)
    assert (submitted.dataset_version_id, submitted.knowledge_version_id) == (None, "sha256:kn")
    assert (submitted.base_model_id, submitted.improved) == ("Qwen/Qwen2.5-1.5B-Instruct", 7)
    with zipfile.ZipFile(team.files.package_path("destek", v1)) as package:
        assert not [name for name in package.namelist() if name.startswith("adapter/")]
    reviewer.review_version("destek", v1, approve=True)
    assert reviewer.publish_version("destek", v1).published_version_id == v1

    v2 = make_version(team.project, "destek", 2, b"weights-2")
    assert submit_version(ayse, team.project, "destek", v2).kind == "trained"
    listed = reviewer.registry().assistants[0].versions
    assert [(v.version_id, v.kind) for v in listed] == [("v1", "documents"), ("v2", "trained")]

    submitted_event = next(e.event for e in team.store.events_after(0, 100))
    assert submitted_event.type == "version.submitted"
    assert submitted_event.run_id is None
    assert submitted_event.payload.model_dump() == {
        "number": 1,
        "kind": "documents",
        "dataset_version_id": None,
        "knowledge_version_id": "sha256:kn",
        "eval_set_hash": "sha256:evals",
        "improved": 7,
        "regressed": 0,
    }


@pytest.mark.parametrize(
    "edit",
    [
        # Serving would load an adapter the documents-only version never had.
        lambda e: {
            **e,
            "adapter/adapter_model.safetensors": b"w",
            "adapter/adapter_config.json": b"{}",
        },
        lambda e: {k: v for k, v in e.items() if k != "knowledge/chunks.jsonl"},
        lambda e: {**e, "knowledge/index.json": b'{"knowledge_version_id": "sha256:other"}'},
        lambda e: {**e, "notes/readme.txt": b"not an allowed file"},
    ],
)
def test_damaged_documents_only_packages_are_refused(
    team: Team, make_documents_version: MakeVersion, edit: Any
) -> None:
    v1 = make_documents_version(team.project, "destek", 1)
    good = team.tmp / "good.zip"
    build_package(team.project, "destek", v1, good)
    bad = team.tmp / "bad.zip"
    sha = repack(good, bad, lambda entries: _with_manifest(edit(entries)))
    answer = team.http.put(
        f"{API}/registry/destek/versions/{v1}",
        content=bad.read_bytes(),
        headers={**team.auth(team.ayse.token), "X-Tunehive-SHA256": sha},
    )
    assert (answer.status_code, answer.json()["key"]) == (422, "registry.invalid_package")
    assert team.client(team.ayse.token).registry().assistants == []


def _with_manifest(entries: dict[str, bytes]) -> dict[str, bytes]:
    """A manifest that matches the edited files, so only the content check can refuse."""
    import hashlib
    import json

    manifest = json.loads(entries["package.json"])
    manifest["files"] = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in entries.items()
        if name != "package.json"
    }
    return {**entries, "package.json": json.dumps(manifest).encode()}


def test_a_trained_package_without_its_adapter_is_refused(
    team: Team, make_version: MakeVersion
) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    good = team.tmp / "good.zip"
    build_package(team.project, "destek", v1, good)
    bad = team.tmp / "bad.zip"

    def drop_adapter(entries: dict[str, bytes]) -> dict[str, bytes]:
        return _with_manifest({k: v for k, v in entries.items() if not k.startswith("adapter/")})

    sha = repack(good, bad, drop_adapter)
    answer = team.http.put(
        f"{API}/registry/destek/versions/{v1}",
        content=bad.read_bytes(),
        headers={**team.auth(team.ayse.token), "X-Tunehive-SHA256": sha},
    )
    assert (answer.status_code, answer.json()["key"]) == (422, "registry.invalid_package")


def test_publishing_retires_and_rollback_restores(team: Team, make_version: MakeVersion) -> None:
    ayse, reviewer = team.client(team.ayse.token), team.client(team.rev.token)
    for number in (1, 2):
        version_id = make_version(team.project, "destek", number, f"w{number}".encode())
        submit_version(ayse, team.project, "destek", version_id)
        reviewer.review_version("destek", version_id, approve=True)
    reviewer.publish_version("destek", "v1")
    after = reviewer.publish_version("destek", "v2")
    assert [(v.version_id, v.state) for v in after.versions] == [
        ("v1", "retired"),
        ("v2", "published"),
    ]
    with pytest.raises(TunehiveError) as wrong:
        reviewer.rollback("destek", "v2")  # only a retired version can come back
    assert wrong.value.key == "registry.wrong_state"
    back = reviewer.rollback("destek", "v1")
    assert back.published_version_id == "v1"
    assert [(v.version_id, v.state) for v in back.versions] == [
        ("v1", "published"),
        ("v2", "rolled_back"),
    ]
    rolled = [e.event for e in team.store.events_after(0, 100)][-1]
    assert rolled.type == "version.rolled_back"
    assert rolled.version_id == "v1"
    assert rolled.payload.model_dump() == {"from_version_id": "v2"}


def test_roles_decide_who_does_what(team: Team, make_version: MakeVersion) -> None:
    v1 = make_version(team.project, "destek", 1, b"w")
    with pytest.raises(TunehiveError) as member:
        submit_version(team.client(team.member.token), team.project, "destek", v1)
    assert member.value.key == "hub.role_required"
    submit_version(team.client(team.ayse.token), team.project, "destek", v1)
    with pytest.raises(TunehiveError) as builder:
        team.client(team.ayse.token).review_version("destek", v1, approve=True)
    assert builder.value.key == "hub.role_required"
    report = team.http.get(
        f"{API}/registry/destek/versions/{v1}/report", headers=team.auth(team.member.token)
    )
    assert report.status_code == 403  # evaluation answers: builders and reviewers only
    assert team.client(team.rev.token).version_report("destek", v1) == b'{"items": ["report"]}'
    listing = team.client(team.member.token).registry()
    assert [a.assistant_id for a in listing.assistants] == ["destek"]


def test_nobody_approves_their_own_version_except_an_admin(
    team: Team, make_version: MakeVersion
) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    reviewer = team.client(team.rev.token)
    submit_version(reviewer, team.project, "destek", v1)
    with pytest.raises(TunehiveError) as own:
        reviewer.review_version("destek", v1, approve=True)
    assert own.value.key == "registry.own_version"
    rejected = reviewer.review_version("destek", v1, approve=False, note="Not ready.")
    assert rejected.state == "rejected"
    with pytest.raises(TunehiveError) as again:
        team.client(team.admin.token).review_version("destek", v1, approve=True)
    assert again.value.key == "registry.wrong_state"

    v2 = make_version(team.project, "destek", 2, b"w2")
    admin = team.client(team.admin.token)
    submit_version(admin, team.project, "destek", v2)
    approved = admin.review_version("destek", v2, approve=True)
    assert approved.self_approved
    last = [e.event for e in team.store.events_after(0, 100)][-1]
    assert last.type == "version.approved" and last.payload.model_dump() == {"self_approved": True}


def test_versions_never_change_on_the_hub(team: Team, make_version: MakeVersion) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    ayse = team.client(team.ayse.token)
    first = submit_version(ayse, team.project, "destek", v1)
    again = submit_version(ayse, team.project, "destek", v1)
    assert again.package_sha256 == first.package_sha256
    assert team.event_types() == ["version.submitted"]  # submitting twice is harmless

    config = team.project.runs_dir("destek") / "run1" / "adapter" / "adapter_config.json"
    config.write_text('{"r": 8}', encoding="utf-8")  # same weights, different package
    with pytest.raises(TunehiveError) as changed:
        submit_version(ayse, team.project, "destek", v1)
    assert changed.value.key == "registry.version_exists"


def test_a_changed_adapter_is_not_submitted(team: Team, make_version: MakeVersion) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    weights = team.project.runs_dir("destek") / "run1" / "adapter" / "adapter_model.safetensors"
    weights.write_bytes(b"tampered")
    with pytest.raises(TunehiveError) as info:
        submit_version(team.client(team.ayse.token), team.project, "destek", v1)
    assert info.value.key == "export.adapter_changed"


def repack(source: Path, target: Path, edit: Any) -> str:
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        entries = {name: old.read(name) for name in old.namelist()}
        for name, data in edit(entries).items():
            new.writestr(name, data)
    import hashlib

    return hashlib.sha256(target.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "edit",
    [
        lambda e: {**e, "adapter/adapter_model.safetensors": b"other weights"},  # hash mismatch
        lambda e: {**e, "extra.txt": b"not in the manifest"},
        lambda e: {k: v for k, v in e.items() if k != "eval_report.json"},
        lambda e: {**e, "package.json": b"{not json"},
    ],
)
def test_damaged_packages_are_refused(team: Team, make_version: MakeVersion, edit: Any) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    good = team.tmp / "good.zip"
    build_package(team.project, "destek", v1, good)
    bad = team.tmp / "bad.zip"
    sha = repack(good, bad, edit)
    answer = team.http.put(
        f"{API}/registry/destek/versions/{v1}",
        content=bad.read_bytes(),
        headers={**team.auth(team.ayse.token), "X-Tunehive-SHA256": sha},
    )
    assert (answer.status_code, answer.json()["key"]) == (422, "registry.invalid_package")
    assert team.client(team.ayse.token).registry().assistants == []
    assert list((team.files.root / "incoming").iterdir()) == []


def test_a_version_id_in_the_url_must_match_the_package(
    team: Team, make_version: MakeVersion
) -> None:
    v1 = make_version(team.project, "destek", 1, b"w1")
    package = team.tmp / "p.zip"
    sha = build_package(team.project, "destek", v1, package)
    answer = team.http.put(
        f"{API}/registry/destek/versions/v9",
        content=package.read_bytes(),
        headers={**team.auth(team.ayse.token), "X-Tunehive-SHA256": sha},
    )
    assert answer.status_code == 422


def test_another_project_cant_take_over_an_assistant(team: Team, make_version: MakeVersion) -> None:
    submit_version(
        team.client(team.ayse.token),
        team.project,
        "destek",
        make_version(team.project, "destek", 1, b"w1"),
    )
    other = Project.init(team.tmp / "other", name="Başka", actor="u_x")
    with other.event_log() as log:
        other.create_assistant("Destek", actor="u_x", sink=log.record)
    v1 = make_version(other, "destek", 1, b"different")
    with pytest.raises(TunehiveError) as info:
        submit_version(team.client(team.admin.token), other, "destek", v1)
    assert info.value.key == "registry.other_project"


def test_admins_change_roles(team: Team) -> None:
    changed = team.client(team.admin.token).set_role(team.member.user_id, "reviewer")
    assert changed.role == "reviewer"
    with pytest.raises(TunehiveError) as info:
        team.client(team.ayse.token).set_role(team.ayse.user_id, "admin")
    assert info.value.key == "hub.forbidden"
    me = team.http.get(f"{API}/me", headers=team.auth(team.member.token)).json()
    assert me["role"] == "reviewer"


def test_members_cant_queue_training(team: Team) -> None:
    sha = "a" * 64
    upload = team.http.put(
        f"{API}/datasets/{sha}",
        content=b"x",
        headers={**team.auth(team.member.token), "X-Tunehive-Suffix": ".jsonl"},
    )
    assert (upload.status_code, upload.json()["key"]) == (403, "hub.role_required")


def test_old_hub_databases_get_roles(tmp_path: Path) -> None:
    db = tmp_path / "hub.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE users (user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE, is_admin INTEGER NOT NULL DEFAULT 0,
            disabled INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, last_seen TEXT);
        INSERT INTO users VALUES ('u_a', 'Admin', 'h1', 1, 0, '2026-12-01T00:00:00+00:00', NULL);
        INSERT INTO users VALUES ('u_b', 'Ayşe', 'h2', 0, 0, '2026-12-01T00:00:00+00:00', NULL);
        """
    )
    conn.commit()
    conn.close()
    with HubStore(db) as store:
        roles = {u.user_id: u.role for u in store.list_users()}
    assert roles == {"u_a": "admin", "u_b": "builder"}


def test_registry_needs_the_file_folder() -> None:
    with HubStore(":memory:") as store:
        user = store.create_user("A", role="admin")
        http = TestClient(create_app(store))
        answer = http.put(
            f"{API}/registry/destek/versions/v1",
            content=b"x",
            headers={"Authorization": f"Bearer {user.token}", "X-Tunehive-SHA256": "a" * 64},
        )
        assert answer.status_code == 404
