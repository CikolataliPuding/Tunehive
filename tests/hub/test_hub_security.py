"""The Hub refuses what a client or a member must not be able to do."""

import os
import time
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.sync.registry import submit_version
from tunehive.hub import serving as serving_module
from tunehive.hub.cli import keep_private
from tunehive.hub.files import inside
from tunehive.hub.registry import RegistryError, check_package
from tunehive.hub.serving import ProcessServing
from tunehive.hub.store import HubStore
from tunehive.protocol.events import (
    TrainingProgress,
    TrainingProgressPayload,
    VersionPublished,
    VersionPublishedPayload,
    dump_event,
)
from tunehive.protocol.serving import GenerateRequest

from .test_registry import API, MakeVersion, Team


@pytest.fixture
def team(tmp_path: Path) -> Iterator[Team]:
    team = Team(tmp_path)
    yield team
    team.store.close()


NOW = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def progress(run_id: str, step: int, actor: str = "u_x") -> TrainingProgress:
    return TrainingProgress(
        actor=actor,
        assistant_id="destek",
        run_id=run_id,
        timestamp=NOW,
        payload=TrainingProgressPayload(step=step, total_steps=100, loss=1.0),
    )


def published() -> VersionPublished:
    return VersionPublished(
        actor="u_x",
        assistant_id="destek",
        version_id="v1",
        timestamp=NOW,
        payload=VersionPublishedPayload(),
    )


def post(team: Team, token: str, *events: Any) -> Any:
    import json

    body = {"events": [json.loads(dump_event(e)) for e in events]}
    response = team.http.post(f"{API}/events", json=body, headers=team.auth(token))
    assert response.status_code == 200, response.text
    return response.json()


def test_clients_cant_send_the_hubs_own_events(team: Team) -> None:
    result = post(team, team.member.token, published())
    assert result["accepted"] == 0 and result["duplicates"] == 1  # the queue moves on
    assert "version.published" not in team.event_types()


def test_nobody_writes_into_someone_elses_run(team: Team) -> None:
    post(team, team.ayse.token, progress("run-a", 1))
    result = post(team, team.member.token, progress("run-a", 99))
    assert result["accepted"] == 0
    events = team.store.events_for_run("run-a", 0, 100)
    assert [e.event.actor for e in events] == [team.ayse.user_id]
    assert [getattr(e.event.payload, "step", None) for e in events] == [1]
    # One's own new run is fine, in the same batch as its first event.
    result = post(team, team.member.token, progress("run-m", 1), progress("run-m", 2))
    assert result["accepted"] == 2


def test_forged_events_stored_before_the_fix_stay_out_of_a_run(team: Team) -> None:
    store: HubStore = team.store
    store.append([progress("run-a", 1)], team.ayse.user_id, NOW)
    store.append([progress("run-a", 50)], team.member.user_id, NOW)  # an old forgery
    steps = [getattr(e.event.payload, "step", None) for e in store.events_for_run("run-a", 0, 9)]
    assert steps == [1]


@pytest.mark.parametrize("bad", ["C:..", "..", "a/b", "a\\b", ".", "D:x", ""])
def test_file_names_from_ids_stay_inside(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        inside(tmp_path, "assistant", bad)
    assert inside(tmp_path, "destek", "v1.zip") == tmp_path / "destek" / "v1.zip"


def test_ids_with_a_colon_are_refused_in_urls(team: Team) -> None:
    response = team.http.put(
        f"{API}/registry/C:../versions/C:..",
        content=b"x",
        headers={**team.auth(team.ayse.token), "X-Tunehive-SHA256": "0" * 64},
    )
    assert response.status_code == 422


def test_a_zip_bomb_is_refused_before_it_is_unpacked(tmp_path: Path) -> None:
    package = tmp_path / "bomb.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("manifest.json", "{}")
        zipped.writestr("adapter/adapter_model.safetensors", b"\0" * (8 * 1024 * 1024))
    assert package.stat().st_size < 100_000
    with pytest.raises(RegistryError) as info:
        check_package(package)
    assert info.value.key == "registry.invalid_package"


def test_a_teammates_version_doesnt_rename_the_assistant(
    team: Team, make_version: MakeVersion, monkeypatch: pytest.MonkeyPatch
) -> None:
    submit_version(
        team.client(team.ayse.token),
        team.project,
        "destek",
        make_version(team.project, "destek", 1, b"a"),
    )
    bora = team.store.create_user("Bora", role="builder")
    real = team.project.get_assistant

    def renamed(assistant_id: str) -> Any:
        return real(assistant_id).model_copy(update={"name": "Hijacked"})

    monkeypatch.setattr(team.project, "get_assistant", renamed)
    submit_version(
        team.client(bora.token),
        team.project,
        "destek",
        make_version(team.project, "destek", 2, b"b"),
    )
    names = [a.name for a in team.client(team.member.token).registry().assistants]
    assert names == ["Destek"]


def test_busy_serving_turns_questions_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tunehive.hub.files import FileStore

    monkeypatch.setattr(serving_module, "BUSY_WAIT", 0.05)
    serving = ProcessServing(FileStore(tmp_path / "files"))
    serving._lock.acquire()  # another question is being answered
    try:
        started = time.monotonic()
        with pytest.raises(TunehiveError) as info:
            serving.answer(
                "destek", "v1", tmp_path / "p.zip", GenerateRequest(messages=[], max_new_tokens=8)
            )
        assert info.value.key == "serving.busy"
        assert time.monotonic() - started < 5
    finally:
        serving._lock.release()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_hubs_files_are_its_users_alone(tmp_path: Path) -> None:
    db = tmp_path / "hub" / "hub.sqlite"
    db.parent.mkdir()
    db.write_bytes(b"")
    db.chmod(0o644)
    old = os.umask(0o022)
    try:
        keep_private(db)
        assert db.stat().st_mode & 0o777 == 0o600
        assert db.parent.stat().st_mode & 0o777 == 0o700
    finally:
        os.umask(old)
