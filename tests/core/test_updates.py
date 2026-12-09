"""Checking for and starting an update of an installed Studio, with a real local git
remote (no network)."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.updates import (
    CREATE_BREAKAWAY_FROM_JOB,
    UPDATER_FILE,
    InstallInfo,
    UpdateCheck,
    check_for_update,
    load_install_info,
    parse_changes,
    start_update,
)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def commit(repo: Path, name: str, message: str) -> str:
    (repo / name).write_text(name, encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, Path, str]:
    """A checkout whose origin (a local bare repository) gets a merged pull request."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True)
    for key, value in (("user.name", "Test"), ("user.email", "test@example.com")):
        git(work, "config", key, value)
    git(work, "checkout", "-q", "-b", "main")
    installed = commit(work, "a.txt", "First")
    git(work, "push", "-q", "origin", "main")
    git(work, "checkout", "-q", "-b", "feature")
    commit(work, "b.txt", "Add b")
    git(work, "checkout", "-q", "main")
    git(
        work,
        "merge",
        "-q",
        "--no-ff",
        "feature",
        "-m",
        "Merge pull request #7 from someone/feature",
        "-m",
        "Studio: a profile behind the avatar",
    )
    commit(work, "c.txt", "Fix a typo")
    git(work, "push", "-q", "origin", "main")
    git(work, "reset", "-q", "--hard", installed)  # the checkout itself stays behind
    git(work, "update-ref", "-d", "refs/remotes/origin/main")
    return work, origin, installed


def test_an_update_lists_the_merged_pull_requests(checkout: tuple[Path, Path, str]) -> None:
    work, _origin, installed = checkout
    check = check_for_update(InstallInfo(source=str(work), commit=installed))
    assert not check.up_to_date
    assert check.behind == 3  # b, the merge commit and c
    assert check.latest == git(work, "rev-parse", "origin/main")
    assert [(c.pull_request, c.title) for c in check.changes] == [
        (None, "Fix a typo"),
        (7, "Studio: a profile behind the avatar"),
    ]
    assert git(work, "rev-parse", "HEAD") == installed  # the checkout was not changed

    current = check_for_update(InstallInfo(source=str(work), commit=check.latest))
    assert current.up_to_date and current.changes == []


def test_what_stops_a_check(tmp_path: Path, checkout: tuple[Path, Path, str]) -> None:
    work, _origin, installed = checkout
    cases = [
        (InstallInfo(source=str(work)), "update.no_commit"),
        (InstallInfo(source=str(tmp_path / "gone"), commit=installed), "update.no_checkout"),
    ]
    for info, key in cases:
        with pytest.raises(TunehiveError) as caught:
            check_for_update(info)
        assert caught.value.key == key
    git(work, "remote", "set-url", "origin", str(tmp_path / "nowhere.git"))
    with pytest.raises(TunehiveError) as caught:
        check_for_update(InstallInfo(source=str(work), commit=installed))
    assert caught.value.key == "update.fetch_failed"


def test_the_install_record(tmp_path: Path) -> None:
    assert load_install_info(tmp_path / "install.json") is None
    path = tmp_path / "install.json"
    sha = "a" * 40
    # PowerShell may write a byte order mark.
    path.write_text(
        '{"format_version": 1, "source": "C:\\\\src", "commit": "' + sha + '", '
        '"version": "0.1.0", "installed_at": "2026-12-09T10:00:00Z", "later": 1}',
        encoding="utf-8-sig",
    )
    info = load_install_info(path)
    assert info is not None
    assert (info.source, info.commit, info.version) == ("C:\\src", sha, "0.1.0")


def test_changes_without_a_body_keep_their_subject() -> None:
    log = "Merge pull request #3 from a/b\x1f\x1eA plain commit\x1f\x1e"
    assert [(c.pull_request, c.title) for c in parse_changes(log)] == [
        (3, "Merge pull request #3 from a/b"),
        (None, "A plain commit"),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="the updater is a PowerShell script")
def test_the_updater_gets_its_values_as_arguments(
    tmp_path: Path, checkout: tuple[Path, Path, str]
) -> None:
    work, _origin, installed = checkout
    started: list[Any] = []
    latest = "b" * 40
    log = start_update(
        InstallInfo(source=str(work), commit=installed),
        UpdateCheck(current=installed, latest=latest, behind=1, changes=[]),
        studio_pid=4242,
        install_dir=tmp_path,
        popen=lambda args, **kwargs: started.append((args, kwargs)),
    )
    assert log == tmp_path / "update.log"
    script = tmp_path / UPDATER_FILE
    assert script.is_file()
    assert str(work) not in script.read_text("utf-8-sig")  # values never in the text
    args, kwargs = started[0]
    assert args[:2] == ["powershell.exe", "-NoProfile"]
    assert args[args.index("-File") + 1] == str(script)
    assert args[args.index("-StudioPid") + 1] == "4242"
    assert args[args.index("-Source") + 1] == str(work)
    assert args[args.index("-Commit") + 1] == latest
    # A hidden console, not none: PowerShell 5.1 exits at once without a console.
    assert kwargs["creationflags"] & getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert not kwargs["creationflags"] & getattr(subprocess, "DETACHED_PROCESS", 0)
    assert kwargs["creationflags"] & CREATE_BREAKAWAY_FROM_JOB
    with pytest.raises(TunehiveError):
        start_update(
            InstallInfo(source=str(work), commit=installed),
            UpdateCheck(current=installed, latest="not-a-commit", behind=1, changes=[]),
            studio_pid=1,
            install_dir=tmp_path,
            popen=lambda *a, **k: None,
        )
