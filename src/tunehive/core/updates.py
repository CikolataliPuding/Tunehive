"""Updating an installed Studio from the checkout it was installed from.

``scripts/install-studio.ps1`` records, in ``app/install.json``, which checkout and
commit an installation came from. Checking for updates runs ``git fetch`` in that
checkout (the only time Tunehive contacts the remote, and only when the person presses
"Check for updates") and lists what ``origin/main`` has that the installation lacks.

Updating starts a small PowerShell script and quits Studio: the script waits for Studio
to exit, puts the new commit in a temporary git worktree (the person's own checkout and
branch are not touched), runs the installer from there, removes the worktree and starts
Studio again. If anything fails, the installation it had keeps running and
``update.log`` next to it says why.
"""

import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.errors import TunehiveError

INSTALL_FILE = "install.json"
UPDATER_FILE = "update-studio.ps1"
LOG_FILE = "update.log"
BRANCH = "main"
REMOTE = "origin"
FETCH_TIMEOUT_SECONDS = 90
GIT_TIMEOUT_SECONDS = 30
MAX_CHANGES = 30
COMMIT = re.compile(r"^[0-9a-f]{40}$")
MERGED_PR = re.compile(r"^Merge pull request #(\d+) from \S+$")
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
"""Windows process creation flag (not in the subprocess module)."""

Run = Callable[[Sequence[str], float], str]
"""Runs a command and returns its output; raises ``subprocess.CalledProcessError``,
``subprocess.TimeoutExpired`` or ``OSError``. Replaced in tests."""


class InstallInfo(BaseModel):
    """Where an installation came from, as the installer recorded it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    format_version: Literal[1] = 1
    source: str
    """The checkout the installer ran from (or was told to record)."""
    commit: str | None = Field(default=None, pattern=COMMIT.pattern)
    version: str | None = None
    installed_at: AwareDatetime | None = None


class Change(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    pull_request: int | None = None


class UpdateCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    current: str
    latest: str
    behind: int
    """Commits on ``origin/main`` that the installation doesn't have."""
    changes: list[Change]
    """The merged pull requests (or commits) among them, newest first."""

    @property
    def up_to_date(self) -> bool:
        return self.behind == 0


def install_info_path() -> Path:
    """``app/install.json`` of the installation this Python runs in (its environment is
    ``app/.venv``)."""
    return Path(sys.prefix).parent / INSTALL_FILE


def load_install_info(path: Path | None = None) -> InstallInfo | None:
    """The installation's record, or None when Studio runs from a checkout."""
    path = path or install_info_path()
    if not path.is_file():
        return None
    return InstallInfo.model_validate_json(path.read_text(encoding="utf-8-sig"))


def _run(command: Sequence[str], timeout: float) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flashing on Windows
    result = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=True,
        creationflags=flags,
    )
    return result.stdout


def _source(info: InstallInfo) -> Path:
    if info.commit is None:
        raise TunehiveError("update.no_commit")
    source = Path(info.source)
    if not (source / ".git").exists():
        raise TunehiveError("update.no_checkout", path=info.source)
    if shutil.which("git") is None:
        raise TunehiveError("update.no_git")
    return source


def check_for_update(info: InstallInfo, run: Run = _run) -> UpdateCheck:
    """Fetch ``origin/main`` in the checkout and compare it with the installed commit."""
    source = _source(info)
    git = ["git", "-C", str(source)]
    try:
        run([*git, "fetch", "--quiet", REMOTE, BRANCH], FETCH_TIMEOUT_SECONDS)
    except (subprocess.SubprocessError, OSError) as exc:
        raise TunehiveError("update.fetch_failed") from exc
    target = f"{REMOTE}/{BRANCH}"
    try:
        latest = run([*git, "rev-parse", target], GIT_TIMEOUT_SECONDS).strip()
        span = f"{info.commit}..{target}"
        behind = int(run([*git, "rev-list", "--count", span], GIT_TIMEOUT_SECONDS).strip())
        log = run(
            [*git, "log", "--first-parent", f"-n{MAX_CHANGES}", "--format=%s%x1f%b%x1e", span],
            GIT_TIMEOUT_SECONDS,
        )
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise TunehiveError("update.git_failed") from exc
    if not COMMIT.fullmatch(latest):
        raise TunehiveError("update.git_failed")
    return UpdateCheck(
        current=str(info.commit), latest=latest, behind=behind, changes=parse_changes(log)
    )


def parse_changes(log: str) -> list[Change]:
    """Commits as ``git log --format=%s%x1f%b%x1e`` prints them: a merged pull request
    shows its number and title (the merge commit's first body line)."""
    changes: list[Change] = []
    for record in log.split("\x1e"):
        if not record.strip():
            continue
        subject, _sep, body = record.strip().partition("\x1f")
        merged = MERGED_PR.match(subject.strip())
        if merged is None:
            changes.append(Change(title=subject.strip()))
            continue
        title = next((line.strip() for line in body.splitlines() if line.strip()), "")
        changes.append(Change(title=title or subject.strip(), pull_request=int(merged[1])))
    return changes


# The updater gets everything as arguments, never pasted into its text.
UPDATER = r"""param(
    [int]$StudioPid,
    [string]$Source,
    [string]$InstallDir,
    [string]$Commit
)
# Programs report progress on stderr (git's "Preparing worktree"); with "Stop", Windows
# PowerShell would take that for an error. Failures are their exit codes instead.
$ErrorActionPreference = "Continue"
$log = Join-Path $InstallDir "update.log"
function Write-Log([string]$Text) {
    Add-Content -Path $log -Value ("{0:u} {1}" -f (Get-Date), $Text) -Encoding UTF8
}
function Invoke-Logged([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments 2>&1 | ForEach-Object { "$_" } | Add-Content -Path $log -Encoding UTF8
    return $LASTEXITCODE
}
Set-Content -Path $log -Value "" -Encoding UTF8
Write-Log "Updating Tunehive Studio to $Commit from $Source"
$name = "tunehive-update-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$work = Join-Path $env:TEMP $name
try {
    Wait-Process -Id $StudioPid -Timeout 120 -ErrorAction SilentlyContinue
    $code = Invoke-Logged "git" @("-C", $Source, "worktree", "add", "--detach", $work, $Commit)
    if ($code -ne 0) { throw "git worktree add failed ($code)" }
    $installer = Join-Path $work "scripts\install-studio.ps1"
    $code = Invoke-Logged "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", $installer, "-InstallDir", $InstallDir, "-SourceRepo", $Source)
    if ($code -ne 0) { throw "the installer failed ($code)" }
    Write-Log "Updated."
} catch {
    Write-Log "Update failed: $_"
} finally {
    if (Test-Path $work) {
        Invoke-Logged "git" @("-C", $Source, "worktree", "remove", "--force", $work) | Out-Null
    }
}
$pythonw = Join-Path $InstallDir "app\.venv\Scripts\pythonw.exe"
Start-Process -FilePath $pythonw -ArgumentList "-m", "tunehive.studio.app" `
    -WorkingDirectory $env:USERPROFILE
"""


def start_update(
    info: InstallInfo,
    check: UpdateCheck,
    studio_pid: int,
    install_dir: Path | None = None,
    popen: Callable[..., object] = subprocess.Popen,
) -> Path:
    """Write the updater next to the installation and start it, detached. The caller
    quits Studio next; returns the log file the updater writes."""
    if sys.platform != "win32":
        raise TunehiveError("update.windows_only")
    source = _source(info)
    if not COMMIT.fullmatch(check.latest):
        raise TunehiveError("update.git_failed")
    install_dir = install_dir or install_info_path().parent.parent
    script = install_dir / UPDATER_FILE
    script.write_text(UPDATER, encoding="utf-8-sig")  # PowerShell 5.1 reads UTF-8 with a BOM
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-StudioPid",
        str(studio_pid),
        "-Source",
        str(source),
        "-InstallDir",
        str(install_dir),
        "-Commit",
        check.latest,
    ]
    # A hidden console of its own: Windows PowerShell exits at once when started with no
    # console at all (DETACHED_PROCESS). Out of Studio's job, where Windows allows it, so
    # closing Studio can't take the updater with it.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    options = {
        "close_fds": True,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    try:
        popen(command, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **options)
    except PermissionError:
        popen(command, creationflags=flags, **options)
    return install_dir / LOG_FILE
