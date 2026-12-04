"""Base models on a server reached over SSH: is it there, and getting it there.

Two ways, both started by the user: the server downloads the model from Hugging Face
itself, or this computer sends its own copy (from its Hugging Face cache) file by file.
Each file is hash-checked on the server, files that already arrived are skipped, so an
interrupted transfer resumes, and the model replaces an older copy only when complete.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from tunehive.core.errors import TunehiveError
from tunehive.core.ssh.client import SshServer
from tunehive.core.ssh.protocol import (
    MODEL_DOWNLOAD_TIMEOUT,
    ModelStatus,
    StagedFiles,
    valid_model_file,
    valid_model_id,
)

Progress = Callable[[int, int], None]
"""(bytes sent so far, bytes to send)."""
Cancelled = Callable[[], bool]


@dataclass(frozen=True)
class LocalModel:
    """This computer's copy of a model: its folder and files (relative, with ``/``)."""

    folder: Path
    files: list[str]
    size_bytes: int


def _revision_args(model_id: str, revision: str | None) -> list[str]:
    if not valid_model_id(model_id):
        raise TunehiveError("model.not_found")
    return [model_id, *(["--revision", revision] if revision else [])]


def _parse(text: str, host: str) -> ModelStatus:
    try:
        return ModelStatus.model_validate_json(text.strip().splitlines()[-1])
    except (ValidationError, IndexError) as exc:
        raise TunehiveError("ssh.server_error", host=host) from exc


def model_status(server: SshServer, model_id: str, revision: str | None) -> ModelStatus:
    return _parse(server.call(["model-status", *_revision_args(model_id, revision)]), server.host)


def download_on_server(server: SshServer, model_id: str, revision: str | None) -> ModelStatus:
    """The server downloads the model from Hugging Face (can take long; needs internet)."""
    args = ["model-download", *_revision_args(model_id, revision)]
    return _parse(server.call(args, timeout=MODEL_DOWNLOAD_TIMEOUT), server.host)


def local_model(model_id: str, revision: str | None) -> LocalModel:
    """This computer's cached copy; raises ``ssh.model_not_here`` without one.

    Reads the cache only: nothing is downloaded here.
    """
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
    except Exception as exc:
        raise TunehiveError("ssh.model_not_here") from exc
    files: list[str] = []
    size = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        if name.startswith(".") or not valid_model_file(name):
            continue  # e.g. .gitattributes; training never needs it
        files.append(name)
        size += path.stat().st_size
    if "config.json" not in files:
        raise TunehiveError("ssh.model_not_here")
    return LocalModel(folder=folder, files=files, size_bytes=size)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def send_model(
    server: SshServer,
    model_id: str,
    revision: str | None,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    local: LocalModel | None = None,
) -> ModelStatus | None:
    """Send this computer's copy to the server; None if cancelled between files."""
    local = local or local_model(model_id, revision)
    report = progress or (lambda _done, _total: None)
    stop = cancelled or (lambda: False)
    staged = StagedFiles.model_validate_json(
        server.call(["model-staged", *_revision_args(model_id, None)]).strip().splitlines()[-1]
    ).files
    done = 0
    report(done, local.size_bytes)
    for name in local.files:
        if stop():
            return None
        path = local.folder.joinpath(*name.split("/"))
        size = path.stat().st_size
        sha = file_sha256(path)
        if staged.get(name) != sha:
            server.call(["model-put", model_id, name, sha], stdin=path, timeout=None)
        done += size
        report(done, local.size_bytes)
    args = ["model-done", *_revision_args(model_id, revision)]
    return _parse(server.call(args), server.host)
