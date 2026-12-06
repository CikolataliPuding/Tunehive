"""Files the Hub keeps for remote training: uploaded datasets and training results.

Datasets are content-addressed (``datasets/<sha256><suffix>``), so the same file is
stored once however many runs use it. Results are ``results/<job_id>.zip``. Uploads
are streamed to a temporary file, hashed on the way, checked against the expected
hash and size limit, and only then moved into place.
"""

import hashlib
import os
import re
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import anyio

from tunehive.protocol.jobs import MAX_UPLOAD_BYTES

PRIVATE_DIR_MODE = 0o700


def private_dir(path: Path) -> Path:
    """A folder only the Hub's user can read (on POSIX; Windows keeps the profile's ACL)."""
    path.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    if os.name == "posix":
        path.chmod(PRIVATE_DIR_MODE)
    return path


DATASETS = "datasets"
RESULTS = "results"
VERSIONS = "versions"


class UploadTooLargeError(Exception):
    pass


class UploadMismatchError(Exception):
    """The bytes received don't have the hash the client announced."""


_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
"""A file or folder name the Hub makes from an ID: no separators, no colon (a Windows
drive), no "..". IDs are checked when they arrive; this is the last line."""


def inside(base: Path, *names: str) -> Path:
    """``base/names...``, refusing a name that could leave ``base``."""
    for name in names:
        if not _NAME.fullmatch(name) or name.strip(".") == "":
            raise ValueError("not a safe file name")
    path = base.joinpath(*names)
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError("not a safe file name")
    return path


class FileStore:
    def __init__(self, root: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
        self.root = root
        self.max_bytes = max_bytes
        private_dir(root)
        for folder in (DATASETS, RESULTS, VERSIONS, "incoming"):
            private_dir(root / folder)

    def dataset_path(self, sha256: str, suffix: str) -> Path:
        return self.root / DATASETS / f"{sha256}{suffix}"

    def has_dataset(self, sha256: str, suffix: str) -> bool:
        return self.dataset_path(sha256, suffix).is_file()

    def result_path(self, job_id: str) -> Path:
        return inside(self.root / RESULTS, f"{job_id}.zip")

    def package_path(self, assistant_id: str, version_id: str) -> Path:
        return inside(self.root / VERSIONS, assistant_id, f"{version_id}.zip")

    def incoming_path(self) -> Path:
        handle, name = tempfile.mkstemp(dir=self.root / "incoming", suffix=".zip")
        os.close(handle)
        return Path(name)

    async def receive(
        self,
        chunks: AsyncIterator[bytes],
        target: Path,
        sha256: str,
        max_bytes: int | None = None,
    ) -> int:
        """Stream an upload into ``target`` if its hash is ``sha256``; returns its size.

        ``max_bytes`` lowers the store's limit for this upload (the uploader's quota).
        """
        limit = self.max_bytes if max_bytes is None else min(max_bytes, self.max_bytes)
        digest = hashlib.sha256()
        size = 0
        handle, temporary = tempfile.mkstemp(dir=self.root / "incoming")
        os.close(handle)
        try:
            # Async file writes: a large upload must not block the Hub's other requests.
            async with await anyio.open_file(temporary, "wb") as out:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > limit:
                        raise UploadTooLargeError
                    digest.update(chunk)
                    await out.write(chunk)
            if digest.hexdigest() != sha256:
                raise UploadMismatchError
            os.replace(temporary, target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return size
