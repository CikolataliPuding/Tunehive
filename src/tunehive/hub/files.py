"""Files the Hub keeps for remote training: uploaded datasets and training results.

Datasets are content-addressed (``datasets/<sha256><suffix>``), so the same file is
stored once however many runs use it. Results are ``results/<job_id>.zip``. Uploads
are streamed to a temporary file, hashed on the way, checked against the expected
hash and size limit, and only then moved into place.
"""

import hashlib
import os
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import anyio

from tunehive.protocol.jobs import MAX_UPLOAD_BYTES

DATASETS = "datasets"
RESULTS = "results"
VERSIONS = "versions"


class UploadTooLargeError(Exception):
    pass


class UploadMismatchError(Exception):
    """The bytes received don't have the hash the client announced."""


class FileStore:
    def __init__(self, root: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
        self.root = root
        self.max_bytes = max_bytes
        for folder in (DATASETS, RESULTS, VERSIONS, "incoming"):
            (root / folder).mkdir(parents=True, exist_ok=True)

    def dataset_path(self, sha256: str, suffix: str) -> Path:
        return self.root / DATASETS / f"{sha256}{suffix}"

    def has_dataset(self, sha256: str, suffix: str) -> bool:
        return self.dataset_path(sha256, suffix).is_file()

    def result_path(self, job_id: str) -> Path:
        return self.root / RESULTS / f"{job_id}.zip"

    def package_path(self, assistant_id: str, version_id: str) -> Path:
        return self.root / VERSIONS / assistant_id / f"{version_id}.zip"

    def incoming_path(self) -> Path:
        handle, name = tempfile.mkstemp(dir=self.root / "incoming", suffix=".zip")
        os.close(handle)
        return Path(name)

    async def receive(self, chunks: AsyncIterator[bytes], target: Path, sha256: str) -> int:
        """Stream an upload into ``target`` if its hash is ``sha256``; returns its size."""
        digest = hashlib.sha256()
        size = 0
        handle, temporary = tempfile.mkstemp(dir=self.root / "incoming")
        os.close(handle)
        try:
            # Async file writes: a large upload must not block the Hub's other requests.
            async with await anyio.open_file(temporary, "wb") as out:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > self.max_bytes:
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
