"""Answering with published versions, and what users think of the answers.

:class:`ProcessServing` runs one serving process (``tunehive.serving.server``) at a
time, for the version asked for: it unpacks the version's adapter (if it has one) and
documents from its registry package, starts the process on a free localhost port
with a fresh secret, waits until the model is loaded, and forwards questions. A crash
or out-of-memory error there never takes the Hub down; the next question starts it
again. The engine behind this small HTTP link can later be llama.cpp, vLLM or Ollama.

:class:`ChatStore` keeps the answers given through the Hub and their ratings, so the
people who build an assistant can turn feedback into its next dataset. Questions,
answers and comments stay in the Hub's database; events only carry the rating.
"""

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import IO, Protocol

import httpx2

from tunehive.core.errors import TunehiveError
from tunehive.hub.files import FileStore, inside
from tunehive.hub.store import HubStore, User, _iso, _parse
from tunehive.protocol.events import FeedbackReceived, FeedbackReceivedPayload
from tunehive.protocol.serving import (
    SERVING_SECRET_HEADER,
    ChatMessage,
    FeedbackItem,
    GenerateRequest,
    GenerateResult,
)

SERVING_DIR = "serving"
BUSY_WAIT = 20.0
"""Seconds a question waits for the one serving process before the Hub says it is busy."""
READY_MARKER = ".unpacked"
START_TIMEOUT = 600.0
"""Loading a model can take minutes the first time (download, then load)."""
ANSWER_TIMEOUT = 600.0


class Answerer(Protocol):
    def answer(
        self, assistant_id: str, version_id: str, package: Path, request: GenerateRequest
    ) -> GenerateResult: ...

    def stop(self) -> None: ...


def unpack_for_serving(package: Path, target: Path) -> None:
    """The version record, adapter and documents index of a (checked) registry package,
    nothing else. A documents-only version has no adapter."""
    if (target / READY_MARKER).is_file():
        return
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    with zipfile.ZipFile(package) as zipped:
        for info in zipped.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() or name.is_absolute() or ".." in name.parts:
                continue
            if not (info.filename == "version.json" or name.parts[0] in ("adapter", "knowledge")):
                continue
            destination = target.joinpath(*name.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, destination.open("wb") as out:
                shutil.copyfileobj(source, out)
    (target / READY_MARKER).touch()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


class ProcessServing:
    def __init__(
        self,
        files: FileStore,
        models_dir: Path | None = None,
        device: str = "auto",
        python: str = sys.executable,
        start_timeout: float = START_TIMEOUT,
    ) -> None:
        self.files = files
        self.models_dir = models_dir
        self.device = device
        self.python = python
        self.start_timeout = start_timeout
        self._lock = threading.Lock()
        self._key: tuple[str, str] | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._url = ""
        self._secret = ""

    @property
    def log_path(self) -> Path:
        return self.files.root / SERVING_DIR / "serving.log"

    def answer(
        self, assistant_id: str, version_id: str, package: Path, request: GenerateRequest
    ) -> GenerateResult:
        # One question at a time: one GPU, one model. A question that can't get its turn
        # soon is turned away ("busy"), so waiting requests never tie up the Hub's threads.
        if not self._lock.acquire(timeout=BUSY_WAIT):
            raise TunehiveError("serving.busy")
        try:
            self._ensure(assistant_id, version_id, package)
            try:
                response = httpx2.post(
                    f"{self._url}/generate",
                    json=request.model_dump(mode="json"),
                    headers={SERVING_SECRET_HEADER: self._secret},
                    timeout=ANSWER_TIMEOUT,
                )
                response.raise_for_status()
                return GenerateResult.model_validate_json(response.content)
            except (httpx2.HTTPError, ValueError) as exc:
                self._stop()  # start fresh next time
                raise TunehiveError("serving.unavailable") from exc
        finally:
            self._lock.release()

    def stop(self) -> None:
        with self._lock:
            self._stop()

    def _ensure(self, assistant_id: str, version_id: str, package: Path) -> None:
        key = (assistant_id, version_id)
        if self._key == key and self._process is not None and self._process.poll() is None:
            return
        self._stop()
        folder = inside(self.files.root / SERVING_DIR, assistant_id, version_id)
        unpack_for_serving(package, folder)
        port, secret = free_port(), secrets.token_urlsafe(32)
        command = [
            self.python,
            "-m",
            "tunehive.serving.server",
            "--version-dir",
            str(folder),
            "--port",
            str(port),
            "--device",
            self.device,
            "--parent-pid",
            str(os.getpid()),
        ]
        if self.models_dir is not None:
            command += ["--models-dir", str(self.models_dir)]
        env = os.environ.copy()
        env.update(
            TUNEHIVE_SERVING_SECRET=secret,
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self._process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log, env=env
        )
        self._url, self._secret, self._key = f"http://127.0.0.1:{port}", secret, key
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            try:
                health = httpx2.get(
                    f"{self._url}/health", headers={SERVING_SECRET_HEADER: secret}, timeout=2.0
                )
                if health.status_code == 200:
                    return
            except httpx2.HTTPError:
                pass
            time.sleep(1.0)
        self._stop()
        raise TunehiveError("serving.unavailable")

    def _stop(self) -> None:
        process, self._process, self._key = self._process, None, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self._log is not None:
            self._log.close()
            self._log = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    completion_id TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL,
    assistant_id  TEXT NOT NULL,
    version_id    TEXT NOT NULL,
    question      TEXT NOT NULL,
    messages      TEXT NOT NULL,
    answer        TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    completion_id TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL,
    rating        TEXT NOT NULL,
    comment       TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS answers_assistant ON answers (assistant_id, created_at);
"""


class ChatStore:
    def __init__(self, store: HubStore) -> None:
        self.store = store
        self._conn = store._conn
        self._lock = store._lock
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def record_answer(
        self,
        user: User,
        assistant_id: str,
        version_id: str,
        messages: list[ChatMessage],
        answer: str,
        now: datetime,
    ) -> str:
        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        question = next((m.content for m in reversed(messages) if m.role == "user"), "")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO answers (completion_id, user_id, assistant_id, version_id, "
                "question, messages, answer, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    completion_id,
                    user.user_id,
                    assistant_id,
                    version_id,
                    question,
                    json.dumps([m.model_dump() for m in messages], ensure_ascii=False),
                    answer,
                    _iso(now),
                ),
            )
        return completion_id

    def rate(
        self, user: User, completion_id: str, rating: str, comment: str | None, now: datetime
    ) -> bool:
        """Rate an answer the user got; rating again replaces the earlier rating."""
        with self._lock:
            row = self._conn.execute(
                "SELECT assistant_id, version_id FROM answers "
                "WHERE completion_id = ? AND user_id = ?",
                (completion_id, user.user_id),
            ).fetchone()
        if row is None:
            return False
        assistant_id, version_id = row
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO feedback (completion_id, user_id, rating, comment, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (completion_id, user.user_id, rating, comment, _iso(now)),
            )
        self.store.append(
            [
                FeedbackReceived(
                    actor=user.user_id,
                    assistant_id=assistant_id,
                    version_id=version_id,
                    timestamp=now,
                    payload=FeedbackReceivedPayload(
                        rating="up" if rating == "up" else "down", has_comment=bool(comment)
                    ),
                )
            ],
            user.user_id,
            now,
        )
        return True

    def feedback(self, assistant_id: str | None, limit: int = 200) -> list[FeedbackItem]:
        query = (
            "SELECT f.completion_id, a.assistant_id, a.version_id, f.user_id, f.rating, "
            "f.comment, a.question, a.answer, f.created_at FROM feedback f "
            "JOIN answers a ON a.completion_id = f.completion_id"
        )
        params: tuple[object, ...] = ()
        if assistant_id is not None:
            query += " WHERE a.assistant_id = ?"
            params = (assistant_id,)
        query += " ORDER BY f.created_at DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(query, (*params, limit)).fetchall()
        return [
            FeedbackItem(
                completion_id=r[0],
                assistant_id=r[1],
                version_id=r[2],
                user_id=r[3],
                rating=r[4],
                comment=r[5],
                question=r[6],
                answer=r[7],
                created_at=_parse(r[8]),
            )
            for r in rows
        ]
