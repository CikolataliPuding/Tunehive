"""The model registry: versions submitted by the team, their review and publication.

A submitted package is checked before anything is stored: its manifest, the hash of
every file, no files beyond the manifest, only the files its kind of version has (an
allow-list), that the adapter weights are the ones a trained version pinned, and that
the documents are the ones the version names. Every step of a version's way
(submitted, approved or rejected, published, retired, rolled back) is logged as an
event with the acting user, so a published version is traceable to its data, run,
evaluation, submitter and approver.
"""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from tunehive.hub.store import HubStore, User, _iso, _parse
from tunehive.protocol.events import (
    Event,
    VersionApproved,
    VersionApprovedPayload,
    VersionPublished,
    VersionPublishedPayload,
    VersionRejected,
    VersionRolledBack,
    VersionRolledBackPayload,
    VersionSubmitted,
    VersionSubmittedPayload,
)
from tunehive.protocol.registry import (
    MANIFEST_FILE,
    PackageManifest,
    Registry,
    RegistryAssistant,
    RegistryVersion,
)

VERSION_FILE = "version.json"
REPORT_FILE = "eval_report.json"
ADAPTER_PREFIX = "adapter/"
KNOWLEDGE_PREFIX = "knowledge/"
ADAPTER_WEIGHTS = "adapter/adapter_model.safetensors"
ADAPTER_FILES = frozenset({ADAPTER_WEIGHTS, "adapter/adapter_config.json"})
KNOWLEDGE_INDEX = "knowledge/index.json"
KNOWLEDGE_FILES = frozenset(
    {KNOWLEDGE_INDEX, "knowledge/chunks.jsonl", "knowledge/vectors.safetensors"}
)
REQUIRED_FILES = frozenset({VERSION_FILE, REPORT_FILE})
"""Every package has these; a trained version also ``ADAPTER_FILES`` (and may have
more adapter files), a version with documents exactly ``KNOWLEDGE_FILES``."""
MAX_PACKAGE_FILES = 200
MAX_UNPACKED_BYTES = 8 * 1024**3
"""Everything in a package, unpacked. Adapters are a few hundred MB at most."""
MAX_RATIO = 100
"""Unpacked size over packed size, for entries over 1 MiB: weights barely compress, so a
far higher ratio is a zip bomb."""
_RATIO_FLOOR = 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS registry_assistants (
    assistant_id         TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    project_id           TEXT NOT NULL,
    published_version_id TEXT
);
CREATE TABLE IF NOT EXISTS registry_versions (
    assistant_id   TEXT NOT NULL,
    version_id     TEXT NOT NULL,
    number         INTEGER NOT NULL,
    state          TEXT NOT NULL,
    info           TEXT NOT NULL,
    submitted_by   TEXT NOT NULL,
    submitted_at   TEXT NOT NULL,
    reviewed_by    TEXT,
    reviewed_at    TEXT,
    review_note    TEXT,
    self_approved  INTEGER NOT NULL DEFAULT 0,
    published_by   TEXT,
    published_at   TEXT,
    package_sha256 TEXT NOT NULL,
    package_bytes  INTEGER NOT NULL,
    PRIMARY KEY (assistant_id, version_id)
);
"""


class RegistryError(Exception):
    """A request the registry refuses; ``key`` is the message key, ``status`` the HTTP code."""

    def __init__(self, status: int, key: str) -> None:
        super().__init__(key)
        self.status = status
        self.key = key


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _BaseModelInfo(_Lenient):
    model_id: str
    revision: str | None = None
    license: str | None = None


class _DatasetInfo(_Lenient):
    name: str | None = None
    version_id: str


class _Summary(_Lenient):
    improved: int = 0
    regressed: int = 0
    unchanged: int = 0


class _KnowledgeInfo(_Lenient):
    knowledge_version_id: str


class VersionInfo(_Lenient):
    """The fields of a project's ``version.json`` the registry shows.

    Records before documents-only versions (``format_version`` 1) have no ``kind``:
    they are trained versions.
    """

    format_version: Literal[1, 2] = 1
    kind: Literal["trained", "documents"] = "trained"
    version_id: str
    number: int
    assistant_id: str
    run_id: str | None = None
    created_by: str
    adapter_sha256: str | None = None
    base_model: _BaseModelInfo
    method: str | None = None
    dataset: _DatasetInfo | None = None
    eval_set_name: str | None = None
    eval_set_hash: str | None = None
    eval_summary: _Summary
    knowledge: _KnowledgeInfo | None = None

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        trained = (self.run_id, self.adapter_sha256, self.method, self.dataset)
        if self.kind == "trained":
            if any(value is None for value in trained):
                raise ValueError("a trained version needs its run, adapter, method and dataset")
        elif (
            self.format_version < 2
            or any(value is not None for value in trained)
            or self.knowledge is None
        ):
            raise ValueError("a documents-only version has documents and no run or adapter")
        return self


@dataclass(frozen=True)
class CheckedPackage:
    manifest: PackageManifest
    info: VersionInfo


def check_package(path: Path) -> CheckedPackage:
    """Open and verify a package zip; raises ``RegistryError`` if anything is off."""
    invalid = RegistryError(422, "registry.invalid_package")
    try:
        with zipfile.ZipFile(path) as package:
            manifest = _checked_manifest(package)
            version = VersionInfo.model_validate_json(package.read(VERSION_FILE))
            if not _expected_files(version, set(manifest.files)) or not _same_documents(
                package, version
            ):
                raise invalid
    except (zipfile.BadZipFile, ValidationError, KeyError, ValueError) as exc:
        raise invalid from exc
    if (
        version.version_id != manifest.version_id
        or version.assistant_id != manifest.assistant_id
        or (version.kind == "trained" and version.adapter_sha256 != manifest.files[ADAPTER_WEIGHTS])
    ):
        raise invalid
    return CheckedPackage(manifest=manifest, info=version)


def _checked_manifest(package: zipfile.ZipFile) -> PackageManifest:
    """The manifest, if it lists exactly the package's files with their right hashes."""
    invalid = RegistryError(422, "registry.invalid_package")
    entries = [i for i in package.infolist() if not i.is_dir()]
    if len(entries) > MAX_PACKAGE_FILES:
        raise invalid
    if sum(i.file_size for i in entries) > MAX_UNPACKED_BYTES or any(
        i.file_size > _RATIO_FLOOR and i.file_size > MAX_RATIO * max(i.compress_size, 1)
        for i in entries
    ):
        raise invalid  # checked before anything is unpacked or hashed
    names = {i.filename for i in entries}
    if MANIFEST_FILE not in names:
        raise invalid
    manifest = PackageManifest.model_validate_json(package.read(MANIFEST_FILE))
    if names - {MANIFEST_FILE} != set(manifest.files):
        raise invalid
    for info in entries:
        expected = manifest.files.get(info.filename)
        if info.filename != MANIFEST_FILE and _sha256(package, info) != expected:
            raise invalid
    return manifest


def _sha256(package: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with package.open(info) as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _same_documents(package: zipfile.ZipFile, version: VersionInfo) -> bool:
    """The index in the package is the one the version names (if it has documents)."""
    if version.knowledge is None:
        return True
    index = _KnowledgeInfo.model_validate_json(package.read(KNOWLEDGE_INDEX))
    return index.knowledge_version_id == version.knowledge.knowledge_version_id


def _expected_files(version: VersionInfo, files: set[str]) -> bool:
    """Only the files this kind of version has: an allow-list, not a deny-list."""
    adapter = {name for name in files if name.startswith(ADAPTER_PREFIX)}
    knowledge = {name for name in files if name.startswith(KNOWLEDGE_PREFIX)}
    if files - adapter - knowledge != REQUIRED_FILES:
        return False
    if version.kind == "trained" and not adapter >= ADAPTER_FILES:
        return False
    if version.kind == "documents" and adapter:
        return False  # serving would load an adapter the version never had
    return knowledge == (KNOWLEDGE_FILES if version.knowledge is not None else set())


def read_report(path: Path) -> bytes:
    with zipfile.ZipFile(path) as package:
        return package.read(REPORT_FILE)


class RegistryStore:
    def __init__(self, store: HubStore) -> None:
        self.store = store
        self._conn = store._conn
        self._lock = store._lock
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # --- reading --------------------------------------------------------------------------

    def registry(self) -> Registry:
        with self._lock:
            rows = self._conn.execute(
                "SELECT assistant_id FROM registry_assistants ORDER BY name"
            ).fetchall()
        return Registry(assistants=[self.assistant(a) for (a,) in rows])

    def assistant(self, assistant_id: str) -> RegistryAssistant:
        with self._lock:
            row = self._conn.execute(
                "SELECT assistant_id, name, project_id, published_version_id "
                "FROM registry_assistants WHERE assistant_id = ?",
                (assistant_id,),
            ).fetchone()
            if row is None:
                raise RegistryError(404, "hub.not_found")
            versions = self._conn.execute(
                f"SELECT {_VERSION_COLUMNS} FROM registry_versions WHERE assistant_id = ? "
                "ORDER BY number",
                (assistant_id,),
            ).fetchall()
        return RegistryAssistant(
            assistant_id=row[0],
            name=row[1],
            project_id=row[2],
            published_version_id=row[3],
            versions=[_version(v) for v in versions],
        )

    def version(self, assistant_id: str, version_id: str) -> RegistryVersion:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_VERSION_COLUMNS} FROM registry_versions "
                "WHERE assistant_id = ? AND version_id = ?",
                (assistant_id, version_id),
            ).fetchone()
        if row is None:
            raise RegistryError(404, "hub.not_found")
        return _version(row)

    # --- submitting -----------------------------------------------------------------------

    def submit(
        self, user: User, package: CheckedPackage, sha256: str, size: int, now: datetime
    ) -> tuple[RegistryVersion, bool]:
        """Register a checked package; returns the version and whether it is new.

        Submitting the same package again is harmless; a different package with the
        same version ID is refused: versions never change.
        """
        manifest, info = package.manifest, package.info
        with self._lock, self._conn:
            owner = self._conn.execute(
                "SELECT project_id FROM registry_assistants WHERE assistant_id = ?",
                (manifest.assistant_id,),
            ).fetchone()
            if owner is not None and owner[0] != manifest.project_id:
                raise RegistryError(409, "registry.other_project")
            existing = self._conn.execute(
                "SELECT package_sha256 FROM registry_versions "
                "WHERE assistant_id = ? AND version_id = ?",
                (manifest.assistant_id, manifest.version_id),
            ).fetchone()
            if existing is not None:
                if existing[0] != sha256:
                    raise RegistryError(409, "registry.version_exists")
                new = False
            else:
                if owner is None:
                    self._conn.execute(
                        "INSERT INTO registry_assistants (assistant_id, name, project_id) "
                        "VALUES (?, ?, ?)",
                        (manifest.assistant_id, manifest.assistant_name, manifest.project_id),
                    )
                elif (
                    user.can("admin")
                    or self._conn.execute(
                        "SELECT 1 FROM registry_versions "
                        "WHERE assistant_id = ? AND submitted_by = ?",
                        (manifest.assistant_id, user.user_id),
                    ).fetchone()
                ):
                    # A new version renames the assistant only if its submitter has built it
                    # before (or is an admin): a teammate's version can't rename it.
                    self._conn.execute(
                        "UPDATE registry_assistants SET name = ? WHERE assistant_id = ?",
                        (manifest.assistant_name, manifest.assistant_id),
                    )
                self._conn.execute(
                    "INSERT INTO registry_versions (assistant_id, version_id, number, state, "
                    "info, submitted_by, submitted_at, package_sha256, package_bytes) "
                    "VALUES (?, ?, ?, 'submitted', ?, ?, ?, ?, ?)",
                    (
                        manifest.assistant_id,
                        manifest.version_id,
                        info.number,
                        info.model_dump_json(),
                        user.user_id,
                        _iso(now),
                        sha256,
                        size,
                    ),
                )
                new = True
        if new:
            self._log(
                user,
                now,
                VersionSubmitted(
                    actor=user.user_id,
                    assistant_id=manifest.assistant_id,
                    version_id=manifest.version_id,
                    run_id=info.run_id,
                    payload=VersionSubmittedPayload(
                        number=info.number,
                        kind=info.kind,
                        dataset_version_id=info.dataset.version_id if info.dataset else None,
                        knowledge_version_id=(
                            info.knowledge.knowledge_version_id if info.knowledge else None
                        ),
                        eval_set_hash=info.eval_set_hash,
                        improved=info.eval_summary.improved,
                        regressed=info.eval_summary.regressed,
                    ),
                ),
            )
        return self.version(manifest.assistant_id, manifest.version_id), new

    # --- review and publication -----------------------------------------------------------

    def review(
        self,
        user: User,
        assistant_id: str,
        version_id: str,
        approve: bool,
        note: str | None,
        now: datetime,
    ) -> RegistryVersion:
        version = self.version(assistant_id, version_id)
        if version.state != "submitted":
            raise RegistryError(409, "registry.wrong_state")
        own = version.submitted_by == user.user_id
        if approve and own and user.role != "admin":
            raise RegistryError(403, "registry.own_version")
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE registry_versions SET state = ?, reviewed_by = ?, reviewed_at = ?, "
                "review_note = ?, self_approved = ? "
                "WHERE assistant_id = ? AND version_id = ? AND state = 'submitted'",
                (
                    "approved" if approve else "rejected",
                    user.user_id,
                    _iso(now),
                    note,
                    int(approve and own),
                    assistant_id,
                    version_id,
                ),
            )
        event: Event = (
            VersionApproved(
                actor=user.user_id,
                assistant_id=assistant_id,
                version_id=version_id,
                payload=VersionApprovedPayload(self_approved=own),
            )
            if approve
            else VersionRejected(
                actor=user.user_id, assistant_id=assistant_id, version_id=version_id
            )
        )
        self._log(user, now, event)
        return self.version(assistant_id, version_id)

    def publish(
        self, user: User, assistant_id: str, version_id: str, now: datetime
    ) -> RegistryAssistant:
        """Publish an approved version; the one published before is retired."""
        version = self.version(assistant_id, version_id)
        if version.state != "approved":
            raise RegistryError(409, "registry.wrong_state")
        previous = self.assistant(assistant_id).published_version_id
        with self._lock, self._conn:
            if previous is not None:
                self._set_state(assistant_id, previous, "retired")
            self._conn.execute(
                "UPDATE registry_versions SET state = 'published', published_by = ?, "
                "published_at = ? WHERE assistant_id = ? AND version_id = ?",
                (user.user_id, _iso(now), assistant_id, version_id),
            )
            self._conn.execute(
                "UPDATE registry_assistants SET published_version_id = ? WHERE assistant_id = ?",
                (version_id, assistant_id),
            )
        self._log(
            user,
            now,
            VersionPublished(
                actor=user.user_id,
                assistant_id=assistant_id,
                version_id=version_id,
                payload=VersionPublishedPayload(previous_version_id=previous),
            ),
        )
        return self.assistant(assistant_id)

    def rollback(
        self, user: User, assistant_id: str, to_version_id: str, now: datetime
    ) -> RegistryAssistant:
        """Publish an earlier, retired version again; the current one is rolled back."""
        current = self.assistant(assistant_id).published_version_id
        if current is None:
            raise RegistryError(409, "registry.nothing_published")
        target = self.version(assistant_id, to_version_id)
        if target.state != "retired":
            raise RegistryError(409, "registry.wrong_state")
        with self._lock, self._conn:
            self._set_state(assistant_id, current, "rolled_back")
            self._conn.execute(
                "UPDATE registry_versions SET state = 'published', published_by = ?, "
                "published_at = ? WHERE assistant_id = ? AND version_id = ?",
                (user.user_id, _iso(now), assistant_id, to_version_id),
            )
            self._conn.execute(
                "UPDATE registry_assistants SET published_version_id = ? WHERE assistant_id = ?",
                (to_version_id, assistant_id),
            )
        self._log(
            user,
            now,
            VersionRolledBack(
                actor=user.user_id,
                assistant_id=assistant_id,
                version_id=to_version_id,
                payload=VersionRolledBackPayload(from_version_id=current),
            ),
        )
        return self.assistant(assistant_id)

    # --- helpers --------------------------------------------------------------------------

    def _set_state(self, assistant_id: str, version_id: str, state: str) -> None:
        self._conn.execute(
            "UPDATE registry_versions SET state = ? WHERE assistant_id = ? AND version_id = ?",
            (state, assistant_id, version_id),
        )

    def _log(self, user: User, now: datetime, event: Event) -> None:
        self.store.append([event], user.user_id, now)


_VERSION_COLUMNS = (
    "assistant_id, version_id, number, state, info, submitted_by, submitted_at, reviewed_by, "
    "reviewed_at, review_note, self_approved, published_by, published_at, package_sha256, "
    "package_bytes"
)


def _version(row: tuple[object, ...]) -> RegistryVersion:
    (
        assistant_id,
        version_id,
        number,
        state,
        info_json,
        submitted_by,
        submitted_at,
        reviewed_by,
        reviewed_at,
        review_note,
        self_approved,
        published_by,
        published_at,
        package_sha256,
        package_bytes,
    ) = row
    info = VersionInfo.model_validate(json.loads(str(info_json)))
    return RegistryVersion.model_validate(
        {
            "assistant_id": assistant_id,
            "version_id": version_id,
            "number": number,
            "state": state,
            "kind": info.kind,
            "run_id": info.run_id,
            "base_model_id": info.base_model.model_id,
            "base_model_revision": info.base_model.revision,
            "base_model_license": info.base_model.license,
            "method": info.method,
            "dataset_name": info.dataset.name if info.dataset else None,
            "dataset_version_id": info.dataset.version_id if info.dataset else None,
            "eval_set_name": info.eval_set_name,
            "eval_set_hash": info.eval_set_hash,
            "improved": info.eval_summary.improved,
            "regressed": info.eval_summary.regressed,
            "unchanged": info.eval_summary.unchanged,
            "knowledge_version_id": (
                info.knowledge.knowledge_version_id if info.knowledge else None
            ),
            "created_by": info.created_by,
            "submitted_by": submitted_by,
            "submitted_at": _parse(str(submitted_at)),
            "reviewed_by": reviewed_by,
            "reviewed_at": _parse(str(reviewed_at)) if reviewed_at else None,
            "review_note": review_note,
            "self_approved": bool(self_approved),
            "published_by": published_by,
            "published_at": _parse(str(published_at)) if published_at else None,
            "package_sha256": package_sha256,
            "package_bytes": package_bytes,
        }
    )
