"""Schemas of the model registry on the Hub: roles, version packages, review states.

A version created in a project is *submitted* to the Hub as a package: a zip with
``package.json`` (this manifest), ``version.json``, ``eval_report.json``, the adapter
files (trained versions) and the search index (versions with documents; a
documents-only version has no adapter). The manifest lists the SHA-256 of every file;
the Hub checks each one, and that the adapter weights match the hash the version
pinned.

States: ``submitted`` → ``approved`` or ``rejected``; ``approved`` → ``published``.
Publishing another version *retires* the current one; a rollback publishes an
earlier version again and marks the current one ``rolled_back``. Versions never
change; only their state does.
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.protocol.events import DisplayName, Id, ModelId, Name

Role = Literal["admin", "reviewer", "builder", "member"]
"""admin: everything, including users. reviewer: approve, reject, publish, roll back.
builder: train (also on servers) and submit versions. member: use published assistants."""
ROLES: tuple[Role, ...] = ("admin", "reviewer", "builder", "member")

VersionState = Literal["submitted", "approved", "rejected", "published", "retired", "rolled_back"]

PACKAGE_FORMAT: Literal[1] = 1
MANIFEST_FILE = "package.json"
PackagePath = Annotated[
    str,
    Field(
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*$",
    ),
]
"""A relative path inside a package: no leading slash, no ``..``, no backslashes."""
Note = Annotated[str, Field(max_length=1000)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PackageManifest(_Model):
    format_version: Literal[1] = PACKAGE_FORMAT
    project_id: Id
    assistant_id: Id
    assistant_name: Name
    version_id: Id
    files: dict[PackagePath, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]]


class RegistryVersion(_Model):
    assistant_id: Id
    version_id: Id
    number: int
    state: VersionState
    kind: Literal["trained", "documents"] = "trained"
    """``documents``: the base model without training, answering from documents only."""
    run_id: Id | None
    base_model_id: ModelId
    base_model_revision: str | None
    base_model_license: str | None
    method: str | None
    dataset_name: str | None
    dataset_version_id: Id | None
    eval_set_name: str | None
    eval_set_hash: Id | None
    improved: int
    regressed: int
    unchanged: int
    knowledge_version_id: Id | None = None
    """The documents the version answers with (RAG), if any."""
    created_by: Id
    """Who made the version in their project."""
    submitted_by: Id
    submitted_at: AwareDatetime
    reviewed_by: Id | None
    reviewed_at: AwareDatetime | None
    review_note: Note | None
    self_approved: bool
    published_by: Id | None
    published_at: AwareDatetime | None
    package_sha256: str
    package_bytes: int


class RegistryAssistant(_Model):
    assistant_id: Id
    name: Name
    project_id: Id
    published_version_id: Id | None
    versions: list[RegistryVersion]


class Registry(_Model):
    assistants: list[RegistryAssistant]


class Review(_Model):
    note: Note | None = None


class Rollback(_Model):
    to_version_id: Id


class RoleChange(_Model):
    role: Role


class TeamUser(_Model):
    user_id: Id
    display_name: DisplayName
    role: Role
    disabled: bool
