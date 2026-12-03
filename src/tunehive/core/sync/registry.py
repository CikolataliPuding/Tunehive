"""Submitting a version to the team's registry on the Hub.

A version is packed into one zip: ``package.json`` (a manifest with the SHA-256 of
every file), ``version.json``, ``eval_report.json``, the adapter folder (trained
versions) and the version's copy of the search index (versions with documents). The
adapter must still be the one the version pinned; a changed adapter is refused here,
before anything is sent. A documents-only version has no adapter.
"""

import tempfile
import zipfile
from pathlib import Path

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import (
    ADAPTER_WEIGHTS,
    KNOWLEDGE_COPY,
    REPORT_COPY,
    VERSION_FILE,
    get_version,
    version_adapter_dir,
    versions_dir,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.sync.client import HubClient
from tunehive.core.sync.remote import file_sha256
from tunehive.core.training.types import ADAPTER_DIR
from tunehive.protocol.registry import MANIFEST_FILE, PackageManifest, RegistryVersion


def build_package(project: Project, assistant_id: str, version_id: str, target: Path) -> str:
    """Write the version's package zip to ``target``; returns the zip's SHA-256."""
    assistant = project.get_assistant(assistant_id)
    version = get_version(project, assistant_id, version_id)
    folder = versions_dir(project, assistant_id) / version_id
    files: dict[str, Path] = {
        VERSION_FILE: folder / VERSION_FILE,
        REPORT_COPY: folder / REPORT_COPY,
    }
    if version.kind == "trained":
        adapter = version_adapter_dir(project, version)
        weights = adapter / ADAPTER_WEIGHTS
        if not weights.is_file() or file_sha256(weights) != version.adapter_sha256:
            raise TunehiveError("export.adapter_changed", version_id=version_id)
        for path in sorted(adapter.rglob("*")):
            if path.is_file():
                files[f"{ADAPTER_DIR}/{path.relative_to(adapter).as_posix()}"] = path
    if version.knowledge is not None:
        knowledge = folder / KNOWLEDGE_COPY
        for path in sorted(knowledge.iterdir()):
            files[f"{KNOWLEDGE_COPY}/{path.name}"] = path
    manifest = PackageManifest(
        project_id=project.file.project_id,
        assistant_id=assistant_id,
        assistant_name=assistant.name,
        version_id=version_id,
        files={name: file_sha256(path) for name, path in files.items()},
    )
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr(MANIFEST_FILE, manifest.model_dump_json(indent=2))
        for name, path in files.items():
            package.write(path, name)
    return file_sha256(target)


def submit_version(
    client: HubClient, project: Project, assistant_id: str, version_id: str
) -> RegistryVersion:
    """Pack and upload a version; submitting the same version again is harmless."""
    with tempfile.TemporaryDirectory() as scratch:
        package = Path(scratch) / f"{version_id}.zip"
        sha = build_package(project, assistant_id, version_id, package)
        return client.submit_version(assistant_id, version_id, package, sha)
