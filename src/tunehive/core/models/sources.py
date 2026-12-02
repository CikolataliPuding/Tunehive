"""Where base models come from.

Models are referenced through :class:`ModelRef` so new sources (for example an offline
model repository in Phase 4) can be added without touching training code. A resolved
model has a public ``model_id`` that is safe to put in events: never a local path.
"""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError

ModelSourceKind = Literal["hf", "local"]


class ModelRef(BaseModel):
    """A base model as the user selected it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: ModelSourceKind = "hf"
    ref: str
    """Hugging Face repository id, or a local folder for ``source='local'``."""
    revision: str | None = None


class ResolvedModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: ModelSourceKind
    load_from: str
    """What to pass to ``from_pretrained``. May be a local path: never put it in events."""
    model_id: str
    """Public identifier for events and run records."""
    revision: str | None
    """Exact commit for Hugging Face models, so the run can be reproduced."""
    license: str | None


def resolve_model(ref: ModelRef) -> ResolvedModel:
    """Find the model and pin its revision. Raises ``TunehiveError('model.not_found')``."""
    if ref.source == "local":
        return _resolve_local(Path(ref.ref), ref.revision)
    return _resolve_hf(ref.ref, ref.revision)


def _resolve_local(path: Path, revision: str | None) -> ResolvedModel:
    if not (path / "config.json").is_file():
        raise TunehiveError("model.not_found")
    return ResolvedModel(
        source="local",
        load_from=str(path),
        model_id=local_model_id(path),
        revision=revision,
        license=read_card_license(path / "README.md"),
    )


def _resolve_hf(repo_id: str, revision: str | None) -> ResolvedModel:
    from huggingface_hub import model_info
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    try:
        info = model_info(repo_id, revision=revision)
    except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
        raise TunehiveError("model.not_found") from exc
    except Exception:
        # Offline or the Hub is unreachable: rely on the local cache when loading.
        return ResolvedModel(
            source="hf", load_from=repo_id, model_id=repo_id, revision=revision, license=None
        )
    license_value = info.card_data.get("license") if info.card_data else None
    if isinstance(license_value, list):
        license_value = ",".join(str(item) for item in license_value)
    return ResolvedModel(
        source="hf",
        load_from=repo_id,
        model_id=repo_id,
        revision=info.sha or revision,
        license=str(license_value) if license_value else None,
    )


def model_on_server(model_id: str, revision: str | None, models_dir: Path | None) -> ModelRef:
    """A Hugging Face model as a server finds it: from ``models_dir/<org>/<name>`` if
    it has it there (servers without internet access), else from Hugging Face."""
    if models_dir is not None:
        local = models_dir.joinpath(*model_id.split("/"))
        if (local / "config.json").is_file() and local.resolve().is_relative_to(
            models_dir.resolve()
        ):
            return ModelRef(source="local", ref=str(local))
    return ModelRef(source="hf", ref=model_id, revision=revision)


def local_model_id(path: Path) -> str:
    """Public id for a local model folder: ``local/<folder name>``, never the full path."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", path.resolve().name).strip("-.")
    return f"local/{name or 'model'}"


def read_card_license(readme: Path) -> str | None:
    """Read ``license:`` from a model card's YAML front matter, if present."""
    try:
        lines = readme.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, sep, value = line.partition(":")
        if sep and key.strip() == "license":
            return value.strip().strip("'\"") or None
    return None
