"""The local user's identity.

Each user has a stable ``user_id`` (used as ``actor`` in events) and a display name
they can change freely. Both live in the user's Tunehive home folder, not in a
project, so they follow the user across projects. A Hub token will live there too.
Without a Hub, this local ID is the actor; with a Hub, the Hub's ID replaces it.
"""

import getpass
import os
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.fileio import write_model_json
from tunehive.protocol.events import DisplayName, Id

TUNEHIVE_HOME_ENV = "TUNEHIVE_HOME"
IDENTITY_FILE = "identity.json"


class LocalIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    user_id: Id
    display_name: DisplayName


def tunehive_home() -> Path:
    """``$TUNEHIVE_HOME`` if set, otherwise ``~/.tunehive``."""
    override = os.environ.get(TUNEHIVE_HOME_ENV)
    return Path(override) if override else Path.home() / ".tunehive"


def load_or_create_identity(home: Path | None = None) -> LocalIdentity:
    path = (home or tunehive_home()) / IDENTITY_FILE
    if path.is_file():
        return LocalIdentity.model_validate_json(path.read_text(encoding="utf-8"))
    identity = LocalIdentity(user_id=f"u_{uuid.uuid4().hex[:12]}", display_name=_default_name())
    write_model_json(path, identity)
    return identity


def set_display_name(name: str, home: Path | None = None) -> LocalIdentity:
    current = load_or_create_identity(home)
    updated = LocalIdentity(user_id=current.user_id, display_name=name)
    write_model_json((home or tunehive_home()) / IDENTITY_FILE, updated)
    return updated


def _default_name() -> str:
    try:
        name = getpass.getuser().strip()
    except Exception:
        name = ""
    return name[:64] or "user"
