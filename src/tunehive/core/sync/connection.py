"""The user's Hub connection: its address and their token.

Stored in the user's Tunehive home (``hub.json``), never in a project folder, so it
is not shared or committed with the project. The file is created readable by the
user only (on POSIX; on Windows the user profile is private already). The token is
never logged and never shown back in full.

``https://`` addresses are verified against the system's trusted certificates. A Hub
with a certificate from the organization's own CA needs that CA: it is copied next to
this file (``hub-ca.pem``), never into a project, and then it is the only CA trusted
for the Hub. Verification is never turned off.
"""

import os
import ssl
import tempfile
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json
from tunehive.core.identity import tunehive_home

CONNECTION_FILE = "hub.json"
CA_FILE = "hub-ca.pem"
WORKER_CA_FILE = "worker-ca.pem"
CA_FILES = (CA_FILE, WORKER_CA_FILE)
CA_INVALID = "hub.ca_bundle_invalid"
MAX_CA_BYTES = 1024 * 1024


class HubConnection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    url: str = Field(max_length=300)
    token: str = Field(min_length=8, max_length=200, repr=False)
    ca_bundle: str | None = Field(default=None, max_length=1000)
    """A PEM file with the CA that signed the Hub's certificate (absolute path, in the
    user's Tunehive home); None trusts the system's certificates."""

    @field_validator("url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        parts = urlsplit(value.strip())
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("the Hub address must start with http:// or https://")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("the Hub address must not contain credentials or a query")
        return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"

    @field_validator("ca_bundle")
    @classmethod
    def _absolute(cls, value: str | None) -> str | None:
        if value is not None and not Path(value).is_absolute():
            raise ValueError("the CA certificate path must be absolute")
        return value

    def masked_token(self) -> str:
        return self.token[:9] + "…" if len(self.token) > 12 else "…"


def connection_path(home: Path | None = None) -> Path:
    return (home or tunehive_home()) / CONNECTION_FILE


def load_connection(home: Path | None = None) -> HubConnection | None:
    path = connection_path(home)
    if not path.is_file():
        return None
    return HubConnection.model_validate_json(path.read_text(encoding="utf-8"))


def save_connection(connection: HubConnection, home: Path | None = None) -> None:
    write_model_json(connection_path(home), connection)  # mkstemp: mode 0600 on POSIX


def forget_connection(home: Path | None = None) -> None:
    connection_path(home).unlink(missing_ok=True)


def ca_context(path: Path) -> ssl.SSLContext:
    """A TLS context that trusts only the CA certificates in ``path`` (PEM).

    Raises ``TunehiveError("hub.ca_bundle_invalid")`` if the file is missing, too large
    or holds no usable certificate: never a silent fallback to no verification.
    """
    try:
        if path.stat().st_size > MAX_CA_BYTES:
            raise TunehiveError(CA_INVALID)
        context = ssl.create_default_context(cafile=str(path))
    except (OSError, UnicodeDecodeError) as exc:  # ssl.SSLError is an OSError
        raise TunehiveError(CA_INVALID) from exc
    if not context.get_ca_certs():
        raise TunehiveError(CA_INVALID)
    return context


def install_ca_bundle(source: Path, home: Path | None = None, name: str = CA_FILE) -> Path:
    """Copy a CA certificate next to the Hub connection (readable by the user only).

    Only the certificates the TLS library read from ``source`` are written (as PEM),
    never the file's other bytes; ``name`` is one of :data:`CA_FILES` (the worker keeps
    its own). Returns where it now is.
    """
    if name not in CA_FILES:
        raise ValueError("not a CA file name")
    certificates = ca_context(source).get_ca_certs(binary_form=True)
    data = "".join(ssl.DER_cert_to_PEM_cert(der) for der in certificates).encode("ascii")
    target = (home or tunehive_home()) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=".partial")  # mode 0600
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target
