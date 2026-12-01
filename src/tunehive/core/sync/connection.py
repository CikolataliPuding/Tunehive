"""The user's Hub connection: its address and their token.

Stored in the user's Tunehive home (``hub.json``), never in a project folder, so it
is not shared or committed with the project. The file is created readable by the
user only (on POSIX; on Windows the user profile is private already). The token is
never logged and never shown back in full.
"""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tunehive.core.fileio import write_model_json
from tunehive.core.identity import tunehive_home

CONNECTION_FILE = "hub.json"


class HubConnection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    url: str = Field(max_length=300)
    token: str = Field(min_length=8, max_length=200, repr=False)

    @field_validator("url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        parts = urlsplit(value.strip())
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("the Hub address must start with http:// or https://")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("the Hub address must not contain credentials or a query")
        return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"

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
