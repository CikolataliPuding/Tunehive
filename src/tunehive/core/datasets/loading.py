"""Reading dataset files from disk: JSONL, CSV and Parquet.

Rows come back as plain dicts. Common column names from other tools are mapped to
Tunehive's formats (``question``/``answer`` → ``instruction``/``output``, ShareGPT
``conversations`` → ``messages``), and the mapping is reported so the user sees it.
"""

import contextlib
import csv
import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tunehive.core.errors import TunehiveError

SUPPORTED_SUFFIXES = (".jsonl", ".csv", ".parquet")

# Tunehive column ← names other datasets use for it, in order of preference.
_INSTRUCTION_ALIASES = {
    "instruction": ("prompt", "question", "query"),
    "output": ("response", "answer", "completion", "target"),
    "input": ("context",),
}
_SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
}


@dataclass(frozen=True)
class LoadedRows:
    rows: list[dict[str, Any]]
    mapped_columns: dict[str, str] = field(default_factory=dict)
    """Tunehive column → the file's column it was taken from."""


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read any supported dataset file, with common column names mapped."""
    return load_rows(path).rows


def load_rows(path: Path) -> LoadedRows:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        raw = read_jsonl(path)
    elif suffix == ".csv":
        raw = read_csv(path)
    elif suffix == ".parquet":
        raw = read_parquet(path)
    else:
        if not path.exists():
            raise TunehiveError("dataset.file_not_found")
        raise TunehiveError("dataset.unsupported_format", suffix=suffix or "?")
    rows, mapped = map_columns(raw)
    return LoadedRows(rows=rows, mapped_columns=mapped)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into rows. Blank lines are skipped."""
    text = _read_text(path)
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TunehiveError("dataset.invalid_json", line=line_number) from exc
        if not isinstance(row, dict):
            raise TunehiveError("dataset.row_not_object", line=line_number)
        rows.append(row)
    if not rows:
        raise TunehiveError("dataset.empty")
    return rows


def read_csv(path: Path) -> list[dict[str, Any]]:
    """Read a CSV file with a header row. A ``messages`` cell may hold a JSON list."""
    text = _read_text(path)
    # A stream, not lines: quoted cells may contain line breaks.
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise TunehiveError("dataset.empty")
    rows: list[dict[str, Any]] = []
    try:
        for row in reader:
            if None in row:  # more cells than header columns
                raise TunehiveError("dataset.invalid_csv", line=reader.line_num)
            if not any((value or "").strip() for value in row.values()):
                continue
            cleaned: dict[str, Any] = {k: v if v is not None else "" for k, v in row.items()}
            messages = cleaned.get("messages")
            if isinstance(messages, str) and messages.lstrip().startswith("["):
                # Not JSON: left as text, and validation reports an invalid conversation.
                with contextlib.suppress(json.JSONDecodeError):
                    cleaned["messages"] = json.loads(messages)
            rows.append(cleaned)
    except csv.Error as exc:
        raise TunehiveError("dataset.invalid_csv", line=reader.line_num) from exc
    if not rows:
        raise TunehiveError("dataset.empty")
    return rows


def read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not path.is_file():
        raise TunehiveError("dataset.file_not_found")
    try:
        rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    except (OSError, pa.ArrowException) as exc:
        raise TunehiveError("dataset.unreadable_parquet") from exc
    if not rows:
        raise TunehiveError("dataset.empty")
    return rows


def map_columns(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Rename common column names to Tunehive's; returns the rows and what was mapped.

    Only applies when the rows don't use Tunehive's names already, so a file in the
    documented formats is never changed.
    """
    columns = set().union(*(row.keys() for row in rows))
    if "messages" in columns or "instruction" in columns:
        return list(rows), {}
    if "conversations" in columns:
        return [_from_sharegpt(row) for row in rows], {"messages": "conversations"}

    mapping: dict[str, str] = {}
    for target, aliases in _INSTRUCTION_ALIASES.items():
        if target in columns:
            continue
        found = next((alias for alias in aliases if alias in columns), None)
        if found is not None:
            mapping[target] = found
    if "instruction" not in mapping or ("output" not in mapping and "output" not in columns):
        return list(rows), {}  # not recognizable: validation explains what is missing
    renamed = []
    for row in rows:
        new = {k: v for k, v in row.items() if k not in mapping.values()}
        for target, source in mapping.items():
            new[target] = row.get(source)
        renamed.append(new)
    return renamed, mapping


def _from_sharegpt(row: dict[str, Any]) -> dict[str, Any]:
    turns = row.get("conversations")
    if not isinstance(turns, list):
        return {"messages": turns}
    messages = []
    for turn in turns:
        if isinstance(turn, dict) and "from" in turn:
            role = _SHAREGPT_ROLES.get(str(turn.get("from")).lower(), str(turn.get("from")))
            messages.append({"role": role, "content": turn.get("value")})
        else:
            messages.append(turn)
    return {"messages": messages}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise TunehiveError("dataset.file_not_found") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise TunehiveError("dataset.unreadable") from exc


def dataset_name_from_path(path: Path) -> str:
    """A shareable dataset name: the file name without extension, never the path."""
    name = re.sub(r"[\\/:]+", "-", path.stem).strip(" .-~")
    return name or "dataset"
