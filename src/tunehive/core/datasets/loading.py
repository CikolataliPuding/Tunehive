"""Reading dataset files from disk."""

import json
import re
from pathlib import Path
from typing import Any

from tunehive.core.errors import TunehiveError


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into rows. Blank lines are skipped."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise TunehiveError("dataset.file_not_found") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise TunehiveError("dataset.unreadable") from exc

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


def dataset_name_from_path(path: Path) -> str:
    """A shareable dataset name: the file name without extension, never the path."""
    name = re.sub(r"[\\/:]+", "-", path.stem).strip(" .-~")
    return name or "dataset"
