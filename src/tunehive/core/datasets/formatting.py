"""Turning raw rows into training text, and identifying dataset versions."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError

INSTRUCTION_TEMPLATE_ID = "instruction-v1"

_INSTRUCTION_REQUIRED = ("instruction", "output")


class PreparedDataset(BaseModel):
    """Formatted training text plus the identity of this dataset version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version_id: str
    template_id: str
    texts: list[str]

    @property
    def num_rows(self) -> int:
        return len(self.texts)


def format_instruction_row(row: Mapping[str, Any]) -> str:
    """Format one ``{instruction, input?, output}`` row with the instruction-v1 template."""
    parts = [f"### Instruction:\n{row['instruction'].strip()}"]
    extra_input = row.get("input")
    if isinstance(extra_input, str) and extra_input.strip():
        parts.append(f"### Input:\n{extra_input.strip()}")
    parts.append(f"### Response:\n{row['output'].strip()}")
    return "\n\n".join(parts)


def validate_instruction_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise a plain-language error naming the first problem column and how many rows."""
    for column in _INSTRUCTION_REQUIRED:
        missing = sum(1 for row in rows if not _non_empty_text(row.get(column)))
        if missing:
            raise TunehiveError("dataset.missing_column", column=column, count=missing)
    wrong = sum(1 for row in rows if "input" in row and not isinstance(row["input"], str | None))
    if wrong:
        raise TunehiveError("dataset.wrong_type", column="input", count=wrong)


def prepare_instruction_dataset(rows: Sequence[Mapping[str, Any]], name: str) -> PreparedDataset:
    validate_instruction_rows(rows)
    texts = [format_instruction_row(row) for row in rows]
    return PreparedDataset(
        name=name,
        version_id=dataset_version_id(texts, INSTRUCTION_TEMPLATE_ID),
        template_id=INSTRUCTION_TEMPLATE_ID,
        texts=texts,
    )


def dataset_version_id(texts: Sequence[str], template_id: str) -> str:
    """Content hash of the formatted data and template: same input, same version."""
    digest = hashlib.sha256()
    for part in (template_id, *texts):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return f"sha256:{digest.hexdigest()}"


def _non_empty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
