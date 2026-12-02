"""Eval sets: the organization's own test questions, each with its own check type.

One JSON object per line::

    {"prompt": "...", "reference": "...", "check": "rouge_l"}
    {"prompt": "...", "check": "regex", "pattern": "^\\d+ bar$"}
    {"prompt": "...", "check": "contains", "keywords": ["valve", "seal"]}
    {"prompt": "...", "check": "json"}

Optional fields: ``id`` (default ``q1``, ``q2``, ...), ``system`` (a system message
for chat models) and ``input`` (context for the question, such as a passage from a
manual, placed where the training data's ``input`` column was)::

    {"prompt": "Max pressure?", "input": "The pump runs at up to 10 bar.", "check": "json"}
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tunehive.core.datasets.loading import dataset_name_from_path, read_jsonl
from tunehive.core.errors import TunehiveError

CheckType = Literal["exact", "contains", "regex", "json", "rouge_l", "semantic"]
SCORED_CHECKS: frozenset[str] = frozenset({"rouge_l", "semantic"})

_NEEDS_REFERENCE = frozenset({"exact", "rouge_l", "semantic"})


class EvalItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default="", max_length=64)
    prompt: str = Field(min_length=1)
    system: str | None = None
    input: str = ""
    """Context for the question; the instruction format's ``input``."""
    reference: str = ""
    check: CheckType = "rouge_l"
    pattern: str | None = None
    keywords: list[str] | None = None

    @model_validator(mode="after")
    def _check_fields(self) -> Self:
        if self.check in _NEEDS_REFERENCE and not self.reference.strip():
            raise ValueError(f"'{self.check}' checks need a reference answer")
        if self.check == "regex":
            if not self.pattern:
                raise ValueError("'regex' checks need a pattern")
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(f"invalid pattern: {exc}") from exc
        if self.check == "contains" and not (self.keywords or self.reference.strip()):
            raise ValueError("'contains' checks need keywords or a reference")
        return self


class EvalSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    items: list[EvalItem]

    @property
    def hash(self) -> str:
        canonical = json.dumps(
            [_hashed_fields(item) for item in self.items],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hashed_fields(item: EvalItem) -> dict[str, object]:
    fields = item.model_dump()
    if not item.input:
        del fields["input"]  # eval sets without context keep the hash they always had
    return fields


def load_eval_set(path: Path) -> EvalSet:
    rows = read_jsonl(path)
    items: list[EvalItem] = []
    bad_rows: list[int] = []
    for index, row in enumerate(rows, start=1):
        row = {"id": f"q{index}", **row}
        try:
            items.append(EvalItem.model_validate(row))
        except ValidationError:
            bad_rows.append(index)
    if bad_rows:
        raise TunehiveError("evalset.invalid_rows", count=len(bad_rows), first=bad_rows[0])
    ids = [item.id for item in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise TunehiveError("evalset.duplicate_ids", ids=", ".join(duplicates[:5]))
    return EvalSet(name=dataset_name_from_path(path), items=items)
