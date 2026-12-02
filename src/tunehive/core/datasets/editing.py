"""Reviewing and fixing a dataset, row by row, without touching the original file.

A :class:`DatasetEditor` holds the rows of a dataset file (after column mapping), finds
rows that are likely to hurt training (empty fields, the same question twice, very
long or very short answers, an answer that only repeats the question), and records
every change. Saving writes a *new* JSONL file next to an ``.edit.json`` record of
where it came from and what changed; the original stays as it was, so every dataset
version remains traceable.
"""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tunehive.core.datasets.formatting import DatasetFormat, detect_format, prepare_dataset
from tunehive.core.datasets.loading import load_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.knowledge.documents import file_sha256
from tunehive.core.text import normalize_text

Issue = Literal["empty", "duplicate", "too_long", "short_answer", "repeats_question"]
ISSUES: tuple[Issue, ...] = ("empty", "duplicate", "too_long", "short_answer", "repeats_question")
Label = Literal["reviewed", "needs_fix", "from_feedback"]
LABELS: tuple[Label, ...] = ("reviewed", "needs_fix", "from_feedback")
INSTRUCTION_FIELDS = ("instruction", "input", "output")
ROLES = ("system", "user", "assistant")

LONG_CHARS = 6000
"""Longer examples are probably cut off at common max lengths (see the length check)."""
SHORT_ANSWER_CHARS = 3
EDIT_SUFFIX = ".edit.json"


@dataclass
class Row:
    row_id: int
    """Stable within the editor: the original position, or a new number for added rows."""
    data: dict[str, Any]
    deleted: bool = False
    labels: set[Label] = field(default_factory=set)
    origin: Literal["file", "added", "feedback"] = "file"
    note: str = ""
    """Where an added row came from, shown to the user (for example the feedback)."""


class EditRecord(BaseModel):
    """What a saved, edited dataset was made from: saved next to it as ``.edit.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    source_name: str
    source_sha256: str
    saved_at: AwareDatetime
    edited_by: str
    rows_before: int
    rows_after: int
    changed: int
    added: int
    removed: int
    from_feedback: int
    labels: dict[str, list[Label]]
    """Labels by row number in the saved file (1-based), e.g. reviewed rows."""


class DatasetEditor:
    def __init__(self, path: Path, rows: list[dict[str, Any]], dataset_format: DatasetFormat):
        self.path = path
        self.format: DatasetFormat = dataset_format
        self.rows: list[Row] = [
            Row(row_id=i, data=_clean(r, dataset_format)) for i, r in enumerate(rows)
        ]
        self._original = {row.row_id: json.dumps(row.data, sort_keys=True) for row in self.rows}
        self._next_id = len(rows)

    @classmethod
    def open(cls, path: Path) -> "DatasetEditor":
        loaded = load_rows(path)
        if not loaded.rows:
            raise TunehiveError("dataset.empty")
        return cls(path, loaded.rows, detect_format(loaded.rows))

    # --- reading --------------------------------------------------------------------------

    def get(self, row_id: int) -> Row:
        for row in self.rows:
            if row.row_id == row_id:
                return row
        raise KeyError(row_id)

    def live_rows(self) -> list[Row]:
        return [row for row in self.rows if not row.deleted]

    def question(self, row: Row) -> str:
        if self.format == "instruction":
            return str(row.data.get("instruction", ""))
        users = [m["content"] for m in row.data.get("messages", []) if m["role"] == "user"]
        return users[-1] if users else ""

    def answer(self, row: Row) -> str:
        if self.format == "instruction":
            return str(row.data.get("output", ""))
        replies = [m["content"] for m in row.data.get("messages", []) if m["role"] == "assistant"]
        return replies[-1] if replies else ""

    def issues(self) -> dict[int, list[Issue]]:
        """Likely problems per live row (rows without problems are left out)."""
        live = self.live_rows()
        seen = Counter(normalize_text(self.question(r)) for r in live)
        found: dict[int, list[Issue]] = {}
        for row in live:
            problems: list[Issue] = []
            question, answer = self.question(row), self.answer(row)
            if not question.strip() or not answer.strip() or self._has_empty_turn(row):
                problems.append("empty")
            if question.strip() and seen[normalize_text(question)] > 1:
                problems.append("duplicate")
            if len(json.dumps(row.data, ensure_ascii=False)) > LONG_CHARS:
                problems.append("too_long")
            if answer.strip() and len(answer.strip()) <= SHORT_ANSWER_CHARS:
                problems.append("short_answer")
            if answer.strip() and normalize_text(answer) == normalize_text(question):
                problems.append("repeats_question")
            if problems:
                found[row.row_id] = problems
        return found

    def is_changed(self, row: Row) -> bool:
        original = self._original.get(row.row_id)
        return original is not None and original != json.dumps(row.data, sort_keys=True)

    # --- editing --------------------------------------------------------------------------

    def update(self, row_id: int, data: dict[str, Any]) -> Row:
        row = self.get(row_id)
        row.data = _clean(data, self.format)
        return row

    def delete(self, row_id: int) -> None:
        self.get(row_id).deleted = True

    def restore(self, row_id: int) -> None:
        self.get(row_id).deleted = False

    def add(
        self,
        data: dict[str, Any] | None = None,
        origin: Literal["added", "feedback"] = "added",
        labels: Iterable[Label] = (),
        note: str = "",
    ) -> Row:
        if data is None:
            data = (
                {"instruction": "", "input": "", "output": ""}
                if self.format == "instruction"
                else {
                    "messages": [
                        {"role": "user", "content": ""},
                        {"role": "assistant", "content": ""},
                    ]
                }
            )
        row = Row(
            row_id=self._next_id,
            data=_clean(data, self.format),
            origin=origin,
            labels=set(labels),
            note=note,
        )
        self._next_id += 1
        self.rows.append(row)
        return row

    def add_question(self, question: str, answer: str, note: str = "") -> Row:
        """A question and answer as a row of this dataset's format (from feedback)."""
        data: dict[str, Any] = (
            {"instruction": question, "input": "", "output": answer}
            if self.format == "instruction"
            else {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
        return self.add(data, origin="feedback", labels=("from_feedback", "needs_fix"), note=note)

    def set_label(self, row_id: int, label: Label, on: bool) -> None:
        labels = self.get(row_id).labels
        if on:
            labels.add(label)
        else:
            labels.discard(label)

    def remove_duplicates(self) -> int:
        """Delete later rows that ask the same question as an earlier one."""
        seen: set[str] = set()
        removed = 0
        for row in self.live_rows():
            key = normalize_text(self.question(row))
            if not key:
                continue
            if key in seen:
                row.deleted = True
                removed += 1
            else:
                seen.add(key)
        return removed

    def remove_empty(self) -> int:
        removed = 0
        for row_id, problems in self.issues().items():
            if "empty" in problems:
                self.delete(row_id)
                removed += 1
        return removed

    def summary(self) -> dict[str, int]:
        live = self.live_rows()
        return {
            "rows": len(live),
            "changed": sum(1 for r in live if r.origin == "file" and self.is_changed(r)),
            "added": sum(1 for r in live if r.origin != "file"),
            "removed": sum(1 for r in self.rows if r.deleted and r.origin == "file"),
            "from_feedback": sum(1 for r in live if r.origin == "feedback"),
        }

    # --- saving ---------------------------------------------------------------------------

    def save(self, target: Path, actor: str) -> EditRecord:
        """Write the live rows as a new JSONL file and its ``.edit.json`` record.

        Refuses to overwrite the original, and refuses rows that training would
        refuse (the same checks as the dataset step), with a plain message.
        """
        if target.resolve() == self.path.resolve():
            raise TunehiveError("editor.same_file")
        live = self.live_rows()
        rows = [row.data for row in live]
        if not rows:
            raise TunehiveError("dataset.empty")
        prepare_dataset(rows, name=target.stem, dataset_format=self.format)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for data in rows:
                handle.write(json.dumps(data, ensure_ascii=False) + "\n")
        partial.replace(target)
        summary = self.summary()
        record = EditRecord(
            source_name=self.path.name,
            source_sha256=file_sha256(self.path),
            saved_at=datetime.now(UTC),
            edited_by=actor,
            rows_before=len(self._original),
            rows_after=len(rows),
            changed=summary["changed"],
            added=summary["added"],
            removed=summary["removed"],
            from_feedback=summary["from_feedback"],
            labels={
                str(number): sorted(row.labels)
                for number, row in enumerate(live, start=1)
                if row.labels
            },
        )
        record_path = target.with_name(target.stem + EDIT_SUFFIX)
        record_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record

    def suggested_target(self) -> Path:
        """``<name>-edited.jsonl`` next to the original, numbered if it exists."""
        stem = self.path.stem.removesuffix("-edited")
        candidate = self.path.with_name(f"{stem}-edited.jsonl")
        number = 2
        while candidate.exists():
            candidate = self.path.with_name(f"{stem}-edited-{number}.jsonl")
            number += 1
        return candidate

    def _has_empty_turn(self, row: Row) -> bool:
        if self.format != "chat":
            return False
        return any(not m["content"].strip() for m in row.data.get("messages", []))


def read_edit_record(path: Path) -> EditRecord | None:
    record = path.with_name(path.stem + EDIT_SUFFIX)
    if not record.is_file():
        return None
    return EditRecord.model_validate_json(record.read_text(encoding="utf-8"))


def _clean(data: dict[str, Any], dataset_format: DatasetFormat) -> dict[str, Any]:
    """Only the fields training uses, as text; other columns are dropped on save."""
    if dataset_format == "instruction":
        return {name: str(data.get(name) or "") for name in INSTRUCTION_FIELDS}
    messages = data.get("messages") or []
    cleaned = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content") or "")}
        for m in messages
        if isinstance(m, dict) and m.get("role") in ROLES
    ]
    return {"messages": cleaned}
