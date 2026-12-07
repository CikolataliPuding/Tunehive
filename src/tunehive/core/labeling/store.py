"""A labeling job: texts from a dataset file, a label set, and who labeled what.

Layout, inside ``<project>/labeling/<labeling_id>/``::

    labeling.json    the label set, where the texts came from, which columns
    items.jsonl      every text with its current label and suggestion
    history.jsonl    every label change: item, before, after, who, when (append-only)

A file can be fully labeled, partly labeled or not labeled at all: labels found in the
file are kept (as given "by the file"), and people label the rest. New labels can be
added at any time; renaming or merging a label changes the items that have it, and the
history keeps what they were. Nothing here leaves the project.
"""

import json
import re
import secrets
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.analysis import guess_label_column, guess_text_column
from tunehive.core.datasets.loading import dataset_name_from_path, load_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.fileio import write_model_json
from tunehive.core.knowledge.documents import file_sha256

LABELING_DIR = "labeling"
RECORD_FILE = "labeling.json"
ITEMS_FILE = "items.jsonl"
HISTORY_FILE = "history.jsonl"
FROM_FILE = "file"
"""``labeled_by`` for labels that came with the dataset file."""
LABELING_ID = re.compile(r"^\w[\w-]{0,63}$", re.ASCII)
MAX_LABEL_CHARS = 60
MAX_LABELS = 200


class LabelDef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=MAX_LABEL_CHARS)
    description: str = Field(default="", max_length=500)
    """What belongs under this label: shown to the person labeling."""


class LabelingRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    labeling_id: str
    name: str
    source_name: str
    source_sha256: str
    text_column: str
    label_column: str | None
    labels: list[LabelDef]
    created_at: AwareDatetime
    created_by: str

    def label_names(self) -> list[str]:
        return [label.name for label in self.labels]


class Item(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: int
    """The row's position in the source file (0-based)."""
    text: str
    label: str | None = None
    labeled_by: str | None = None
    """A user ID, or ``file`` when the label came with the dataset."""
    suggestion: str | None = None
    confidence: float | None = None
    """How sure the suggestion is, 0 to 1 (the margin over the next label)."""


class Change(BaseModel):
    """One line of ``history.jsonl``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item: int
    before: str | None
    after: str | None
    by: str
    at: AwareDatetime
    reason: Literal["label", "rename", "merge", "delete"] = "label"


class Labeling:
    """One labeling job, read from and written to its folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        record_file = folder / RECORD_FILE
        if not record_file.is_file():
            raise TunehiveError("labeling.not_found", labeling_id=folder.name)
        self.record = LabelingRecord.model_validate_json(record_file.read_text("utf-8"))
        with (folder / ITEMS_FILE).open(encoding="utf-8") as handle:
            self.items = [Item.model_validate_json(line) for line in handle if line.strip()]

    # --- reading --------------------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        """Items per label, in the label set's order (labels without items show 0)."""
        found = Counter(item.label for item in self.items if item.label is not None)
        return {name: found.get(name, 0) for name in self.record.label_names()}

    def labeled(self) -> int:
        return sum(1 for item in self.items if item.label is not None)

    def next_items(self, limit: int = 1) -> list[Item]:
        """Unlabeled items to label next: the ones the suggestions are least sure about
        first (they teach the most), then those without a suggestion, in file order."""

        def order(item: Item) -> tuple[int, float, int]:
            if item.confidence is None:
                return (1, 0.0, item.id)
            return (0, item.confidence, item.id)

        unlabeled = [item for item in self.items if item.label is None]
        return sorted(unlabeled, key=order)[:limit]

    def history(self) -> list[Change]:
        path = self.folder / HISTORY_FILE
        if not path.is_file():
            return []
        with path.open(encoding="utf-8") as handle:
            return [Change.model_validate_json(line) for line in handle if line.strip()]

    # --- labels on items ------------------------------------------------------------------

    def set_label(self, ids: Collection[int], label: str | None, actor: str) -> int:
        """Give these items a label (None: back to unlabeled); returns how many changed."""
        if label is not None and label not in self.record.label_names():
            raise TunehiveError("labeling.unknown_label", label=label)
        changes: list[Change] = []
        now = datetime.now(UTC)
        updated = []
        for item in self.items:
            if item.id in ids and item.label != label:
                changes.append(
                    Change(item=item.id, before=item.label, after=label, by=actor, at=now)
                )
                item = item.model_copy(
                    update={"label": label, "labeled_by": actor if label is not None else None}
                )
            updated.append(item)
        self._save(updated, changes)
        return len(changes)

    def set_suggestions(self, suggestions: dict[int, tuple[str, float]]) -> None:
        """Replace all suggestions (item ID → label, confidence)."""
        updated = []
        for item in self.items:
            found = suggestions.get(item.id)
            updated.append(
                item.model_copy(
                    update={
                        "suggestion": found[0] if found else None,
                        "confidence": round(found[1], 4) if found else None,
                    }
                )
            )
        self._save(updated, [])

    # --- the label set --------------------------------------------------------------------

    def add_label(self, name: str, description: str = "") -> None:
        name = _clean_label(name)
        if name in self.record.label_names():
            raise TunehiveError("labeling.label_exists", label=name)
        if len(self.record.labels) >= MAX_LABELS:
            raise TunehiveError("labeling.too_many_labels", limit=MAX_LABELS)
        labels = [*self.record.labels, LabelDef(name=name, description=description.strip())]
        self._save_record(labels)

    def rename_label(self, old: str, new: str, actor: str) -> None:
        new = _clean_label(new)
        self._require(old)
        if new != old and new in self.record.label_names():
            raise TunehiveError("labeling.label_exists", label=new)
        labels = [
            label.model_copy(update={"name": new}) if label.name == old else label
            for label in self.record.labels
        ]
        self._save_record(labels)
        self._relabel(old, new, actor, "rename")

    def merge_labels(self, source: str, target: str, actor: str) -> None:
        """Move every item of ``source`` to ``target`` and drop ``source``."""
        self._require(source)
        self._require(target)
        if source == target:
            return
        self._save_record([label for label in self.record.labels if label.name != source])
        self._relabel(source, target, actor, "merge")

    def delete_label(self, name: str, actor: str) -> None:
        """Drop a label; its items become unlabeled (the history keeps what they were)."""
        self._require(name)
        self._save_record([label for label in self.record.labels if label.name != name])
        self._relabel(name, None, actor, "delete")

    # --- saving ---------------------------------------------------------------------------

    def _relabel(
        self,
        old: str,
        new: str | None,
        actor: str,
        reason: Literal["rename", "merge", "delete"],
    ) -> None:
        now = datetime.now(UTC)
        changes = []
        updated = []
        for item in self.items:
            if item.label == old:
                changes.append(
                    Change(item=item.id, before=old, after=new, by=actor, at=now, reason=reason)
                )
                item = item.model_copy(
                    update={"label": new, "labeled_by": item.labeled_by if new else None}
                )
            if item.suggestion == old:
                item = item.model_copy(update={"suggestion": new, "confidence": None})
            updated.append(item)
        self._save(updated, changes)

    def _require(self, name: str) -> None:
        if name not in self.record.label_names():
            raise TunehiveError("labeling.unknown_label", label=name)

    def _save_record(self, labels: list[LabelDef]) -> None:
        self.record = self.record.model_copy(update={"labels": labels})
        write_model_json(self.folder / RECORD_FILE, self.record)

    def _save(self, items: list[Item], changes: Sequence[Change]) -> None:
        _write_items(self.folder, items)
        self.items = items
        if changes:
            with (self.folder / HISTORY_FILE).open("a", encoding="utf-8", newline="\n") as handle:
                for change in changes:
                    handle.write(change.model_dump_json() + "\n")


# --- creating and finding labeling jobs ---------------------------------------------------


def labeling_root(project: Project) -> Path:
    return project.root / LABELING_DIR


def create_labeling(
    project: Project,
    source: Path,
    actor: str,
    *,
    text_column: str | None = None,
    label_column: str | None = None,
    labels: Sequence[str] = (),
    name: str | None = None,
) -> Labeling:
    """Start labeling the texts of a dataset file.

    Columns are guessed when not given. Labels already in ``label_column`` become the
    label set (plus ``labels``), and their rows count as labeled by the file.
    """
    rows = load_rows(source).rows
    text_column = text_column or guess_text_column(rows)
    if text_column is None:
        raise TunehiveError("labeling.no_text_column")
    if label_column is None:
        label_column = guess_label_column(rows)
    texts = [_cell(row.get(text_column)) for row in rows]
    if not any(texts):
        raise TunehiveError("labeling.no_texts", column=text_column)
    from_file = [_cell(row.get(label_column)) if label_column else "" for row in rows]
    names = list(dict.fromkeys([*(_clean_label(n) for n in labels), *(n for n in from_file if n)]))
    if len(names) > MAX_LABELS:
        raise TunehiveError("labeling.too_many_labels", limit=MAX_LABELS)
    now = datetime.now(UTC)
    labeling_id = f"l{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    folder = labeling_root(project) / labeling_id
    folder.mkdir(parents=True)
    record = LabelingRecord(
        labeling_id=labeling_id,
        name=(name or dataset_name_from_path(source))[:80],
        source_name=source.name,
        source_sha256=file_sha256(source),
        text_column=text_column,
        label_column=label_column,
        labels=[LabelDef(name=n) for n in names],
        created_at=now,
        created_by=actor,
    )
    items = [
        Item(
            id=i,
            text=text,
            label=from_file[i] or None,
            labeled_by=FROM_FILE if from_file[i] else None,
        )
        for i, text in enumerate(texts)
        if text
    ]
    _write_items(folder, items)
    write_model_json(folder / RECORD_FILE, record)
    return Labeling(folder)


def open_labeling(project: Project, labeling_id: str) -> Labeling:
    if not LABELING_ID.fullmatch(labeling_id):
        raise TunehiveError("labeling.not_found", labeling_id=labeling_id)
    return Labeling(labeling_root(project) / labeling_id)


def list_labelings(project: Project) -> list[LabelingRecord]:
    """The project's labeling jobs, newest first."""
    root = labeling_root(project)
    records = [
        LabelingRecord.model_validate_json((folder / RECORD_FILE).read_text("utf-8"))
        for folder in (root.iterdir() if root.is_dir() else [])
        if (folder / RECORD_FILE).is_file()
    ]
    return sorted(records, key=lambda r: r.created_at, reverse=True)


def _write_items(folder: Path, items: Sequence[Item]) -> None:
    staging = folder / f"{ITEMS_FILE}.new"
    with staging.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")
    staging.replace(folder / ITEMS_FILE)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value).strip()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _clean_label(name: str) -> str:
    cleaned = " ".join(name.split())
    if not cleaned:
        raise TunehiveError("labeling.empty_label")
    if len(cleaned) > MAX_LABEL_CHARS:
        raise TunehiveError("labeling.label_too_long", limit=MAX_LABEL_CHARS)
    return cleaned
