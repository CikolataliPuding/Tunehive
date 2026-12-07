"""Suggesting labels from the ones people already gave, and using the labels.

Suggestions come from a small local embedding model (the one the documents use, on
the CPU): each unlabeled text gets the label whose labeled examples it is closest to.
This needs no training and works with a few examples per label; it only suggests, and
a person accepts or changes each one.

Export writes the labeled texts as an instruction dataset (the model learns to answer
with the label) and holds part of them out as an eval set with ``exact`` checks, so
the trained model is tested on texts it never saw.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from tunehive.core.assistants.project import Project
from tunehive.core.datasets.sources import DATA_DIR
from tunehive.core.errors import TunehiveError
from tunehive.core.labeling.store import Item, Labeling
from tunehive.core.text import normalize_text

if TYPE_CHECKING:
    import numpy as np

Embedder = Callable[[Sequence[str]], list[list[float]]]

NEIGHBORS = 5
"""A label's score for a text: the mean similarity to its closest labeled examples."""
MIN_EXAMPLES = 1
"""Labels need at least this many labeled examples to be suggested."""
PROMPT_ID = "label-v1"
PROMPT = "Choose the label for the text below. Labels: {labels}.\n\nText:\n{text}"


class ExportedLabels(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    train_path: Path
    eval_path: Path | None
    train_rows: int
    eval_rows: int
    prompt_id: str = PROMPT_ID


def suggest_labels(labeling: Labeling, embed: Embedder) -> int:
    """Suggest a label for every unlabeled item; returns how many got one.

    Needs at least two labels with labeled examples: with one, there is nothing to
    choose between.
    """
    import numpy as np

    labeled = [item for item in labeling.items if item.label is not None]
    by_label: dict[str, list[int]] = {}
    for index, item in enumerate(labeled):
        assert item.label is not None
        by_label.setdefault(item.label, []).append(index)
    by_label = {label: idx for label, idx in by_label.items() if len(idx) >= MIN_EXAMPLES}
    unlabeled = [item for item in labeling.items if item.label is None]
    if len(by_label) < 2 or not unlabeled:
        labeling.set_suggestions({})
        return 0
    known = _unit(np.asarray(embed([item.text for item in labeled]), dtype=np.float32))
    unknown = _unit(np.asarray(embed([item.text for item in unlabeled]), dtype=np.float32))
    similarity = unknown @ known.T
    names = sorted(by_label)
    scores = np.stack(
        [
            np.sort(similarity[:, by_label[name]], axis=1)[:, -NEIGHBORS:].mean(axis=1)
            for name in names
        ],
        axis=1,
    )
    order = np.argsort(-scores, axis=1)
    suggestions: dict[int, tuple[str, float]] = {}
    for row, item in enumerate(unlabeled):
        best, second = order[row, 0], order[row, 1]
        margin = float(scores[row, best] - scores[row, second])
        suggestions[item.id] = (names[best], max(0.0, min(1.0, margin * 5)))
    labeling.set_suggestions(suggestions)
    return len(suggestions)


def label_prompt(labels: Sequence[str], text: str) -> str:
    return PROMPT.format(labels=", ".join(labels), text=text)


def is_eval_item(item: Item, share: float, seed: int = 0) -> bool:
    """Whether an item is held out for evaluation: by a hash of its normalized text,
    so repeated texts land on the same side and adding items keeps the others put."""
    digest = hashlib.sha256(f"{seed}:{normalize_text(item.text)}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64) < share


def export_labels(
    project: Project, labeling: Labeling, eval_share: float = 0.2, seed: int = 0
) -> ExportedLabels:
    """Write the labeled items into ``data/``: ``<name>-labels-train.jsonl`` as an
    instruction dataset and ``<name>-labels-eval.jsonl`` as an eval set."""
    labeled = [item for item in labeling.items if item.label is not None]
    if not labeled:
        raise TunehiveError("labeling.nothing_labeled")
    names = labeling.record.label_names()
    train: list[dict[str, object]] = []
    evals: list[dict[str, object]] = []
    for item in labeled:
        prompt = label_prompt(names, item.text)
        if is_eval_item(item, eval_share, seed):
            evals.append(
                {"id": f"i{item.id}", "prompt": prompt, "reference": item.label, "check": "exact"}
            )
        else:
            train.append({"instruction": prompt, "output": item.label})
    if not train:
        raise TunehiveError("labeling.nothing_to_train")
    data = project.root / DATA_DIR
    data.mkdir(parents=True, exist_ok=True)
    stem = f"{labeling.record.labeling_id}-labels"
    train_path = _write_jsonl(data / f"{stem}-train.jsonl", train)
    eval_path = _write_jsonl(data / f"{stem}-eval.jsonl", evals) if evals else None
    return ExportedLabels(
        train_path=train_path, eval_path=eval_path, train_rows=len(train), eval_rows=len(evals)
    )


def _unit(matrix: "np.ndarray[Any, Any]") -> "np.ndarray[Any, Any]":
    import numpy as np

    norms = np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12, None)
    unit: np.ndarray[Any, Any] = matrix / norms
    return unit


def _write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> Path:
    staging = path.with_suffix(".jsonl.new")
    with staging.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(path)
    return path
