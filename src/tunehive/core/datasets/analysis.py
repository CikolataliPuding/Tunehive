"""A first look at a dataset file before training or labeling it.

:func:`analyze_rows` reports what is in the rows without changing them: which columns
are filled, what kind of data it is (instruction, chat, labeled text, or something
else), repeated and empty rows, text lengths, the languages, and, when a column holds
labels, how many rows are labeled and how evenly. :func:`cluster_texts` groups texts by
topic with an embedding model, so unlabeled data shows which labels it may need.

Everything here is metadata for the person looking at it: nothing goes into events.
"""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.text import normalize_text, words

Embedder = Callable[[Sequence[str]], list[list[float]]]
DataKind = Literal["instruction", "chat", "labeled", "unknown"]
ColumnKind = Literal["text", "number", "boolean", "list", "object", "empty", "mixed"]
Language = Literal["tr", "en", "other"]

LABEL_COLUMNS = (
    "label",
    "labels",
    "category",
    "class",
    "tag",
    "intent",
    "etiket",
    "kategori",
    "sinif",
    "sınıf",
)
"""Column names that usually hold a label, in order of preference."""
TEXT_COLUMNS = ("text", "content", "sentence", "body", "message", "metin", "icerik", "içerik")
MAX_LABELS_SHOWN = 50
MAX_DISTINCT_COUNTED = 1000
CLUSTER_ITERATIONS = 25

_TURKISH_LETTERS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TURKISH_WORDS = frozenset(
    {"ve", "bir", "bu", "için", "ile", "da", "de", "olarak", "çok", "daha", "ne", "gibi"}
)
_ENGLISH_WORDS = frozenset(
    {"the", "and", "of", "to", "is", "in", "for", "with", "that", "this", "are", "was"}
)
_STOPWORDS = _TURKISH_WORDS | _ENGLISH_WORDS | frozenset({"a", "an", "it", "on", "be", "as"})


class ColumnStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    filled: int
    """Rows where the column has a non-empty value."""
    kind: ColumnKind
    distinct: int
    """Different values (counted up to :data:`MAX_DISTINCT_COUNTED`)."""


class LengthStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shortest: int
    median: int
    longest: int
    over_limit: int
    """Rows longer than ``limit`` characters (likely cut at common max lengths)."""
    limit: int


class LabelStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    column: str
    labeled: int
    unlabeled: int
    counts: dict[str, int]
    """Rows per label, most common first (the :data:`MAX_LABELS_SHOWN` most common)."""
    distinct: int
    imbalance: float | None
    """Most common label's count divided by the least common's (None with one label)."""


class Cluster(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    size: int
    terms: list[str]
    """Words that set this group apart, most telling first."""
    examples: list[int]
    """Row numbers (0-based) closest to the group's center."""


class DatasetAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    kind: DataKind
    text_column: str | None
    """The column the text checks read (None for instruction and chat data)."""
    columns: list[ColumnStats]
    duplicates: int
    """Rows whose text repeats an earlier row (after normalization)."""
    empty: int
    """Rows with no text at all."""
    lengths: LengthStats | None
    languages: dict[str, int]
    labels: LabelStats | None


# --- the analysis ----------------------------------------------------------------------


def analyze_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    text_column: str | None = None,
    label_column: str | None = None,
    length_limit: int = 6000,
) -> DatasetAnalysis:
    """Describe ``rows``. Text and label columns are guessed when not given."""
    kind = data_kind(rows, label_column)
    has_text_column = kind in ("labeled", "unknown")
    text_column = (text_column or guess_text_column(rows)) if has_text_column else None
    if label_column is None and kind == "labeled":
        label_column = guess_label_column(rows)
    texts = [row_text(row, kind, text_column) for row in rows]
    return DatasetAnalysis(
        rows=len(rows),
        kind=kind,
        text_column=text_column,
        columns=column_stats(rows),
        duplicates=_duplicates(texts),
        empty=sum(1 for t in texts if not t.strip()),
        lengths=_lengths(texts, length_limit),
        languages=dict(Counter(guess_language(t) for t in texts if t.strip())),
        labels=label_stats(rows, label_column) if label_column else None,
    )


def data_kind(rows: Sequence[Mapping[str, Any]], label_column: str | None = None) -> DataKind:
    columns = _columns(rows)
    if "messages" in columns:
        return "chat"
    if "instruction" in columns and "output" in columns:
        return "instruction"
    if label_column is not None or guess_label_column(rows) is not None:
        return "labeled"
    return "unknown"


def row_text(row: Mapping[str, Any], kind: DataKind, text_column: str | None) -> str:
    """The text of a row that the checks read."""
    if kind == "chat":
        messages = row.get("messages")
        if not isinstance(messages, list):
            return ""
        return "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, Mapping))
    if kind == "instruction":
        parts = (row.get(name) for name in ("instruction", "input", "output"))
        return "\n".join(str(p) for p in parts if p)
    value = row.get(text_column) if text_column else None
    return _as_text(value)


def guess_label_column(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """A column named like a label column (``label``, ``category``, ``etiket``, ...)."""
    columns = {c.casefold(): c for c in _columns(rows)}
    return next((columns[name] for name in LABEL_COLUMNS if name in columns), None)


def guess_text_column(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """A column named like a text column, else the column with the longest texts."""
    columns = _columns(rows)
    by_name = {c.casefold(): c for c in columns}
    named = next((by_name[name] for name in TEXT_COLUMNS if name in by_name), None)
    if named is not None:
        return named
    label = guess_label_column(rows)
    totals = {
        column: sum(len(row[column]) for row in rows if isinstance(row.get(column), str))
        for column in columns
        if column != label
    }
    best = max(totals, key=lambda c: totals[c], default=None)
    return best if best is not None and totals[best] > 0 else None


def column_stats(rows: Sequence[Mapping[str, Any]]) -> list[ColumnStats]:
    stats = []
    for column in _columns(rows):
        values = [row.get(column) for row in rows]
        filled = [v for v in values if not _is_empty(v)]
        kinds = {_kind(v) for v in filled}
        kind: ColumnKind = "empty" if not kinds else kinds.pop() if len(kinds) == 1 else "mixed"
        distinct: set[str] = set()
        for value in filled:
            if len(distinct) >= MAX_DISTINCT_COUNTED:
                break
            distinct.add(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))
        stats.append(
            ColumnStats(name=column, filled=len(filled), kind=kind, distinct=len(distinct))
        )
    return stats


def label_stats(rows: Sequence[Mapping[str, Any]], column: str) -> LabelStats:
    labels = [_as_text(row.get(column)).strip() for row in rows]
    counts = Counter(label for label in labels if label)
    labeled = sum(counts.values())
    common = counts.most_common()
    return LabelStats(
        column=column,
        labeled=labeled,
        unlabeled=len(rows) - labeled,
        counts=dict(common[:MAX_LABELS_SHOWN]),
        distinct=len(counts),
        imbalance=round(common[0][1] / common[-1][1], 2) if len(common) > 1 else None,
    )


def guess_language(text: str) -> Language:
    """Turkish, English or other, from letters and common words: a rough guess for an
    overview (mixed or very short texts can be wrong), not a language detector."""
    tokens = words(text)
    if not tokens:
        return "other"
    turkish = sum(1 for t in tokens if t in _TURKISH_WORDS) + 2 * len(
        _TURKISH_LETTERS.findall(text)
    )
    english = sum(1 for t in tokens if t in _ENGLISH_WORDS)
    if turkish == 0 and english == 0:
        return "other"
    return "tr" if turkish >= english else "en"


# --- topic groups ----------------------------------------------------------------------


def cluster_texts(
    texts: Sequence[str], embed: Embedder, groups: int | None = None, seed: int = 0
) -> list[Cluster]:
    """Group texts by meaning (k-means over normalized embeddings), largest first.

    ``groups`` defaults to about the square root of half the texts, between 2 and 12.
    Deterministic for the same texts, embeddings and seed.
    """
    import numpy as np

    indexed = [(i, t) for i, t in enumerate(texts) if t.strip()]
    if len(indexed) < 2:
        return []
    count = groups or max(2, min(12, round(math.sqrt(len(indexed) / 2))))
    count = min(count, len(indexed))
    vectors = np.asarray(embed([t for _, t in indexed]), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    order = sorted(range(len(indexed)), key=lambda i: _rank(seed, indexed[i][1]))
    centers = vectors[order[:count]].copy()
    assigned = np.zeros(len(indexed), dtype=int)
    for _ in range(CLUSTER_ITERATIONS):
        assigned = np.argmax(vectors @ centers.T, axis=1)
        for c in range(count):
            members = vectors[assigned == c]
            if len(members):
                center = members.mean(axis=0)
                centers[c] = center / max(float(np.linalg.norm(center)), 1e-12)
    clusters = []
    all_counts = Counter(w for _, t in indexed for w in set(_content_words(t)))
    for c in range(count):
        members = [k for k in range(len(indexed)) if assigned[k] == c]
        if not members:
            continue
        closest = sorted(members, key=lambda k: -float(vectors[k] @ centers[c]))
        clusters.append(
            Cluster(
                size=len(members),
                terms=_telling_terms([indexed[k][1] for k in members], all_counts, len(indexed)),
                examples=[indexed[k][0] for k in closest[:3]],
            )
        )
    return sorted(clusters, key=lambda cluster: -cluster.size)


def _telling_terms(texts: Sequence[str], everywhere: Counter[str], total: int) -> list[str]:
    """Words frequent in these texts and rarer elsewhere (a simple TF-IDF)."""
    here = Counter(w for t in texts for w in set(_content_words(t)))
    scores = {w: n * math.log((total + 1) / (everywhere[w] + 1)) for w, n in here.items() if n > 1}
    return [w for w, _ in sorted(scores.items(), key=lambda i: (-i[1], i[0]))[:5]]


def _content_words(text: str) -> list[str]:
    return [w for w in words(text) if len(w) > 2 and w not in _STOPWORDS and not w.isdigit()]


# --- helpers ---------------------------------------------------------------------------


def _columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        for key in row:
            seen.setdefault(str(key), None)
    return list(seen)


def _is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip()) or value == []


def _kind(value: object) -> ColumnKind:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return "text"


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def _duplicates(texts: Sequence[str]) -> int:
    seen: set[str] = set()
    repeated = 0
    for text in texts:
        key = normalize_text(text)
        if not key:
            continue
        if key in seen:
            repeated += 1
        seen.add(key)
    return repeated


def _lengths(texts: Sequence[str], limit: int) -> LengthStats | None:
    sizes = [len(t) for t in texts if t.strip()]
    if not sizes:
        return None
    return LengthStats(
        shortest=min(sizes),
        median=int(median(sizes)),
        longest=max(sizes),
        over_limit=sum(1 for s in sizes if s > limit),
        limit=limit,
    )


def _rank(seed: int, text: str) -> int:
    return int(hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()[:16], 16)
