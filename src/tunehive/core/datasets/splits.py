"""Train / validation splits that are deterministic, stable and leak-free.

* Exact duplicates (after normalization) are dropped before splitting.
* Examples are grouped by their normalized prompt, so the same question never lands
  on both sides. A chat conversation is one example, so it is never split apart.
* Groups are ranked by a hash of the seed and the prompt, and validation takes groups
  from the top of that ranking. Adding rows later keeps existing groups' relative order,
  so they stay on the same side (except at the boundary).
* Size: ``fraction`` of the examples, at least ``min_examples``, at most
  ``max_fraction``. Below ``min_dataset`` examples there is no validation split.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.text import normalize_text

SPLIT_ALGORITHM = "prompt-hash-rank-v1"

Example = dict[str, Any]


class SplitSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fraction: float = Field(default=0.1, gt=0, lt=0.5)
    min_examples: int = Field(default=50, ge=1)
    max_fraction: float = Field(default=0.2, gt=0, lt=0.5)
    min_dataset: int = Field(default=20, ge=2)
    seed: int = 0


class SplitWarning(BaseModel):
    """A message key (see ``tunehive.core.errors``) and its parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    params: dict[str, int | str] = Field(default_factory=dict)


class SplitInfo(BaseModel):
    """What went into validation, stored in run and version records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["split", "file", "none"]
    algorithm: str = SPLIT_ALGORITHM
    seed: int | None = None
    train_rows: int
    validation_rows: int
    dropped_duplicates: int
    validation_hashes: list[str]
    warnings: list[SplitWarning] = Field(default_factory=list)


class SplitResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    train: list[Example]
    validation: list[Example]
    info: SplitInfo


def prompt_key(example: Mapping[str, Any]) -> str:
    """Normalized prompt: examples with equal keys ask the same question."""
    return _canonical(_normalize(example["prompt"]))


def example_hash(example: Mapping[str, Any]) -> str:
    """Short content hash of a normalized example."""
    canonical = _canonical(
        {"prompt": _normalize(example["prompt"]), "completion": _normalize(example["completion"])}
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def deduplicate(examples: Sequence[Example]) -> tuple[list[Example], int]:
    seen: set[str] = set()
    unique: list[Example] = []
    for example in examples:
        digest = example_hash(example)
        if digest not in seen:
            seen.add(digest)
            unique.append(example)
    return unique, len(examples) - len(unique)


def split_examples(examples: Sequence[Example], settings: SplitSettings) -> SplitResult:
    unique, dropped = deduplicate(examples)
    total = len(unique)
    if total < settings.min_dataset:
        return _no_validation(
            unique, dropped, SplitWarning(key="validation.skipped_small", params={"count": total})
        )

    target = max(math.ceil(settings.fraction * total), settings.min_examples)
    target = max(1, min(target, math.floor(settings.max_fraction * total)))

    groups: dict[str, list[int]] = {}
    for index, example in enumerate(unique):
        groups.setdefault(prompt_key(example), []).append(index)
    ranked = sorted(groups, key=lambda key: _rank(settings.seed, key))

    validation_indexes: set[int] = set()
    for key in ranked:
        if len(validation_indexes) >= target:
            break
        validation_indexes.update(groups[key])

    validation = [unique[i] for i in sorted(validation_indexes)]
    train = [example for i, example in enumerate(unique) if i not in validation_indexes]
    warnings = []
    if len(validation) < settings.min_examples:
        warnings.append(SplitWarning(key="validation.small", params={"count": len(validation)}))
    return SplitResult(
        train=train,
        validation=validation,
        info=SplitInfo(
            source="split",
            seed=settings.seed,
            train_rows=len(train),
            validation_rows=len(validation),
            dropped_duplicates=dropped,
            validation_hashes=sorted(example_hash(e) for e in validation),
            warnings=warnings,
        ),
    )


def use_validation_file(
    examples: Sequence[Example], validation_examples: Sequence[Example]
) -> SplitResult:
    """Use a separate validation set; training examples with the same prompt are removed."""
    train, dropped = deduplicate(examples)
    validation, _ = deduplicate(validation_examples)
    validation_keys = {prompt_key(e) for e in validation}
    kept = [e for e in train if prompt_key(e) not in validation_keys]
    warnings = []
    if len(kept) < len(train):
        warnings.append(
            SplitWarning(
                key="validation.overlaps_training", params={"count": len(train) - len(kept)}
            )
        )
    return SplitResult(
        train=kept,
        validation=list(validation),
        info=SplitInfo(
            source="file",
            train_rows=len(kept),
            validation_rows=len(validation),
            dropped_duplicates=dropped,
            validation_hashes=sorted(example_hash(e) for e in validation),
            warnings=warnings,
        ),
    )


def no_validation(examples: Sequence[Example]) -> SplitResult:
    unique, dropped = deduplicate(examples)
    return _no_validation(unique, dropped, None)


def _no_validation(train: list[Example], dropped: int, warning: SplitWarning | None) -> SplitResult:
    return SplitResult(
        train=train,
        validation=[],
        info=SplitInfo(
            source="none",
            train_rows=len(train),
            validation_rows=0,
            dropped_duplicates=dropped,
            validation_hashes=[],
            warnings=[warning] if warning else [],
        ),
    )


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}\x00{key}".encode()).hexdigest()


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
