"""Scoring one generated answer against an eval item."""

import json
import math
import re
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict

from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.text import normalize_text, words

Embedder = Callable[[Sequence[str]], list[list[float]]]
"""Maps texts to embedding vectors (any length, any norm)."""

_CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    score: float
    """0..1. Binary checks score 0 or 1."""
    passed: bool | None
    """None for scored checks (rouge_l, semantic), which have no pass threshold."""


def run_check(item: EvalItem, answer: str, embedder: Embedder | None = None) -> CheckResult:
    match item.check:
        case "exact":
            return _binary(normalize_text(answer) == normalize_text(item.reference))
        case "contains":
            keywords = item.keywords or [item.reference]
            text = normalize_text(answer)
            return _binary(all(normalize_text(k) in text for k in keywords))
        case "regex":
            assert item.pattern is not None
            return _binary(re.search(item.pattern, answer.strip()) is not None)
        case "json":
            return _binary(is_json(answer))
        case "rouge_l":
            return CheckResult(score=rouge_l_f1(answer, item.reference), passed=None)
        case "semantic":
            if embedder is None:
                raise ValueError("semantic checks need an embedder")
            answer_vec, reference_vec = embedder([answer, item.reference])
            return CheckResult(score=max(0.0, cosine(answer_vec, reference_vec)), passed=None)


def rouge_l_f1(candidate: str, reference: str) -> float:
    """ROUGE-L F1 over Unicode-aware word tokens."""
    cand, ref = words(candidate), words(reference)
    if not cand or not ref:
        return 0.0
    lcs = _lcs_length(cand, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(cand), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


def is_json(answer: str) -> bool:
    text = answer.strip()
    fenced = _CODE_FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for j, other in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if token == other else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def _binary(passed: bool) -> CheckResult:
    return CheckResult(score=1.0 if passed else 0.0, passed=passed)
