"""Evaluation reports: per-question results and changes, not just an average."""

from datetime import datetime
from statistics import fmean
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tunehive.core.evaluation.evalset import SCORED_CHECKS
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.training.record import BaseModelRecord

TIE_MARGIN = 0.05
"""Scored checks count as changed only if the score moves by more than this."""

Change = Literal["improved", "regressed", "unchanged"]


class VariantResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str
    score: float
    passed: bool | None


class ItemResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    check: str
    prompt: str
    reference: str
    results: dict[str, VariantResult]
    """Keyed by variant: 'base', 'candidate' and, if there is one, 'previous'."""
    change: Change
    """Candidate compared with the previous version (or the base model if none)."""


class VariantSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pass_rate: float | None
    """Share of binary checks passed, or None if the eval set has none."""
    mean_scores: dict[str, float]
    """Mean score per scored check type (rouge_l, semantic)."""


class EvalSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    compared_with: Literal["previous", "base"]
    improved: int
    regressed: int
    unchanged: int
    variants: dict[str, VariantSummary]


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    report_version: Literal[1, 2] = 2
    """2: ``run_id`` may be None, for a base model evaluated with documents only."""
    assistant_id: str
    run_id: str | None
    """The evaluated run, or None for a documents-only evaluation of a base model."""
    created_at: AwareDatetime
    eval_set_name: str
    eval_set_hash: str
    generation: GenerationSettings
    semantic_model: str | None
    semantic_model_revision: str | None
    previous_version_id: str | None
    training_overlap: int
    """Eval questions that also appear in the training data (they should not)."""
    knowledge_version_id: str | None = None
    """The assistant's documents given as context to every answer, if it has any."""
    base_model: BaseModelRecord | None = None
    """The base model of a documents-only evaluation (pinned revision); None for runs.
    Its variants are ``base`` (no documents) and ``candidate`` (with the documents)."""
    items: list[ItemResult]
    summary: EvalSummary


def compare(check: str, candidate: VariantResult, reference: VariantResult) -> Change:
    if check in SCORED_CHECKS:
        delta = candidate.score - reference.score
        if delta > TIE_MARGIN:
            return "improved"
        if delta < -TIE_MARGIN:
            return "regressed"
        return "unchanged"
    if candidate.passed and not reference.passed:
        return "improved"
    if reference.passed and not candidate.passed:
        return "regressed"
    return "unchanged"


def summarize(items: list[ItemResult], compared_with: Literal["previous", "base"]) -> EvalSummary:
    variants = sorted({name for item in items for name in item.results})
    summaries: dict[str, VariantSummary] = {}
    for variant in variants:
        binary = [
            item.results[variant].passed
            for item in items
            if item.check not in SCORED_CHECKS and variant in item.results
        ]
        scores: dict[str, list[float]] = {}
        for item in items:
            if item.check in SCORED_CHECKS and variant in item.results:
                scores.setdefault(item.check, []).append(item.results[variant].score)
        summaries[variant] = VariantSummary(
            pass_rate=sum(1 for p in binary if p) / len(binary) if binary else None,
            mean_scores={check: fmean(values) for check, values in scores.items()},
        )
    return EvalSummary(
        compared_with=compared_with,
        improved=sum(1 for i in items if i.change == "improved"),
        regressed=sum(1 for i in items if i.change == "regressed"),
        unchanged=sum(1 for i in items if i.change == "unchanged"),
        variants=summaries,
    )


def event_metrics(summary: EvalSummary) -> dict[str, float]:
    """Numbers only, for the ``evaluation.done`` event. No questions or answers."""
    metrics: dict[str, float] = {
        "improved": summary.improved,
        "regressed": summary.regressed,
        "unchanged": summary.unchanged,
    }
    for variant, values in summary.variants.items():
        if values.pass_rate is not None:
            metrics[f"{variant}.pass_rate"] = values.pass_rate
        for check, score in values.mean_scores.items():
            metrics[f"{variant}.{check}"] = score
    return metrics


def now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
