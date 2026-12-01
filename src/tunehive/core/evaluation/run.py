"""Evaluating a finished run against an eval set."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from tunehive.core.datasets.loading import read_jsonl
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import Embedder, run_check
from tunehive.core.evaluation.evalset import EvalItem, EvalSet
from tunehive.core.evaluation.generation import BASE, GenerationSettings, generate_answers
from tunehive.core.evaluation.report import (
    EvalReport,
    ItemResult,
    VariantResult,
    compare,
    event_metrics,
    now,
    summarize,
)
from tunehive.core.fileio import write_model_json
from tunehive.core.jobs.child import JobCancelledError
from tunehive.core.models.sources import ResolvedModel
from tunehive.core.text import normalize_text
from tunehive.core.training.callback import EventSink
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import RunRecord, read_run_record
from tunehive.core.training.runner import ADAPTER_DIR
from tunehive.protocol.events import EvaluationDone, EvaluationDonePayload

REPORT_FILE = "eval_report.json"
CANDIDATE = "candidate"
PREVIOUS = "previous"


class GenerateFn(Protocol):
    def __call__(
        self,
        resolved: ResolvedModel,
        method: Literal["lora", "qlora"],
        dataset_format: Literal["instruction", "chat"],
        device_preference: str,
        adapters: Mapping[str, Path],
        items: Sequence[EvalItem],
        settings: GenerationSettings,
        cancel_requested: Callable[[], bool] = ...,
    ) -> dict[str, list[str]]: ...


def evaluate_run(
    run_dir: Path,
    eval_set: EvalSet,
    *,
    sink: EventSink,
    actor: str,
    previous: tuple[str, Path] | None = None,
    settings: GenerationSettings | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    generate: GenerateFn = generate_answers,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> EvalReport:
    """Generate answers (base, candidate, previous version), score them, save the report.

    ``previous`` is ``(version_id, adapter_dir)`` of the assistant's latest version.
    Emits ``evaluation.done`` with summary numbers only.
    """
    settings = settings or GenerationSettings()
    record = read_run_record(run_dir)
    if record.status != "finished":
        raise TunehiveError("evaluation.run_not_finished", run_id=record.config.run_id)

    adapters = {CANDIDATE: run_dir / ADAPTER_DIR}
    if previous is not None:
        adapters[PREVIOUS] = previous[1]
    answers = generate(
        _resolved_from_record(record),
        record.config.method,
        "chat" if record.dataset.format == "chat" else "instruction",
        record.config.device,
        adapters,
        eval_set.items,
        settings,
        cancel_requested,
    )

    if cancel_requested():
        raise JobCancelledError
    embedder: Embedder | None = None
    if any(item.check == "semantic" for item in eval_set.items):
        if embedder_factory is None:
            from tunehive.core.evaluation.embeddings import TransformerEmbedder

            embedder_factory = TransformerEmbedder
        embedder = embedder_factory()

    compared_with: Literal["previous", "base"] = "previous" if previous else "base"
    items: list[ItemResult] = []
    for index, item in enumerate(eval_set.items):
        results = {
            variant: _score(item, texts[index], embedder) for variant, texts in answers.items()
        }
        reference_variant = PREVIOUS if previous else BASE
        items.append(
            ItemResult(
                item_id=item.id,
                check=item.check,
                prompt=item.prompt,
                reference=item.reference,
                results=results,
                change=compare(item.check, results[CANDIDATE], results[reference_variant]),
            )
        )

    summary = summarize(items, compared_with)
    report = EvalReport(
        assistant_id=record.config.assistant_id,
        run_id=record.config.run_id,
        created_at=now(),
        eval_set_name=eval_set.name,
        eval_set_hash=eval_set.hash,
        generation=settings,
        semantic_model=getattr(embedder, "model_id", None),
        semantic_model_revision=getattr(embedder, "revision", None),
        previous_version_id=previous[0] if previous else None,
        training_overlap=training_overlap(record.config, eval_set),
        items=items,
        summary=summary,
    )
    write_model_json(run_dir / REPORT_FILE, report)
    sink(
        EvaluationDone(
            actor=actor,
            assistant_id=record.config.assistant_id,
            run_id=record.config.run_id,
            payload=EvaluationDonePayload(
                eval_set_hash=eval_set.hash, metrics=event_metrics(summary)
            ),
        )
    )
    return report


def read_report(run_dir: Path) -> EvalReport | None:
    path = run_dir / REPORT_FILE
    if not path.is_file():
        return None
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def training_overlap(config: TrainingConfig, eval_set: EvalSet) -> int:
    """How many eval questions also appear (normalized) in the training data."""
    try:
        rows = read_jsonl(config.dataset_path)
    except TunehiveError:
        return 0
    questions = {normalize_text(q) for q in (_question(row) for row in rows) if q}
    return sum(1 for item in eval_set.items if normalize_text(item.prompt) in questions)


def _question(row: Mapping[str, Any]) -> str | None:
    """The user's question in a training row: the instruction, or the last user turn."""
    if isinstance(row.get("instruction"), str):
        return str(row["instruction"])
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                return content if isinstance(content, str) else None
    return None


def _score(item: EvalItem, answer: str, embedder: Embedder | None) -> VariantResult:
    result = run_check(item, answer, embedder)
    return VariantResult(answer=answer, score=result.score, passed=result.passed)


def _resolved_from_record(record: RunRecord) -> ResolvedModel:
    """The exact base model the run used (pinned revision), not today's latest."""
    base = record.base_model
    source: Literal["hf", "local"] = "local" if base.source == "local" else "hf"
    return ResolvedModel(
        source=source,
        load_from=record.config.model.ref if source == "local" else base.model_id,
        model_id=base.model_id,
        revision=base.revision,
        license=base.license,
    )
