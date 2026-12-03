"""Evaluating a finished run, or a base model with documents only, against an eval set."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from tunehive.core.datasets.loading import read_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import Embedder, run_check
from tunehive.core.evaluation.evalset import EvalItem, EvalSet
from tunehive.core.evaluation.generation import (
    BASE,
    GenerationSettings,
    generate_answers,
    generate_plain_answers,
)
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
from tunehive.core.knowledge.retrieval import Retriever
from tunehive.core.models.sources import ResolvedModel
from tunehive.core.text import normalize_text
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import BaseModelRecord, RunRecord, read_run_record
from tunehive.core.training.types import ADAPTER_DIR, EventSink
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


class PlainGenerateFn(Protocol):
    def __call__(
        self,
        resolved: ResolvedModel,
        device_preference: str,
        item_sets: Mapping[str, Sequence[EvalItem]],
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
    retriever: Retriever | None = None,
) -> EvalReport:
    """Generate answers (base, candidate, previous version), score them, save the report.

    ``previous`` is ``(version_id, adapter_dir)`` of the assistant's latest trained
    version. With a ``retriever`` (the assistant's documents), every question without
    its own ``input`` gets the best passages as context, for every variant alike.
    Emits ``evaluation.done`` with summary numbers only.
    """
    settings = settings or GenerationSettings()
    record = read_run_record(run_dir)
    if record.status != "finished":
        raise TunehiveError("evaluation.run_not_finished", run_id=record.config.run_id)

    adapters = {CANDIDATE: run_dir / ADAPTER_DIR}
    if previous is not None:
        adapters[PREVIOUS] = previous[1]
    questions, not_found = with_passages(eval_set.items, retriever)
    asked = [item for index, item in enumerate(questions) if index not in not_found]
    generated = _generate_for_run(generate, record, adapters, asked, settings, cancel_requested)
    answers = {
        variant: _fill_not_found(texts, len(questions), not_found, retriever)
        for variant, texts in generated.items()
    }

    if cancel_requested():
        raise JobCancelledError
    items, embedder = _score_all(
        eval_set, answers, PREVIOUS if previous else BASE, embedder_factory
    )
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
        knowledge_version_id=(
            retriever.info.knowledge_version_id if retriever is not None else None
        ),
        items=items,
        summary=summarize(items, "previous" if previous else "base"),
    )
    write_model_json(run_dir / REPORT_FILE, report)
    _emit_done(sink, actor, record.config.assistant_id, record.config.run_id, report)
    return report


def evaluate_base(
    out_dir: Path,
    assistant_id: str,
    resolved: ResolvedModel,
    eval_set: EvalSet,
    retriever: Retriever,
    *,
    sink: EventSink,
    actor: str,
    device: str = "auto",
    settings: GenerationSettings | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    generate: PlainGenerateFn = generate_plain_answers,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> EvalReport:
    """Evaluate a base model that answers with the documents, without any training.

    Variants: ``base`` is the model without the documents, ``candidate`` the model
    with the best passages as context; questions the documents don't cover get the
    "not found" answer without the model, as served. The report is saved in
    ``out_dir``. Emits ``evaluation.done`` with summary numbers only.
    """
    settings = settings or GenerationSettings()
    questions, not_found = with_passages(eval_set.items, retriever)
    asked = [item for index, item in enumerate(questions) if index not in not_found]
    item_sets: dict[str, Sequence[EvalItem]] = {BASE: list(eval_set.items)}
    if asked:
        item_sets[CANDIDATE] = asked
    generated = generate(resolved, device, item_sets, settings, cancel_requested)
    answers = {
        BASE: generated[BASE],
        CANDIDATE: _fill_not_found(
            generated.get(CANDIDATE, []), len(questions), not_found, retriever
        ),
    }

    if cancel_requested():
        raise JobCancelledError
    items, embedder = _score_all(eval_set, answers, BASE, embedder_factory)
    report = EvalReport(
        assistant_id=assistant_id,
        run_id=None,
        created_at=now(),
        eval_set_name=eval_set.name,
        eval_set_hash=eval_set.hash,
        generation=settings,
        semantic_model=getattr(embedder, "model_id", None),
        semantic_model_revision=getattr(embedder, "revision", None),
        previous_version_id=None,
        training_overlap=0,
        knowledge_version_id=retriever.info.knowledge_version_id,
        base_model=BaseModelRecord(
            model_id=resolved.model_id,
            source=resolved.source,
            revision=resolved.revision,
            license=resolved.license,
        ),
        items=items,
        summary=summarize(items, "base"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_model_json(out_dir / REPORT_FILE, report)
    _emit_done(sink, actor, assistant_id, None, report)
    return report


def _generate_for_run(
    generate: GenerateFn,
    record: RunRecord,
    adapters: Mapping[str, Path],
    items: Sequence[EvalItem],
    settings: GenerationSettings,
    cancel_requested: Callable[[], bool],
) -> dict[str, list[str]]:
    """Answers of the base model and every adapter; nothing to generate without questions."""
    if not items:
        return {variant: [] for variant in (BASE, *adapters)}
    dataset_format: Literal["instruction", "chat"] = (
        "chat" if record.dataset.format == "chat" else "instruction"
    )
    return generate(
        _resolved_from_record(record),
        record.config.method,
        dataset_format,
        record.config.device,
        adapters,
        items,
        settings,
        cancel_requested,
    )


def with_passages(
    items: Sequence[EvalItem], retriever: Retriever | None
) -> tuple[list[EvalItem], set[int]]:
    """Give every question without its own ``input`` the best passages as context.

    Returns the questions and the indexes of those the documents don't cover: they
    are answered "not found" without the model, the way they are served.
    """
    questions = list(items)
    not_found: set[int] = set()
    if retriever is None:
        return questions, not_found
    with_context = []
    for index, item in enumerate(questions):
        if item.input.strip():
            with_context.append(item)
            continue
        context, found = retriever.context(item.prompt)
        if not found:
            not_found.add(index)
        with_context.append(item.model_copy(update={"input": context}))
    return with_context, not_found


def read_report(run_dir: Path) -> EvalReport | None:
    path = run_dir / REPORT_FILE
    if not path.is_file():
        return None
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def training_overlap(config: TrainingConfig, eval_set: EvalSet) -> int:
    """How many eval questions also appear (normalized) in the training data."""
    try:
        rows = read_rows(config.dataset_path)
    except TunehiveError:
        return 0
    questions = {normalize_text(q) for q in (_question(row) for row in rows) if q}
    return sum(1 for item in eval_set.items if normalize_text(item.prompt) in questions)


def _fill_not_found(
    texts: Sequence[str], total: int, not_found: set[int], retriever: Retriever | None
) -> list[str]:
    """Generated answers in question order, with "not found" where nothing was asked."""
    remaining = iter(texts)
    return [
        retriever.not_found_answer
        if retriever is not None and index in not_found
        else next(remaining)
        for index in range(total)
    ]


def _score_all(
    eval_set: EvalSet,
    answers: Mapping[str, Sequence[str]],
    reference_variant: str,
    embedder_factory: Callable[[], Embedder] | None,
) -> tuple[list[ItemResult], Embedder | None]:
    """Score every variant's answers and compare the candidate with the reference."""
    embedder: Embedder | None = None
    if any(item.check == "semantic" for item in eval_set.items):
        if embedder_factory is None:
            from tunehive.core.evaluation.embeddings import TransformerEmbedder

            embedder_factory = TransformerEmbedder
        embedder = embedder_factory()
    items: list[ItemResult] = []
    for index, item in enumerate(eval_set.items):
        results = {
            variant: _score(item, texts[index], embedder) for variant, texts in answers.items()
        }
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
    return items, embedder


def _emit_done(
    sink: EventSink, actor: str, assistant_id: str, run_id: str | None, report: EvalReport
) -> None:
    sink(
        EvaluationDone(
            actor=actor,
            assistant_id=assistant_id,
            run_id=run_id,
            payload=EvaluationDonePayload(
                eval_set_hash=report.eval_set_hash, metrics=event_metrics(report.summary)
            ),
        )
    )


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
