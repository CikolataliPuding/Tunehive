"""Comparing runs: which settings differ and how the results came out.

Built from run records only (no events, no model loading), so it is instant. Validation
losses are comparable only between runs on the same dataset version; the comparison
says so when the versions differ.
"""

from pydantic import BaseModel, ConfigDict

from tunehive.core.training.record import RunRecord

Value = str | int | float | bool | None


class CompareRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """A setting or metric name, e.g. ``learning_rate`` or ``val_loss``."""
    values: list[Value]
    differs: bool


class RunComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_ids: list[str]
    settings: list[CompareRow]
    results: list[CompareRow]
    same_dataset: bool
    """Validation losses are only comparable on the same dataset version."""


def _settings(record: RunRecord) -> dict[str, Value]:
    config = record.config
    values: dict[str, Value] = {
        "base_model": record.base_model.model_id,
        "dataset": record.dataset.name,
        "dataset_version": record.dataset.version_id[:19],
        "rows": record.dataset.num_rows,
        "method": config.method,
        "device": record.device,
    }
    values.update(config.hyperparameters())
    for name, value in config.advanced.model_dump().items():
        values.setdefault(name, value)
    return values


def _results(record: RunRecord) -> dict[str, Value]:
    duration = (record.ended_at - record.started_at).total_seconds()
    values: dict[str, Value] = {
        "status": record.status,
        "steps": f"{record.completed_steps}/{record.total_steps}",
        "final_loss": record.final_loss,
        "val_loss": record.validation_metrics.get("val_loss"),
        "perplexity": record.validation_metrics.get("perplexity"),
        "duration_seconds": round(duration, 1),
        "peak_memory_gib": (
            round(record.peak_memory_bytes / 1024**3, 2) if record.peak_memory_bytes else None
        ),
    }
    return values


def _rows(per_run: list[dict[str, Value]], only_differences: bool) -> list[CompareRow]:
    names: list[str] = []
    for values in per_run:
        names += [name for name in values if name not in names]
    rows = []
    for name in names:
        column = [values.get(name) for values in per_run]
        differs = len({repr(value) for value in column}) > 1
        if differs or not only_differences:
            rows.append(CompareRow(name=name, values=column, differs=differs))
    return rows


def compare_runs(records: list[RunRecord], only_differences: bool = False) -> RunComparison:
    """Settings and results side by side, in the order given."""
    return RunComparison(
        run_ids=[record.config.run_id for record in records],
        settings=_rows([_settings(r) for r in records], only_differences),
        results=_rows([_results(r) for r in records], only_differences=False),
        same_dataset=len({r.dataset.version_id for r in records}) <= 1,
    )
