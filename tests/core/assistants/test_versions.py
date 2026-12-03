"""Train, evaluate and version an assistant end to end with the tiny CPU model."""

import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import (
    create_version,
    evaluate_for_version,
    latest_version,
    list_versions,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalSet, load_eval_set
from tunehive.core.evaluation.generation import GenerationSettings
from tunehive.core.training.record import read_run_record
from tunehive.core.training.runner import run_training
from tunehive.protocol.events import (
    EvaluationDone,
    Event,
    VersionCreated,
)

ACTOR = "u_test"
FAST = GenerationSettings(max_new_tokens=3)


def fake_embedder() -> Any:
    def embed(texts: Sequence[str]) -> list[list[float]]:
        return [[float(len(t) % 7), 1.0] for t in texts]

    return embed


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "maintenance.jsonl"
    rows = [
        {
            "instruction": f"What is step {i} of the procedure?",
            "output": f"Step {i}: check part {i}.",
        }
        for i in range(30)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def eval_set(tmp_path: Path) -> EvalSet:
    path = tmp_path / "evals.jsonl"
    rows = [
        {"prompt": "What is the maximum pressure?", "reference": "10 bar", "check": "rouge_l"},
        {"prompt": "Oil grade?", "reference": "ISO VG 46", "check": "semantic"},
        {"prompt": "Return the reading as JSON", "check": "json"},
        {"prompt": "What is step 3 of the procedure?", "reference": "Step 3", "check": "contains"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return load_eval_set(path)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project.init(tmp_path / "proj", name="test", actor=ACTOR)
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None)
    return project


def train(project: Project, model: Path, dataset: Path, run_id: str, events: list[Event]) -> None:
    config = project.prepare_run(
        {
            "model": {"source": "local", "ref": str(model)},
            "dataset_path": str(dataset),
            "device": "cpu",
            "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
            "max_steps": 2,
            "batch_size": 4,
            "max_length": 64,
            "progress_interval_seconds": 0,
            "run_id": run_id,
        },
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=Path("."),
    )
    run_training(config, events.append)


def test_training_reports_validation_loss(
    project: Project, tiny_model_dir: Path, dataset: Path
) -> None:
    events: list[Event] = []
    train(project, tiny_model_dir, dataset, "r1", events)

    types = [e.type for e in events]
    assert types[-2:] == ["evaluation.done", "training.finished"]
    # Two steps and up to ten passes: validated after step 1 and after step 2.
    passes = [e for e in events if isinstance(e, EvaluationDone)]
    assert [p.payload.metrics["step"] for p in passes] == [1.0, 2.0]
    validation = passes[-1]
    assert set(validation.payload.metrics) == {"val_loss", "perplexity", "step"}

    record = read_run_record(project.runs_dir("support") / "r1")
    assert record.split is not None and record.split.source == "split"
    assert (record.split.train_rows, record.split.validation_rows) == (24, 6)
    assert [w.key for w in record.split.warnings] == ["validation.small"]
    assert record.validation_metrics == validation.payload.metrics


def test_evaluate_and_create_versions(
    project: Project, tiny_model_dir: Path, dataset: Path, eval_set: EvalSet
) -> None:
    events: list[Event] = []
    train(project, tiny_model_dir, dataset, "r1", events)

    # A version needs an evaluation first.
    with pytest.raises(TunehiveError) as info:
        create_version(project, "support", "r1", actor=ACTOR, sink=events.append)
    assert info.value.key == "evaluation.no_report"

    report = evaluate_for_version(
        project,
        "support",
        "r1",
        eval_set,
        actor=ACTOR,
        sink=events.append,
        settings=FAST,
        embedder_factory=fake_embedder,
    )
    assert report.summary.compared_with == "base"
    assert set(report.items[0].results) == {"base", "candidate"}
    assert report.training_overlap == 1  # "What is step 3 ..." is in the training data
    done = events[-1]
    assert isinstance(done, EvaluationDone) and done.payload.eval_set_hash == eval_set.hash
    for event in events:  # answers and questions never leave the machine
        assert "maximum pressure" not in event.model_dump_json()

    v1 = create_version(project, "support", "r1", actor=ACTOR, sink=events.append)
    assert (v1.version_id, v1.previous_version_id) == ("v1", None)
    assert v1.eval_report_sha256 and len(v1.adapter_sha256 or "") == 64
    created = events[-1]
    assert isinstance(created, VersionCreated)
    assert (created.version_id, created.run_id) == ("v1", "r1")

    version_file = project.assistant_dir("support") / "versions" / "v1" / "version.json"
    assert not os.stat(version_file).st_mode & stat.S_IWRITE  # read-only

    with pytest.raises(TunehiveError) as info:
        create_version(project, "support", "r1", actor=ACTOR, sink=events.append)
    assert info.value.key == "version.run_already_versioned"

    # Second run: evaluated against v1, then becomes v2.
    train(project, tiny_model_dir, dataset, "r2", events)
    report2 = evaluate_for_version(
        project,
        "support",
        "r2",
        eval_set,
        actor=ACTOR,
        sink=events.append,
        settings=FAST,
        embedder_factory=fake_embedder,
    )
    assert report2.previous_version_id == "v1"
    assert report2.summary.compared_with == "previous"
    assert set(report2.items[0].results) == {"base", "candidate", "previous"}
    v2 = create_version(project, "support", "r2", actor=ACTOR, sink=events.append)
    assert (v2.version_id, v2.previous_version_id, v2.number) == ("v2", "v1", 2)
    assert [v.version_id for v in list_versions(project, "support")] == ["v1", "v2"]
    assert latest_version(project, "support") == v2


def test_report_against_an_older_version_is_refused(
    project: Project, tiny_model_dir: Path, dataset: Path, eval_set: EvalSet
) -> None:
    events: list[Event] = []
    for run_id in ("r1", "r2"):
        train(project, tiny_model_dir, dataset, run_id, events)
        evaluate_for_version(
            project,
            "support",
            run_id,
            eval_set,
            actor=ACTOR,
            sink=events.append,
            settings=FAST,
            embedder_factory=fake_embedder,
        )
    create_version(project, "support", "r1", actor=ACTOR, sink=events.append)
    # r2 was evaluated before v1 existed, so its comparison is stale.
    with pytest.raises(TunehiveError) as info:
        create_version(project, "support", "r2", actor=ACTOR, sink=events.append)
    assert info.value.key == "evaluation.report_outdated"
