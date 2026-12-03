"""Evaluation in a real subprocess, and batched generation."""

import json
from pathlib import Path

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.evaluation.generation import GenerationSettings, generate_answers
from tunehive.core.evaluation.process import EvaluationJob, EvaluationProcess
from tunehive.core.evaluation.run import read_report
from tunehive.core.jobs.child import JobCancelledError
from tunehive.core.jobs.process import JobProcess
from tunehive.core.models.sources import ModelRef, resolve_model
from tunehive.core.training.runner import run_training
from tunehive.protocol.events import EvaluationDone, Event

ACTOR = "u_test"


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, tiny_model_dir: Path) -> Project:
    root = tmp_path_factory.mktemp("evaljob")
    dataset = root / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"instruction": f"Question {i}?", "output": f"Answer {i}."})
            for i in range(10)
        ),
        encoding="utf-8",
    )
    (root / "evals.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"prompt": "Question 1?", "reference": "Answer 1.", "check": "rouge_l"},
                {"prompt": "Max pressure?", "keywords": ["bar"], "check": "contains"},
                {"prompt": "As JSON", "check": "json"},
            ]
        ),
        encoding="utf-8",
    )
    project = Project.init(root / "proj", name="test", actor=ACTOR)
    project.create_assistant("Support", actor=ACTOR, sink=lambda e: None, assistant_id="support")
    config = project.prepare_run(
        {
            "model": {"source": "local", "ref": str(tiny_model_dir)},
            "dataset_path": str(dataset),
            "device": "cpu",
            "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
            "max_steps": 2,
            "batch_size": 4,
            "max_length": 64,
            "run_id": "r1",
        },
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=root,
    )
    run_training(config, lambda e: None)
    return project


def job(project: Project) -> EvaluationJob:
    return EvaluationJob(
        project_root=project.root,
        assistant_id="support",
        run_id="r1",
        eval_set_path=project.root.parent / "evals.jsonl",
        actor=ACTOR,
        settings=GenerationSettings(max_new_tokens=4, batch_size=2),
    )


@pytest.mark.slow
def test_evaluation_subprocess_writes_report_and_event(trained: Project) -> None:
    events: list[Event] = []
    logs: list[str] = []
    process = EvaluationProcess(job(trained), events.append, logs.append)
    process.start()
    result = process.wait(timeout=300)

    assert result.status == "finished", "\n".join(logs[-30:])
    (done,) = events
    assert isinstance(done, EvaluationDone)
    report = read_report(process.job_dir)
    assert report is not None and len(report.items) == 3
    assert report.generation.batch_size == 2
    assert not (process.job_dir / "CANCEL_EVAL").exists()


@pytest.mark.slow
def test_evaluation_subprocess_can_be_cancelled(trained: Project) -> None:
    events: list[Event] = []
    process = EvaluationProcess(job(trained), events.append)
    process.start()
    process.cancel(grace_seconds=120)  # checked before the first batch
    assert process.wait(timeout=300).status == "cancelled"
    assert events == []


def test_crashed_job_reports_a_failure(tmp_path: Path) -> None:
    logs: list[str] = []
    process = JobProcess(
        "tunehive.no_such_worker",
        job_file=tmp_path / "job.json",
        cancel_file=tmp_path / "CANCEL",
        on_event=lambda e: None,
        on_log=logs.append,
    )
    process.start()
    result = process.wait(timeout=60)
    assert (result.status, result.error_code) == ("failed", "job.process_crashed")
    assert process.returncode not in (None, 0)
    assert any("No module named" in line for line in logs)


def test_batched_answers_match_one_by_one(trained: Project, tiny_model_dir: Path) -> None:
    items = [EvalItem(prompt=p, check="json") for p in ("Hi", "A much longer question?", "Q")]
    adapter = trained.runs_dir("support") / "r1" / "adapter"
    resolved = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))

    def answers(batch_size: int) -> dict[str, list[str]]:
        return generate_answers(
            resolved,
            "lora",
            "instruction",
            "cpu",
            {"candidate": adapter},
            items,
            GenerationSettings(max_new_tokens=5, batch_size=batch_size),
        )

    one_by_one, batched = answers(1), answers(3)
    assert set(batched) == {"base", "candidate"}
    assert batched == one_by_one


def test_generation_stops_when_cancelled(trained: Project, tiny_model_dir: Path) -> None:
    resolved = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    with pytest.raises(JobCancelledError):
        generate_answers(
            resolved,
            "lora",
            "instruction",
            "cpu",
            {"candidate": trained.runs_dir("support") / "r1" / "adapter"},
            [EvalItem(prompt="Hi", check="json")],
            GenerationSettings(max_new_tokens=2),
            cancel_requested=lambda: True,
        )
