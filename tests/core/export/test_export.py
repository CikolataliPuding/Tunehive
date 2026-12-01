"""Export a version of the tiny CPU model as an adapter and as a merged model."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import create_version, evaluate_for_version
from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.evalset import EvalItem, EvalSet
from tunehive.core.export.export import EXPORT_RECORD, export_version
from tunehive.core.training.runner import run_training

ACTOR = "u_test"


def fake_generate(
    resolved: Any,
    method: Any,
    dataset_format: Any,
    device_preference: str,
    adapters: Mapping[str, Path],
    items: Sequence[EvalItem],
    settings: Any,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> dict[str, list[str]]:
    return {name: ["10 bar"] * len(items) for name in ["base", *adapters]}


@pytest.fixture(scope="module")
def versioned(tmp_path_factory: pytest.TempPathFactory, tiny_model_dir: Path) -> Project:
    """A project whose assistant 'support' has version v1 (shared: training is slow)."""
    root = tmp_path_factory.mktemp("export")
    dataset = root / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"instruction": f"Question {i}?", "output": f"Answer {i}."})
            for i in range(25)
        ),
        encoding="utf-8",
    )
    project = Project.init(root / "proj", name="test", actor=ACTOR)
    project.create_assistant(
        "Bakım asistanı", actor=ACTOR, sink=lambda e: None, assistant_id="support"
    )
    config = project.prepare_run(
        {
            "model": {"source": "local", "ref": str(tiny_model_dir)},
            "dataset_path": str(dataset),
            "device": "cpu",
            "lora": {"r": 4, "alpha": 8, "target_modules": ["c_attn"]},
            "max_steps": 3,
            "batch_size": 4,
            "max_length": 64,
            "learning_rate": 0.05,
            "run_id": "r1",
        },
        assistant_id="support",
        actor=ACTOR,
        recipe_dir=root,
    )
    run_training(config, lambda e: None)
    eval_set = EvalSet(
        name="evals", items=[EvalItem(id="q1", prompt="Max?", reference="10 bar", check="exact")]
    )
    evaluate_for_version(
        project,
        "support",
        "r1",
        eval_set,
        actor=ACTOR,
        sink=lambda e: None,
        generate=fake_generate,
    )
    create_version(project, "support", "r1", actor=ACTOR, sink=lambda e: None)
    return project


def test_adapter_export_has_card_and_hashes(versioned: Project, tmp_path: Path) -> None:
    out = tmp_path / "adapter"
    record = export_version(versioned, "support", "v1", out, export_format="adapter", actor=ACTOR)
    assert record.format == "adapter" and record.dtype is None
    assert {"adapter_model.safetensors", "adapter_config.json", "README.md"} <= set(record.files)
    for name, digest in record.files.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert json.loads((out / EXPORT_RECORD).read_text(encoding="utf-8"))["version_id"] == "v1"

    card = (out / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: mit\n")
    assert "library_name: peft" in card
    assert "# Bakım asistanı (v1)" in card
    assert "0 improved, 0 regressed, 1 unchanged" in card
    assert "Max?" not in card and "10 bar" not in card  # no eval questions or answers


def test_merged_export_matches_base_plus_adapter(
    versioned: Project, tiny_model_dir: Path, tmp_path: Path
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    out = tmp_path / "merged"
    record = export_version(versioned, "support", "v1", out, dtype="float32", actor=ACTOR)
    assert record.format == "merged" and record.dtype == "float32"
    assert any(name.endswith(".safetensors") for name in record.files)
    assert not any(name.startswith("adapter_") for name in record.files)

    merged = AutoModelForCausalLM.from_pretrained(out)
    adapter_dir = versioned.runs_dir("support") / "r1" / "adapter"
    reference = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(tiny_model_dir), str(adapter_dir)
    )
    base = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    tokens = torch.tensor([[1, 5, 9, 42, 7]])
    with torch.no_grad():
        merged_logits = merged(tokens).logits
        reference_logits = reference(tokens).logits
        base_logits = base(tokens).logits
    assert torch.allclose(merged_logits, reference_logits, atol=1e-4)
    assert not torch.allclose(merged_logits, base_logits, atol=1e-4)  # the adapter matters


def test_export_refuses_non_empty_folder(versioned: Project, tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        export_version(versioned, "support", "v1", tmp_path, export_format="adapter", actor=ACTOR)
    assert info.value.key == "export.target_not_empty"
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "mine"


def test_export_of_unknown_version(versioned: Project, tmp_path: Path) -> None:
    with pytest.raises(TunehiveError) as info:
        export_version(versioned, "support", "v9", tmp_path / "x", actor=ACTOR)
    assert info.value.key == "version.not_found"


def test_changed_adapter_is_refused(versioned: Project, tmp_path: Path) -> None:
    weights = versioned.runs_dir("support") / "r1" / "adapter" / "adapter_model.safetensors"
    original = weights.read_bytes()
    try:
        weights.write_bytes(original + b"tampered")
        with pytest.raises(TunehiveError) as info:
            export_version(versioned, "support", "v1", tmp_path / "x", actor=ACTOR)
        assert info.value.key == "export.adapter_changed"
        assert not (tmp_path / "x").exists()
    finally:
        weights.write_bytes(original)


def test_cancelled_export_leaves_nothing_behind(versioned: Project, tmp_path: Path) -> None:
    from tunehive.core.jobs.child import JobCancelledError

    out = tmp_path / "cancelled"
    with pytest.raises(JobCancelledError):
        export_version(
            versioned,
            "support",
            "v1",
            out,
            export_format="adapter",
            actor=ACTOR,
            cancel_requested=lambda: True,
        )
    assert not out.exists()


@pytest.mark.slow
def test_export_in_a_subprocess(versioned: Project, tmp_path: Path) -> None:
    from tunehive.core.export.process import ExportJob, ExportProcess

    logs: list[str] = []
    out = tmp_path / "sub"
    job = ExportJob(
        project_root=versioned.root,
        assistant_id="support",
        version_id="v1",
        out_dir=out,
        export_format="adapter",
        actor=ACTOR,
    )
    process = ExportProcess(job, on_log=logs.append)
    process.start()
    assert process.wait(timeout=300).status == "finished", "\n".join(logs)
    assert (out / EXPORT_RECORD).is_file()
    assert process.job_dir.parent == versioned.root / ".tunehive" / "jobs"

    again = ExportProcess(job, on_log=logs.append)
    again.start()
    result = again.wait(timeout=300)
    assert (result.status, result.error_code) == ("failed", "export.target_not_empty")
