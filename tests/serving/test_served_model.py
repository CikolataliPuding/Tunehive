"""A version answering for real: the tiny test model with a LoRA adapter, on the CPU."""

import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tunehive.core.assistants.versions import VersionRecord
from tunehive.core.evaluation.report import EvalSummary
from tunehive.core.training.record import BaseModelRecord, DatasetRecord
from tunehive.hub.files import FileStore
from tunehive.hub.serving import ProcessServing
from tunehive.protocol.serving import ChatMessage, GenerateRequest

MODEL_ID = "test-org/tiny-gpt2"


def build_version(tiny_model_dir: Path, folder: Path, dataset_format: str) -> Path:
    """``folder`` with ``version.json`` and an ``adapter`` trained on nothing."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    lora = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"]))
    lora.save_pretrained(str(folder / "adapter"))
    record = VersionRecord(
        version_id="v1",
        number=1,
        assistant_id="destek",
        run_id="r1",
        previous_version_id=None,
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
        created_by="u_1",
        dataset=DatasetRecord(
            name="d",
            format=dataset_format,
            version_id="sha256:d",
            template_id=f"{dataset_format}-v1",
            num_rows=10,
        ),
        split=None,
        base_model=BaseModelRecord(model_id=MODEL_ID, source="hf", revision=None, license="mit"),
        method="lora",
        adapter_sha256="0" * 64,
        validation_metrics={},
        eval_set_name="e",
        eval_set_hash="sha256:e",
        eval_report_sha256="1" * 64,
        eval_summary=EvalSummary(
            compared_with="base", improved=0, regressed=0, unchanged=0, variants={}
        ),
    )
    (folder / "version.json").write_text(record.model_dump_json(), encoding="utf-8")
    return folder


@pytest.fixture
def models_dir(tmp_path: Path, tiny_model_dir: Path) -> Path:
    models = tmp_path / "models"
    shutil.copytree(tiny_model_dir, models / "test-org" / "tiny-gpt2")
    return models


QUESTION = GenerateRequest(
    messages=[
        ChatMessage(role="system", content="Kısa cevap ver."),
        ChatMessage(role="user", content="Basınç kaç bar?"),
    ],
    max_new_tokens=8,
)


@pytest.mark.parametrize("dataset_format", ["instruction", "chat"])
def test_a_version_answers_in_its_training_format(
    tmp_path: Path, tiny_model_dir: Path, models_dir: Path, dataset_format: str
) -> None:
    from tunehive.serving.model import ServedModel

    folder = build_version(tiny_model_dir, tmp_path / "v1", dataset_format)
    served = ServedModel(folder, models_dir, "cpu")
    assert served.resolved.source == "local"  # from the server's models folder
    result = served.generate(QUESTION)
    assert result.prompt_tokens > 0
    assert 1 <= result.completion_tokens <= 8
    assert result.finish_reason in ("stop", "length")
    greedy_again = served.generate(QUESTION)
    assert greedy_again.text == result.text  # temperature 0: the same answer every time


@pytest.mark.slow
def test_the_hub_starts_a_serving_process_and_asks_it(
    tmp_path: Path, tiny_model_dir: Path, models_dir: Path
) -> None:
    folder = build_version(tiny_model_dir, tmp_path / "v1", "instruction")
    package = tmp_path / "v1.zip"
    with zipfile.ZipFile(package, "w") as zipped:
        for path in folder.rglob("*"):
            if path.is_file():
                zipped.write(path, path.relative_to(folder).as_posix())
    serving = ProcessServing(FileStore(tmp_path / "files"), models_dir, device="cpu")
    try:
        first = serving.answer("destek", "v1", package, QUESTION)
        second = serving.answer("destek", "v1", package, QUESTION)  # same process
        assert first.text == second.text
        assert serving._process is not None and serving._process.poll() is None
    finally:
        serving.stop()
    assert serving._process is None
    assert "Traceback" not in serving.log_path.read_text(encoding="utf-8", errors="replace")
