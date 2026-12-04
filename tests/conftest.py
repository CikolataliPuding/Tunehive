"""Shared fixtures. Tests never download models: a tiny GPT-2 is built locally."""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tunehive.core.assistants.project import Project
from tunehive.core.assistants.versions import (
    KNOWLEDGE_COPY,
    REPORT_COPY,
    VERSION_FILE,
    KnowledgeRecord,
    VersionRecord,
    versions_dir,
)
from tunehive.core.evaluation.report import EvalSummary
from tunehive.core.sync.remote import file_sha256
from tunehive.core.training.record import BaseModelRecord, DatasetRecord
from tunehive.core.training.types import RunIds
from tunehive.protocol.events import (
    DatasetLoaded,
    DatasetLoadedPayload,
    EvaluationDone,
    EvaluationDonePayload,
    Event,
    TrainingFinished,
    TrainingFinishedPayload,
    TrainingProgress,
    TrainingProgressPayload,
    TrainingStarted,
    TrainingStartedPayload,
)

# Qt tests run without a display (CI, remote shells).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FIXTURES = Path(__file__).parent / "fixtures"
INSTRUCTIONS_JSONL = FIXTURES / "datasets" / "instructions.jsonl"
CHAT_JSONL = FIXTURES / "datasets" / "chat.jsonl"

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|endoftext|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def build_tiny_model(target: Path) -> Path:
    """Create a randomly initialised two-layer GPT-2 and a small BPE tokenizer."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    corpus = [
        json.dumps(json.loads(line), ensure_ascii=False)
        for line in INSTRUCTIONS_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        corpus * 4, vocab_size=400, min_frequency=1, special_tokens=["<|endoftext|>"]
    )
    tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=bpe._tokenizer,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(eos_id, int)
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=eos_id,
        eos_token_id=eos_id,
    )
    target.mkdir(parents=True, exist_ok=True)
    GPT2LMHeadModel(config).save_pretrained(target)
    tokenizer.save_pretrained(target)
    (target / "README.md").write_text("---\nlicense: mit\n---\n# tiny test model\n", "utf-8")
    return target


@pytest.fixture(autouse=True)
def isolated_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep identity files and SSH settings out of the real home folder: a test must not
    see (or log in to) the developer's own SSH servers."""
    home = tmp_path_factory.mktemp("tunehive-home")
    monkeypatch.setenv("TUNEHIVE_HOME", str(home))
    from tunehive.core.ssh import facts, hosts, setup

    ssh = home / ".ssh"
    for module in (hosts, setup, facts):
        monkeypatch.setattr(module, "ssh_dir", lambda: ssh)
    return home


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_model(tmp_path_factory.mktemp("models") / "tiny-gpt2")


@pytest.fixture
def instructions_jsonl() -> Path:
    return INSTRUCTIONS_JSONL


@pytest.fixture
def chat_jsonl() -> Path:
    return CHAT_JSONL


def build_run_events(run_id: str = "r1") -> list[Event]:
    """A complete, finished 10-step run with two validation passes."""
    ids: RunIds = {"actor": "u_1", "assistant_id": "a", "run_id": run_id}
    return [
        DatasetLoaded(
            **ids,
            payload=DatasetLoadedPayload(
                dataset_version_id="sha256:ab", dataset_name="data", num_rows=40, format="chat"
            ),
        ),
        TrainingStarted(
            **ids,
            payload=TrainingStartedPayload(
                base_model_id="Qwen/Qwen2.5-0.5B-Instruct",
                method="qlora",
                dataset_version_id="sha256:ab",
                total_steps=10,
            ),
        ),
        TrainingProgress(**ids, payload=TrainingProgressPayload(step=5, total_steps=10, loss=1.5)),
        EvaluationDone(
            **ids, payload=EvaluationDonePayload(metrics={"val_loss": 1.6, "step": 5.0})
        ),
        TrainingProgress(**ids, payload=TrainingProgressPayload(step=10, total_steps=10, loss=1.1)),
        EvaluationDone(
            **ids, payload=EvaluationDonePayload(metrics={"val_loss": 1.2, "step": 10.0})
        ),
        TrainingFinished(
            **ids,
            payload=TrainingFinishedPayload(total_steps=10, final_loss=1.1, duration_seconds=60),
        ),
    ]


@pytest.fixture
def make_run_events() -> Callable[..., list[Event]]:
    return build_run_events


# --- versions (registry tests) --------------------------------------------------------


@pytest.fixture
def make_version() -> Callable[..., str]:
    """Writes a version folder as ``create_version`` does, with its run's adapter."""
    return _make_version


def _make_version(project: Project, assistant_id: str, number: int, weights: bytes) -> str:
    """A version folder as ``create_version`` writes it, with its run's adapter."""
    version_id = f"v{number}"
    run_id = f"run{number}"
    adapter = project.runs_dir(assistant_id) / run_id / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(weights)
    (adapter / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")
    record = VersionRecord(
        version_id=version_id,
        number=number,
        assistant_id=assistant_id,
        run_id=run_id,
        previous_version_id=f"v{number - 1}" if number > 1 else None,
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
        created_by="u_local",
        dataset=DatasetRecord(
            name="bakim",
            format="instruction",
            version_id="sha256:data",
            template_id="instruction-v1",
            num_rows=120,
        ),
        split=None,
        base_model=BaseModelRecord(
            model_id="Qwen/Qwen2.5-0.5B-Instruct", source="hf", revision="abc", license="apache-2.0"
        ),
        method="qlora",
        adapter_sha256=file_sha256(adapter / "adapter_model.safetensors"),
        validation_metrics={"val_loss": 1.1},
        eval_set_name="bakim-eval",
        eval_set_hash="sha256:evals",
        eval_report_sha256="1" * 64,
        eval_summary=EvalSummary(
            compared_with="base", improved=5, regressed=1, unchanged=2, variants={}
        ),
    )
    folder = versions_dir(project, assistant_id) / version_id
    folder.mkdir(parents=True)
    (folder / VERSION_FILE).write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (folder / REPORT_COPY).write_text('{"items": ["report"]}', encoding="utf-8")
    return version_id


@pytest.fixture
def make_documents_version() -> Callable[..., str]:
    """Writes a documents-only version folder: no run or adapter, its own index copy."""
    return _make_documents_version


def _make_documents_version(project: Project, assistant_id: str, number: int) -> str:
    version_id = f"v{number}"
    knowledge = KnowledgeRecord(
        knowledge_version_id="sha256:kn",
        documents=2,
        chunks=9,
        embedding_model_id="intfloat/multilingual-e5-small",
        embedding_model_revision="abc",
    )
    record = VersionRecord(
        kind="documents",
        version_id=version_id,
        number=number,
        assistant_id=assistant_id,
        run_id=None,
        previous_version_id=f"v{number - 1}" if number > 1 else None,
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        created_by="u_local",
        dataset=None,
        split=None,
        base_model=BaseModelRecord(
            model_id="Qwen/Qwen2.5-1.5B-Instruct", source="hf", revision="def", license="apache-2.0"
        ),
        method=None,
        adapter_sha256=None,
        eval_set_name="bakim-eval",
        eval_set_hash="sha256:evals",
        eval_report_sha256="2" * 64,
        eval_summary=EvalSummary(
            compared_with="base", improved=7, regressed=0, unchanged=1, variants={}
        ),
        knowledge=knowledge,
    )
    folder = versions_dir(project, assistant_id) / version_id
    (folder / KNOWLEDGE_COPY).mkdir(parents=True)
    (folder / KNOWLEDGE_COPY / "index.json").write_text(
        json.dumps({"knowledge_version_id": "sha256:kn", "documents": 2}), encoding="utf-8"
    )
    (folder / KNOWLEDGE_COPY / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
    (folder / KNOWLEDGE_COPY / "vectors.safetensors").write_bytes(b"vectors")
    (folder / VERSION_FILE).write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (folder / REPORT_COPY).write_text('{"items": ["report"]}', encoding="utf-8")
    return version_id
