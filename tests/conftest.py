"""Shared fixtures. Tests never download models: a tiny GPT-2 is built locally."""

import json
import os
from pathlib import Path

import pytest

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
    """Keep identity files out of the real home folder."""
    home = tmp_path_factory.mktemp("tunehive-home")
    monkeypatch.setenv("TUNEHIVE_HOME", str(home))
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
