"""Token lengths of training examples and what a max length cuts off."""

from pathlib import Path
from typing import Any

from tunehive.core.datasets.formatting import prepare_dataset
from tunehive.core.datasets.lengths import LengthStats, measure_dataset_lengths, measure_lengths
from tunehive.core.models.sources import ModelRef, resolve_model


class WordTokenizer:
    """One token per word: easy to count by hand."""

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, Any]:
        return {"input_ids": [text.split() for text in texts]}

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool = False
    ) -> list[str]:
        words = [w for m in messages for w in [m["role"], *m["content"].split()]]
        return words + (["assistant"] if add_generation_prompt else [])


def test_cut_and_lost_answers() -> None:
    stats = LengthStats(totals=[10, 20, 30, 40], prompts=[5, 15, 25, 35])
    assert stats.count == 4
    assert stats.cut(25) == 2  # 30 and 40 lose the end of their answer
    assert stats.answer_lost(25) == 2  # prompts of 25 and 35 leave no room for an answer
    assert stats.cut(40) == 0
    assert stats.needed_for(0.5) == 30
    assert LengthStats(totals=[], prompts=[]).percentile(0.9) == 0


def test_instruction_examples_are_counted_as_trained() -> None:
    rows = [
        {"instruction": "Basınç kaç bar?", "output": "On bar."},
        {"instruction": "Uzun", "input": " ".join(["kelime"] * 50), "output": "Kısa."},
    ]
    prepared = prepare_dataset(rows, name="t")
    stats = measure_lengths(prepared.examples, prepared.format, WordTokenizer())
    # "### Instruction:" (2) + 3 words + "### Response:" (2) = 7 prompt tokens
    assert stats.prompts[0] == 7
    assert stats.totals[0] == 7 + 2 + 1  # answer words + end-of-text token
    assert stats.answer_lost(40) == 1  # the 50-word input fills the limit
    assert stats.cut(20) == 1


def test_chat_examples_use_the_chat_template() -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Kayış nasıl kontrol edilir?"},
                {"role": "assistant", "content": "Gerginliğe bak."},
            ]
        }
    ]
    prepared = prepare_dataset(rows, name="t")
    stats = measure_lengths(prepared.examples, prepared.format, WordTokenizer())
    assert stats.prompts == [1 + 4 + 1]  # role, four words, generation prompt
    assert stats.totals == [1 + 4 + 1 + 2]


def test_dataset_file_with_a_real_tokenizer(instructions_jsonl: Path, tiny_model_dir: Path) -> None:
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    stats = measure_dataset_lengths(instructions_jsonl, model)
    assert stats.count > 0
    assert all(p < t for p, t in zip(stats.prompts, stats.totals, strict=True))
    assert stats.cut(8) > 0
    assert stats.cut(100_000) == 0
