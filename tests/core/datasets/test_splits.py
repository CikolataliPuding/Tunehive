from typing import Any

import pytest

from tunehive.core.datasets.splits import (
    SplitSettings,
    deduplicate,
    example_hash,
    prompt_key,
    split_examples,
    use_validation_file,
)
from tunehive.core.errors import render_message


def ex(prompt: Any, completion: Any = "answer") -> dict[str, Any]:
    return {"prompt": prompt, "completion": completion}


def many(n: int, start: int = 0) -> list[dict[str, Any]]:
    return [ex(f"question {i}", f"answer {i}") for i in range(start, start + n)]


@pytest.mark.parametrize(
    ("total", "validation", "warning"),
    [
        (19, 0, "validation.skipped_small"),  # below min_dataset: no split
        (100, 20, "validation.small"),  # 10% = 10 -> min 50 -> capped at 20%
        (300, 50, None),  # 10% = 30 -> raised to 50
        (1000, 100, None),  # 10%
    ],
)
def test_validation_size_rules(total: int, validation: int, warning: str | None) -> None:
    result = split_examples(many(total), SplitSettings())
    assert result.info.validation_rows == validation == len(result.validation)
    assert result.info.train_rows + validation == total
    assert [w.key for w in result.info.warnings] == ([warning] if warning else [])


def test_warnings_render_as_plain_text() -> None:
    (warning,) = split_examples(many(100), SplitSettings()).info.warnings
    assert render_message(warning.key, warning.params).startswith("Only 20 validation examples")


def test_split_is_deterministic_and_depends_on_seed() -> None:
    a = split_examples(many(500), SplitSettings(seed=1))
    assert a == split_examples(many(500), SplitSettings(seed=1))
    b = split_examples(many(500), SplitSettings(seed=2))
    assert a.info.validation_hashes != b.info.validation_hashes
    assert a.info.validation_hashes == sorted(example_hash(e) for e in a.validation)


def test_adding_rows_keeps_existing_rows_on_their_side() -> None:
    before = split_examples(many(1000), SplitSettings())
    after = split_examples(many(1100), SplitSettings())
    before_val = {e["prompt"] for e in before.validation}
    after_val = {e["prompt"] for e in after.validation}
    after_train = {e["prompt"] for e in after.train}
    # The validation set grows from 100 to 110. Old rows keep their relative rank, so
    # at most a few old validation rows (at the boundary) move into training.
    moved_to_train = before_val & after_train
    assert len(moved_to_train) <= 10
    assert len(before_val & after_val) == len(before_val) - len(moved_to_train)


def test_duplicates_are_dropped_after_normalization() -> None:
    rows = [ex("What is  the PRESSURE?", "10 bar"), ex("what is the pressure?", "10  BAR")]
    unique, dropped = deduplicate(rows)
    assert (len(unique), dropped) == (1, 1)


def test_same_question_never_lands_on_both_sides() -> None:
    rows = many(200)
    rows += [ex("question 7", f"another answer {i}") for i in range(5)]
    result = split_examples(rows, SplitSettings())
    train_keys = {prompt_key(e) for e in result.train}
    validation_keys = {prompt_key(e) for e in result.validation}
    assert not train_keys & validation_keys


def test_chat_conversations_stay_whole() -> None:
    conversations = [
        ex(
            [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "follow-up"},
            ],
            [{"role": "assistant", "content": f"reply {i}"}],
        )
        for i in range(300)
    ]
    result = split_examples(conversations, SplitSettings())
    assert len(result.validation) == 50
    assert all(len(e["prompt"]) == 3 for e in result.validation)


def test_validation_file_removes_overlapping_training_rows() -> None:
    validation = [ex("Question 1"), ex("question 2")]
    result = use_validation_file(many(10), validation)
    assert result.info.source == "file"
    assert result.info.train_rows == 8
    assert [w.key for w in result.info.warnings] == ["validation.overlaps_training"]
    assert result.info.warnings[0].params == {"count": 2}
