from datetime import UTC, datetime

import pytest

from tunehive.core.advice import Advice
from tunehive.core.advice.data import (
    duplicates_advice,
    eval_set_advice,
    personal_data_advice,
    question_generation_advice,
)
from tunehive.core.errors import MESSAGES
from tunehive.core.privacy.masking import quick_check
from tunehive.core.synthetic.questions import QuestionSettings
from tunehive.core.synthetic.run import GenerationRecord
from tunehive.core.training.record import BaseModelRecord


def generation(generated: int, rejected: dict[str, int], unreadable: int = 0) -> GenerationRecord:
    now = datetime(2026, 12, 5, tzinfo=UTC)
    return GenerationRecord(
        generation_id="q1",
        assistant_id="lab",
        status="finished",
        created_at=now,
        finished_at=now,
        created_by="u_test",
        model=BaseModelRecord(model_id="test/small", source="hf", revision="r", license="mit"),
        prompt_id="qa-v2",
        settings=QuestionSettings(),
        document_hashes=["a"],
        passages_available=10,
        passages_asked=10,
        unreadable_replies=unreadable,
        generated=generated,
        kept={"train": generated - sum(rejected.values())},
        rejected=rejected,
    )


def test_many_duplicates() -> None:
    advice = duplicates_advice(100, 30)
    assert [a.key for a in advice] == ["advice.many_duplicates"]
    assert advice[0].params == {"count": 30, "total": 100, "percent": 30, "left": 70}


ROWS = [
    {"instruction": "Müşteri ayse@firma.com yazdı", "output": "Tamam"},
    {"instruction": "Ara: 0532 123 45 67", "output": "ayse@firma.com adresine döndüm"},
    {"instruction": "Basınç 10 bar", "output": "Normal"},
]


def test_personal_data_in_a_dataset_is_pointed_out() -> None:
    check = quick_check(ROWS)
    assert check.found == {"email": 2, "phone": 1}
    assert (check.rows_checked, check.rows_with) == (3, 2)
    advice = personal_data_advice(check)
    assert [(a.key, a.severity) for a in advice] == [("advice.personal_data", "info")]
    assert advice[0].params == {"count": 3, "rows": 2, "checked": 3}
    assert quick_check(ROWS, max_rows=1).rows_checked == 1


def test_no_personal_data_advice_for_masked_copies_or_a_single_address() -> None:
    assert personal_data_advice(quick_check(ROWS, masked_copy=True)) == []
    assert personal_data_advice(quick_check(ROWS[:1])) == []
    assert personal_data_advice(None) == []


def test_a_few_duplicates_are_normal() -> None:
    assert duplicates_advice(100, 19) == []
    assert duplicates_advice(0, 0) == []


def test_weak_question_model_counts_quality_rejections_and_unreadable_replies() -> None:
    record = generation(16, {"not_in_passage": 6, "needs_context": 2}, unreadable=4)
    advice = question_generation_advice(record)
    assert [a.key for a in advice] == ["advice.weak_question_model"]
    assert advice[0].params == {"percent": 60, "model": "test/small"}


def test_duplicates_are_not_the_models_fault() -> None:
    record = generation(20, {"duplicate": 12, "same_as_eval": 3, "too_long": 1})
    assert question_generation_advice(record) == []


def test_too_few_pairs_to_judge_the_model() -> None:
    assert question_generation_advice(generation(6, {"not_in_passage": 5})) == []


def test_small_eval_set() -> None:
    advice = eval_set_advice(20)
    assert [(a.key, a.severity) for a in advice] == [("advice.small_eval_set", "info")]
    assert advice[0].params == {"count": 20, "points": 5.0}
    assert eval_set_advice(30) == []
    assert eval_set_advice(0) == []


@pytest.mark.parametrize("key", [k for k in MESSAGES if k.startswith("advice.")])
def test_every_advice_message_renders(key: str) -> None:
    params: dict[str, str | int | float] = {
        "rows": 1,
        "epochs": "2",
        "rank": 64,
        "learning_rate": "0.01",
        "suggested": "0.0002",
        "percent": 90,
        "passes": 3,
        "rise": 10,
        "count": 2,
        "total": 3,
        "left": 1,
        "model": "m",
        "points": 5.0,
        "checked": 10,
    }
    message = Advice(key=key, params=params).message
    assert "{" not in message
