from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.evaluation.checks import cosine, is_json, rouge_l_f1, run_check
from tunehive.core.evaluation.evalset import EvalItem, EvalSet, load_eval_set
from tunehive.core.evaluation.report import VariantResult, compare, event_metrics, summarize
from tunehive.core.text import normalize_text, words

# --- text -----------------------------------------------------------------------------


def test_words_keep_turkish_letters() -> None:
    assert words("Yağ seviyesini KONTROL edin!") == ["yağ", "seviyesini", "kontrol", "edin"]
    assert words("ığüşöç ĞÜŞİÖÇ") == ["ığüşöç", "ğüşiöç"]


def test_dotted_capital_i_matches_plain_i() -> None:
    assert normalize_text("İSTANBUL  İzmir") == "istanbul izmir"


# --- rouge-l --------------------------------------------------------------------------


def test_rouge_l_scores_turkish_text() -> None:
    reference = "Yağ seviyesini kontrol edin ve filtreyi değiştirin."
    assert rouge_l_f1(reference, reference) == 1.0
    partial = rouge_l_f1("Önce yağ seviyesini kontrol edin.", reference)
    assert 0.5 < partial < 1.0
    assert rouge_l_f1("Tamamen alakasız bir cümle.", reference) == 0.0


def test_rouge_l_known_value() -> None:
    # LCS("a b c d", "a c d e") = 3 -> P = R = 3/4 -> F1 = 0.75
    assert rouge_l_f1("a b c d", "a c d e") == pytest.approx(0.75)
    assert rouge_l_f1("", "a") == 0.0


# --- checks ---------------------------------------------------------------------------


def item(**values: Any) -> EvalItem:
    return EvalItem(prompt="q", **values)


@pytest.mark.parametrize(
    ("values", "answer", "passed"),
    [
        ({"check": "exact", "reference": "10 bar"}, " 10  BAR ", True),
        ({"check": "exact", "reference": "10 bar"}, "10 bar.", False),
        ({"check": "contains", "keywords": ["valf", "CONTA"]}, "Valfi kapatın, conta.", True),
        ({"check": "contains", "keywords": ["valf", "conta"]}, "Valfi kapatın.", False),
        ({"check": "contains", "reference": "ISO VG 46"}, "Use iso vg 46 oil", True),
        ({"check": "regex", "pattern": r"^\d+ bar$"}, "10 bar\n", True),
        ({"check": "regex", "pattern": r"^\d+ bar$"}, "about 10 bar", False),
        ({"check": "json"}, '{"pressure": 10}', True),
        ({"check": "json"}, '```json\n{"pressure": 10}\n```', True),
        ({"check": "json"}, "pressure: 10", False),
    ],
)
def test_binary_checks(values: dict[str, Any], answer: str, passed: bool) -> None:
    result = run_check(item(**values), answer)
    assert result.passed is passed
    assert result.score == (1.0 if passed else 0.0)


def fake_embedder(texts: Sequence[str]) -> list[list[float]]:
    return [[1.0, 0.0] if "bar" in t else [0.0, 1.0] for t in texts]


def test_semantic_check_uses_the_embedder() -> None:
    check = item(check="semantic", reference="10 bar")
    assert run_check(check, "ten bar", fake_embedder).score == 1.0
    assert run_check(check, "no idea", fake_embedder).score == 0.0
    assert run_check(check, "ten bar", fake_embedder).passed is None
    with pytest.raises(ValueError):
        run_check(check, "x")


def test_is_json_and_cosine() -> None:
    assert is_json("[1, 2]") and not is_json("")
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


# --- eval set loading -----------------------------------------------------------------


def test_load_eval_set_assigns_ids_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "evals.jsonl"
    path.write_text(
        '{"prompt": "Max pressure?", "reference": "10 bar", "check": "exact"}\n'
        '{"prompt": "Format?", "check": "json", "id": "fmt"}\n',
        encoding="utf-8",
    )
    eval_set = load_eval_set(path)
    assert [i.id for i in eval_set.items] == ["q1", "fmt"]
    assert eval_set.name == "evals"
    # Pinned: eval sets without context must keep the hash recorded in earlier versions.
    assert eval_set.hash == (
        "sha256:42450510e9c3eeb1d252b2a5b05acd579c1b6c775effd58911a77670cf87c4a9"
    )


def test_context_is_placed_like_the_training_input(tmp_path: Path) -> None:
    from tunehive.core.evaluation.generation import render_prompt

    path = tmp_path / "evals.jsonl"
    path.write_text(
        '{"prompt": "Basınç kaç bar?", "input": "Pompa en fazla 10 bar ile çalışır.",'
        ' "check": "contains", "keywords": ["10"]}\n',
        encoding="utf-8",
    )
    eval_set = load_eval_set(path)
    item = eval_set.items[0]
    assert render_prompt(None, item, "instruction") == (
        "### Instruction:\nBasınç kaç bar?\n\n"
        "### Input:\nPompa en fazla 10 bar ile çalışır.\n\n"
        "### Response:\n"
    )
    without_input = item.model_copy(update={"input": ""})
    assert render_prompt(None, without_input, "instruction") == (
        "### Instruction:\nBasınç kaç bar?\n\n### Response:\n"
    )
    assert eval_set.hash != EvalSet(name="e", items=[without_input]).hash


def test_chat_prompt_puts_the_context_before_the_question() -> None:
    from tunehive.core.evaluation.generation import render_prompt

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **_: Any) -> str:
            return repr(messages)

    item = EvalItem(prompt="Basınç?", input="10 bar.", check="json")
    assert render_prompt(Tokenizer(), item, "chat") == repr(
        [{"role": "user", "content": "10 bar.\n\nBasınç?"}]
    )


@pytest.mark.parametrize(
    "bad",
    [
        '{"prompt": "x", "check": "rouge_l"}',  # no reference
        '{"prompt": "x", "check": "regex", "pattern": "("}',  # invalid regex
        '{"prompt": "x", "check": "contains"}',  # nothing to look for
        '{"prompt": "x", "check": "bleu", "reference": "y"}',  # unknown check
        '{"prompt": "", "check": "json"}',  # empty prompt
    ],
)
def test_invalid_eval_rows_are_reported(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "evals.jsonl"
    path.write_text('{"prompt": "ok", "check": "json"}\n' + bad + "\n", encoding="utf-8")
    with pytest.raises(TunehiveError) as info:
        load_eval_set(path)
    assert info.value.key == "evalset.invalid_rows"
    assert info.value.params == {"count": 1, "first": 2}


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "evals.jsonl"
    path.write_text(
        '{"id": "a", "prompt": "x", "check": "json"}\n'
        '{"id": "a", "prompt": "y", "check": "json"}\n',
        encoding="utf-8",
    )
    with pytest.raises(TunehiveError, match="IDs more than once: a"):
        load_eval_set(path)


# --- comparing and summarizing --------------------------------------------------------


def result(score: float, passed: bool | None = None) -> VariantResult:
    return VariantResult(answer="", score=score, passed=passed)


@pytest.mark.parametrize(
    ("check", "candidate", "reference", "change"),
    [
        ("rouge_l", result(0.60), result(0.50), "improved"),
        ("rouge_l", result(0.53), result(0.50), "unchanged"),  # within the tie margin
        ("semantic", result(0.40), result(0.50), "regressed"),
        ("exact", result(1, True), result(0, False), "improved"),
        ("exact", result(0, False), result(1, True), "regressed"),
        ("json", result(1, True), result(1, True), "unchanged"),
    ],
)
def test_compare(
    check: str, candidate: VariantResult, reference: VariantResult, change: str
) -> None:
    assert compare(check, candidate, reference) == change


def test_summary_and_event_metrics_have_no_text() -> None:
    from tunehive.core.evaluation.report import ItemResult

    items = [
        ItemResult(
            item_id="q1",
            check="exact",
            prompt="secret question",
            reference="secret answer",
            results={"base": result(0, False), "candidate": result(1, True)},
            change="improved",
        ),
        ItemResult(
            item_id="q2",
            check="rouge_l",
            prompt="p",
            reference="r",
            results={"base": result(0.2), "candidate": result(0.4)},
            change="improved",
        ),
    ]
    summary = summarize(items, "base")
    assert (summary.improved, summary.regressed, summary.unchanged) == (2, 0, 0)
    assert summary.variants["candidate"].pass_rate == 1.0
    assert summary.variants["base"].mean_scores == {"rouge_l": 0.2}
    metrics = event_metrics(summary)
    assert metrics["candidate.pass_rate"] == 1.0
    assert metrics["candidate.rouge_l"] == 0.4
    assert all(isinstance(v, float | int) for v in metrics.values())


def test_generation_stays_inside_the_context_window() -> None:
    from types import SimpleNamespace

    from tunehive.core.evaluation.generation import context_length, generation_budget

    assert context_length(SimpleNamespace(n_positions=128)) == 128
    assert context_length(SimpleNamespace(max_position_embeddings=4096, n_positions=1)) == 4096
    assert context_length(SimpleNamespace()) is None
    assert generation_budget(100, 256, 128) == 28
    assert generation_budget(127, 256, 128) == 1
    assert generation_budget(10, 256, None) == 256
