"""One example token by token, counted the same way the length check (and training) does."""

import json
from pathlib import Path

from tunehive.core.datasets.lengths import measure_dataset_lengths
from tunehive.core.datasets.tokens import TokenBrowser
from tunehive.core.models.environment import LIBRARIES, detect_environment
from tunehive.core.models.sources import ModelRef, resolve_model


def test_the_view_counts_like_the_length_check(
    tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    browser = TokenBrowser(instructions_jsonl, model)
    lengths = measure_dataset_lengths(instructions_jsonl, model)
    views = [browser.view(i) for i in range(len(browser.examples))]
    assert sorted(v.total_tokens for v in views) == lengths.totals
    assert sorted(v.prompt_tokens for v in views) == lengths.prompts

    view = views[0]
    assert view.count == 12
    assert view.shown_all
    assert [p.role for p in view.pieces[: view.prompt_tokens]] == ["prompt"] * view.prompt_tokens
    assert {p.role for p in view.pieces[view.prompt_tokens :]} == {"answer"}
    assert view.pieces[-1].special  # the end-of-text token the trainer appends
    assert view.tokenizer.vocab_size > 0
    joined = "".join(p.text for p in view.pieces[:-1])
    assert "compressor" in joined
    assert view.cut_at(10_000) is None
    assert view.cut_at(5) == 5


def test_out_of_range_examples_are_clamped(tiny_model_dir: Path, instructions_jsonl: Path) -> None:
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    browser = TokenBrowser(instructions_jsonl, model)
    assert browser.view(-3).index == 0
    assert browser.view(999).index == 11


def test_chat_examples_use_the_chat_template(tiny_model_dir: Path, chat_jsonl: Path) -> None:
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    browser = TokenBrowser(chat_jsonl, model)
    assert browser.format == "chat"
    lengths = measure_dataset_lengths(chat_jsonl, model)
    # transformers 5 returns an encoding here; counting it gave 2 for every example.
    assert min(lengths.totals) > 10
    totals = sorted(browser.view(i).total_tokens for i in range(len(browser.examples)))
    assert totals == lengths.totals


def test_turkish_text_survives_decoding(tiny_model_dir: Path, tmp_path: Path) -> None:
    row = {"instruction": "Yağ basıncı neden düşük?", "output": "Filtre tıkanmış olabilir."}
    path = tmp_path / "tr.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    view = TokenBrowser(path, model).view(0)
    assert "Yağ basıncı" in "".join(p.text for p in view.pieces)


def test_the_environment_lists_versions_without_paths() -> None:
    info = detect_environment()
    assert set(info.libraries) == set(LIBRARIES)
    assert info.libraries["torch"]
    report = info.as_text()
    assert report.startswith("Tunehive ")
    assert str(Path.home()) not in report
    if info.hardware.device != "cuda":
        assert not info.qlora
        assert not info.flash_attention
