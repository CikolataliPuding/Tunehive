"""The Tokens and Environment windows."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.datasets.tokens import TokenBrowser, TokenizerInfo, TokenPiece, TokenView
from tunehive.core.models.environment import EnvironmentInfo
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef, resolve_model
from tunehive.studio.chrome import TopBar
from tunehive.studio.environment_dialog import EnvironmentDialog
from tunehive.studio.i18n import install_language
from tunehive.studio.tokens_dialog import TokensDialog, length_histogram, tokens_html


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


INFO = TokenizerInfo(
    name="Fake",
    vocab_size=100,
    has_chat_template=False,
    eos_token="</s>",
    pad_token="</s>",
    pad_is_eos=True,
)


def a_view(texts: list[str], prompt: int) -> TokenView:
    pieces = [
        TokenPiece(text=t, token_id=i, role="prompt" if i < prompt else "answer", special=False)
        for i, t in enumerate(texts)
    ]
    return TokenView(
        index=0,
        count=1,
        pieces=pieces,
        prompt_tokens=prompt,
        total_tokens=len(texts),
        shown_all=True,
        tokenizer=INFO,
    )


def test_dataset_text_is_escaped() -> None:
    page = tokens_html(a_view(["<script>", "alert(1)", "</script>", "&"], prompt=1), 512)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "&amp;" in page


def test_tokens_past_the_max_length_are_struck_through() -> None:
    page = tokens_html(a_view(["a", "b", "c", "d"], prompt=1), max_length=2)
    assert page.count("line-through") == 2


def test_the_histogram_puts_every_example_in_a_bin() -> None:
    edges, counts = length_histogram([10, 10, 20, 400, 512], bins=5)
    assert len(edges) == len(counts) == 5
    assert sum(counts) == 5
    assert counts[0] == 3
    assert length_histogram([]) == ([], [])


def test_the_tokens_window_shows_an_example(
    qtbot: QtBot, tiny_model_dir: Path, instructions_jsonl: Path
) -> None:
    model = resolve_model(ModelRef(source="local", ref=str(tiny_model_dir)))
    lengths = LengthStats(totals=[20, 30, 40], prompts=[5, 6, 7])
    dialog = TokensDialog(instructions_jsonl, model, "instruction", lengths, 32, load=False)
    qtbot.addWidget(dialog)
    assert "Median 30 tokens" in dialog.lengths_note.text()
    assert "max length (32)" in dialog.lengths_note.text()

    dialog.set_browser(TokenBrowser(instructions_jsonl, model))
    assert dialog.index.maximum() == 12
    assert "question" in dialog.counts.text()
    assert "compressor" in dialog.tokens.toPlainText()
    first = dialog.tokens.toPlainText()
    dialog.index.setValue(2)
    assert dialog.tokens.toPlainText() != first


def test_the_environment_window(qtbot: QtBot) -> None:
    info = EnvironmentInfo(
        tunehive_version="0.1.0",
        python_version="3.12.10",
        platform="linux (x86_64)",
        hardware=HardwareInfo(device="cuda", device_name="RTX 4090", total_memory_bytes=24 << 30),
        torch_cuda="12.8",
        cudnn="91900",
        libraries={"torch": "2.11.0", "flash-attn": None},
        qlora=True,
        flash_attention=False,
    )
    dialog = EnvironmentDialog(load=False)
    qtbot.addWidget(dialog)
    assert not dialog.copy.isEnabled()
    dialog.show_info(info)
    assert dialog.copy.isEnabled()
    dialog.copy.click()
    clipboard = QApplication.clipboard().text()
    assert "flash-attn: not installed" in clipboard
    assert "PyTorch CUDA: 12.8" in clipboard


def test_the_hardware_label_opens_the_environment(qtbot: QtBot) -> None:
    bar = TopBar()
    qtbot.addWidget(bar)
    with qtbot.waitSignal(bar.environment_requested):
        bar.hardware.click()
