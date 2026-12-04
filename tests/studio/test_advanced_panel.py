"""The "Advanced settings" section of the training step."""

from collections.abc import Iterator

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.training.config import AdvancedSettings
from tunehive.studio.advanced import AdvancedPanel
from tunehive.studio.draft import RunDraft
from tunehive.studio.i18n import install_language
from tunehive.studio.wizard import TrainingSetup


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def test_the_panel_round_trips_every_setting(qtbot: QtBot) -> None:
    panel = AdvancedPanel()
    qtbot.addWidget(panel)
    assert panel.settings() == AdvancedSettings()
    expert = AdvancedSettings(
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        max_grad_norm=0.3,
        optimizer="paged_adamw_8bit",
        completion_only_loss=False,
        packing=True,
        neftune_noise_alpha=5.0,
        attention="sdpa",
        use_rslora=True,
        use_dora=True,
        early_stopping_patience=3,
    )
    panel.set_settings(expert)
    assert panel.settings() == expert
    assert panel.changed_count() == 12
    with qtbot.waitSignal(panel.changed):
        panel.reset.click()
    assert panel.settings() == AdvancedSettings()


def test_advanced_settings_go_into_the_recipe(qtbot: QtBot) -> None:
    draft = RunDraft()
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    assert setup.advanced.isHidden()
    assert setup.advanced_toggle.text() == "▸ Advanced settings"

    setup.advanced_toggle.click()
    assert not setup.advanced.isHidden()
    setup.advanced.optimizer.setCurrentIndex(setup.advanced.optimizer.findData("adamw_8bit"))
    setup.advanced.early_stopping.setValue(2)
    assert draft.advanced.optimizer == "adamw_8bit"
    assert draft.advanced.early_stopping_patience == 2
    assert setup.advanced_toggle.text() == "▾ Advanced settings (2 changed)"


def test_an_8_bit_optimizer_lowers_the_memory_estimate(qtbot: QtBot) -> None:
    from tunehive.core.models.vram import ModelShape, estimate_training_memory

    shape = ModelShape(
        num_parameters=1_500_000_000,
        hidden_size=1536,
        num_layers=28,
        intermediate_size=8960,
        num_attention_heads=12,
        num_key_value_heads=2,
        vocab_size=151936,
        tie_word_embeddings=True,
    )
    gpu = HardwareInfo(device="cuda", device_name="GPU", total_memory_bytes=8 * 1024**3)
    common = {
        "method": "qlora",
        "lora_r": 64,
        "batch_size": 2,
        "max_length": 512,
        "gradient_checkpointing": True,
        "hardware": gpu,
    }
    adam = estimate_training_memory(shape, **common)  # type: ignore[arg-type]
    eight = estimate_training_memory(shape, optimizer="adamw_8bit", **common)  # type: ignore[arg-type]
    assert eight.lora_bytes < adam.lora_bytes
    assert eight.total_bytes < adam.total_bytes


def test_simple_mode_picks_settings_from_a_preset(qtbot: QtBot) -> None:
    draft = RunDraft()
    setup = TrainingSetup(draft)
    qtbot.addWidget(setup)
    setup.set_hardware(HardwareInfo(device="cpu"))
    assert setup.developer.isChecked()  # developer mode until turned off
    assert setup.preset_row.isHidden()
    assert draft.preset is None

    with qtbot.waitSignal(setup.developer_mode_changed) as changed:
        setup.developer.click()
    assert changed.args == [False]
    assert not setup.preset_row.isHidden()
    assert not setup.form.isRowVisible(setup.epochs)
    assert setup.advanced_toggle.isHidden()
    assert draft.preset == "balanced"
    assert setup.preset_buttons["balanced"].isChecked()
    assert draft.method == "lora"  # no GPU here
    assert "2 epochs" in setup.preset_note.text()

    setup.preset_buttons["best"].click()
    assert draft.preset == "best"
    assert draft.lora_r == 32
    assert draft.advanced.early_stopping_patience == 3
    assert "early" in setup.preset_note.text()

    # Developer mode starts from the preset's values and shows them all.
    setup.developer.click()
    assert draft.preset is None
    assert setup.form.isRowVisible(setup.epochs)
    assert setup.rank.value() == 32
    setup.rank.setValue(12)
    assert draft.lora_r == 12  # edited by hand, not overwritten by a preset
