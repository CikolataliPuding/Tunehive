"""Fast / Balanced / Best quality turn into settings for this dataset and hardware."""

from tunehive.core.datasets.lengths import LengthStats
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.vram import MemoryEstimate
from tunehive.core.training.config import AdvancedSettings
from tunehive.core.training.presets import choose_preset, preset_max_length

GPU = HardwareInfo(device="cuda", device_name="GPU", total_memory_bytes=8 << 30)
CPU = HardwareInfo(device="cpu")


def estimate_fitting_up_to(batch_limit: int):  # type: ignore[no-untyped-def]
    def estimate(_method: str, _r: int, batch: int, _length: int) -> MemoryEstimate:
        used = (1 if batch <= batch_limit else 100) << 30
        return MemoryEstimate(
            weights_bytes=used,
            lora_bytes=0,
            activations_bytes=0,
            logits_bytes=0,
            overhead_bytes=0,
            available_bytes=8 << 30,
        )

    return estimate


def test_the_max_length_keeps_95_percent_whole() -> None:
    lengths = LengthStats(totals=[100] * 97 + [900] * 3, prompts=[10] * 100)
    assert preset_max_length(lengths) == 128  # 100 rounded up to a step of 64, at least 128
    lengths = LengthStats(totals=[300] * 96 + [5000] * 4, prompts=[10] * 100)
    assert preset_max_length(lengths) == 320
    assert preset_max_length(None) == 512
    long = LengthStats(totals=[9000] * 10, prompts=[10] * 10)
    assert preset_max_length(long) == 2048


def test_presets_grow_from_fast_to_best() -> None:
    fast = choose_preset("fast", GPU, None, 1000, estimate_fitting_up_to(8))
    balanced = choose_preset("balanced", GPU, None, 1000, estimate_fitting_up_to(8))
    best = choose_preset("best", GPU, None, 1000, estimate_fitting_up_to(8))
    assert fast.num_epochs < balanced.num_epochs < best.num_epochs
    assert fast.lora_r < balanced.lora_r < best.lora_r
    assert fast.advanced == AdvancedSettings()
    assert best.advanced.early_stopping_patience is not None
    assert {fast.method, balanced.method, best.method} == {"qlora"}


def test_the_batch_is_the_largest_that_fits() -> None:
    assert choose_preset("balanced", GPU, None, 1000, estimate_fitting_up_to(8)).batch_size == 8
    assert choose_preset("balanced", GPU, None, 1000, estimate_fitting_up_to(2)).batch_size == 2
    assert choose_preset("balanced", GPU, None, 1000, estimate_fitting_up_to(0)).batch_size == 1


def test_without_a_gpu_it_is_lora_with_a_modest_batch() -> None:
    chosen = choose_preset("fast", CPU, None, 1000)
    assert chosen.method == "lora"
    assert chosen.batch_size == 4


def test_small_datasets_get_one_more_epoch() -> None:
    assert choose_preset("fast", GPU, None, 50).num_epochs == 2.0
    assert choose_preset("fast", GPU, None, 5000).num_epochs == 1.0
