from pathlib import Path

import pytest

from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ModelRef, resolve_model
from tunehive.core.models.vram import (
    GIB,
    ModelShape,
    estimate_training_memory,
    read_model_shape,
    shape_from_config,
)

# Qwen2.5-0.5B-Instruct, from its config.json and safetensors metadata.
QWEN_05B = ModelShape(
    num_parameters=494_032_768,
    hidden_size=896,
    num_layers=24,
    vocab_size=151_936,
    intermediate_size=4864,
    num_attention_heads=14,
    num_key_value_heads=2,
    tie_word_embeddings=True,
)
GPU_4GB = HardwareInfo(device="cuda", total_memory_bytes=4 * GIB, bf16_supported=True)
CPU = HardwareInfo(device="cpu")


def estimate(**overrides: object):  # type: ignore[no-untyped-def]
    values: dict[str, object] = {
        "method": "qlora",
        "lora_r": 16,
        "batch_size": 1,
        "max_length": 512,
        "gradient_checkpointing": True,
        "hardware": GPU_4GB,
    }
    values.update(overrides)
    return estimate_training_memory(QWEN_05B, **values)  # type: ignore[arg-type]


def test_qlora_weights_are_much_smaller_than_lora() -> None:
    qlora, lora = estimate(method="qlora"), estimate(method="lora")
    assert qlora.weights_bytes < 0.5 * lora.weights_bytes
    assert lora.weights_bytes == QWEN_05B.num_parameters * 2


def test_memory_grows_with_batch_and_length() -> None:
    small = estimate()
    assert estimate(batch_size=4).total_bytes > small.total_bytes
    assert estimate(max_length=2048).total_bytes > small.total_bytes
    assert estimate(gradient_checkpointing=False).activations_bytes > small.activations_bytes


def test_large_vocab_logits_dominate_long_batches() -> None:
    big = estimate(batch_size=8, max_length=1024)
    assert big.logits_bytes > big.weights_bytes
    assert big.verdict == "too_large"


def test_small_config_fits_on_4gb() -> None:
    assert estimate().verdict == "fits"


def test_verdict_is_unknown_without_cuda() -> None:
    result = estimate(method="lora", hardware=CPU)
    assert result.available_bytes is None
    assert result.overhead_bytes == 0
    assert result.verdict == "unknown"


def test_shape_from_gpt2_style_config() -> None:
    shape = shape_from_config(
        {"n_embd": 32, "n_layer": 2, "n_head": 2, "vocab_size": 400}, num_parameters=1000
    )
    assert (shape.hidden_size, shape.num_layers, shape.intermediate_size) == (32, 2, 128)
    assert shape.num_key_value_heads == 2


def test_shape_from_incomplete_config_is_a_plain_error() -> None:
    with pytest.raises(TunehiveError) as info:
        shape_from_config({"vocab_size": 10}, num_parameters=1000)
    assert info.value.key == "model.shape_unavailable"


def test_read_local_shape_counts_parameters_from_headers(tiny_model_dir: Path) -> None:
    from transformers import AutoModelForCausalLM

    shape = read_model_shape(resolve_model(ModelRef(source="local", ref=str(tiny_model_dir))))
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    stored = sum(t.numel() for t in model.state_dict().values())
    assert shape.num_parameters <= stored
    assert shape.num_parameters >= sum(p.numel() for p in model.parameters())
    assert shape.hidden_size == 32 and shape.num_layers == 2
