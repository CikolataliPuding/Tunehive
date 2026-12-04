"""Rough GPU memory estimate for LoRA / QLoRA training, before downloading weights.

The estimate needs only the model's ``config.json`` and its parameter count (read
from safetensors headers), never the weights themselves. It is deliberately simple
and errs on the high side; real peaks are recorded in each run's ``run.json``
(``peak_memory_bytes``) and can be used to calibrate it.
"""

import json
import math
import struct
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.models.sources import ResolvedModel

GIB = 1024**3

# Bytes per trainable (LoRA) parameter: fp32 weight + fp32 grad + two fp32 Adam states.
_BYTES_PER_TRAINABLE_PARAM = 16
# 4-bit NF4 weights with double quantization: ~0.5 byte per parameter plus block scales.
_OPTIMIZER_BYTES = {"adamw_8bit": 10, "paged_adamw_8bit": 10, "adafactor": 9}
"""Bytes per trainable parameter (weights, gradients, optimizer state) for optimizers
that keep less state than AdamW's two fp32 moments."""
_BYTES_PER_4BIT_PARAM = 0.53
# Per-token logits memory: bf16 logits, their fp32 copy for the loss, and its gradient.
# Calibrated on Qwen2.5-0.5B-Instruct, QLoRA, r=16, max_length=512, checkpointing on,
# RTX 3050 Ti 4 GB (2026-12-01): measured peaks 1.06 / 1.62 / 2.71 GiB at batch 1 / 2 / 4,
# i.e. ~0.55 GiB per full-length example, ~7 bytes per logit. 7.5 keeps a small margin.
_BYTES_PER_LOGIT = 7.5
_CUDA_CONTEXT_BYTES = int(0.5 * GIB)
# Usable share of the card's memory: drivers, the desktop and fragmentation take the rest.
_USABLE_FRACTION = 0.9


class ModelShape(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    num_parameters: int
    hidden_size: int
    num_layers: int
    vocab_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    tie_word_embeddings: bool


class MemoryEstimate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    weights_bytes: int
    lora_bytes: int
    activations_bytes: int
    logits_bytes: int
    overhead_bytes: int
    available_bytes: int | None
    """Usable memory on the selected device, or None if unknown (CPU, MPS)."""

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.lora_bytes
            + self.activations_bytes
            + self.logits_bytes
            + self.overhead_bytes
        )

    @property
    def verdict(self) -> Literal["fits", "tight", "too_large", "unknown"]:
        if self.available_bytes is None:
            return "unknown"
        if self.total_bytes <= 0.85 * self.available_bytes:
            return "fits"
        if self.total_bytes <= self.available_bytes:
            return "tight"
        return "too_large"


def estimate_training_memory(
    shape: ModelShape,
    *,
    method: Literal["lora", "qlora"],
    lora_r: int,
    batch_size: int,
    max_length: int,
    gradient_checkpointing: bool,
    hardware: HardwareInfo,
    optimizer: str = "default",
) -> MemoryEstimate:
    h, layers, i = shape.hidden_size, shape.num_layers, shape.intermediate_size
    head_dim = h // max(1, shape.num_attention_heads)
    kv = shape.num_key_value_heads * head_dim

    embedding_params = shape.vocab_size * h * (1 if shape.tie_word_embeddings else 2)
    if method == "qlora":
        # Embeddings and the LM head stay in 16-bit; the linear layers are 4-bit.
        quantized = max(0, shape.num_parameters - embedding_params)
        weights = quantized * _BYTES_PER_4BIT_PARAM + embedding_params * 2
    else:
        weights = shape.num_parameters * 2

    # LoRA on all linear layers: q, k, v, o, gate, up, down. Each adds r * (in + out).
    per_layer = lora_r * ((h + h) + 2 * (h + kv) + (h + h) + 2 * (h + i) + (i + h))
    lora = per_layer * layers * _OPTIMIZER_BYTES.get(optimizer, _BYTES_PER_TRAINABLE_PARAM)

    tokens = batch_size * max_length
    one_layer = tokens * (16 * h + 2 * i) * 2  # rough bf16 activations of one layer
    if gradient_checkpointing:
        activations = tokens * h * 2 * layers + one_layer
    else:
        activations = one_layer * layers

    logits = math.ceil(tokens * shape.vocab_size * _BYTES_PER_LOGIT)

    on_cuda = hardware.device == "cuda"
    available = (
        int(hardware.total_memory_bytes * _USABLE_FRACTION)
        if on_cuda and hardware.total_memory_bytes
        else None
    )
    return MemoryEstimate(
        weights_bytes=math.ceil(weights),
        lora_bytes=lora,
        activations_bytes=activations,
        logits_bytes=logits,
        overhead_bytes=_CUDA_CONTEXT_BYTES if on_cuda else 0,
        available_bytes=available,
    )


# --- reading the model shape ----------------------------------------------------------


def read_model_shape(resolved: ResolvedModel) -> ModelShape:
    """Read the architecture and parameter count without downloading weights."""
    try:
        if resolved.source == "local":
            folder = Path(resolved.load_from)
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            num_parameters = sum(
                count_safetensors_parameters(path) for path in folder.glob("*.safetensors")
            )
        else:
            config, num_parameters = _read_hf_shape(resolved.load_from, resolved.revision)
        return shape_from_config(config, num_parameters)
    except TunehiveError:
        raise
    except Exception as exc:
        raise TunehiveError("model.shape_unavailable") from exc


def shape_from_config(config: dict[str, Any], num_parameters: int) -> ModelShape:
    config = config.get("text_config", config)  # multimodal configs nest the LM config
    hidden = _first(config, "hidden_size", "n_embd", "d_model")
    heads = _first(config, "num_attention_heads", "n_head")
    if num_parameters <= 0:
        raise TunehiveError("model.shape_unavailable")
    return ModelShape(
        num_parameters=num_parameters,
        hidden_size=hidden,
        num_layers=_first(config, "num_hidden_layers", "n_layer", "num_layers"),
        vocab_size=_first(config, "vocab_size"),
        intermediate_size=config.get("intermediate_size") or config.get("n_inner") or 4 * hidden,
        num_attention_heads=heads,
        num_key_value_heads=config.get("num_key_value_heads") or heads,
        tie_word_embeddings=bool(config.get("tie_word_embeddings", True)),
    )


def count_safetensors_parameters(path: Path) -> int:
    """Sum the tensor sizes listed in a safetensors header (reads only the header)."""
    with path.open("rb") as handle:
        (header_length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_length))
    total = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        total += math.prod(info["shape"])
    return total


def _read_hf_shape(repo_id: str, revision: str | None) -> tuple[dict[str, Any], int]:
    from huggingface_hub import HfApi, hf_hub_download

    config_path = hf_hub_download(repo_id, "config.json", revision=revision)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    metadata = HfApi().get_safetensors_metadata(repo_id, revision=revision)
    return config, sum(metadata.parameter_count.values())


def _first(config: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    raise TunehiveError("model.shape_unavailable")
