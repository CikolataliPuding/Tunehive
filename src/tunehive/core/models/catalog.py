"""Base models to suggest, and inspecting a model before training.

The suggestions are small instruction-tuned models that fit QLoRA training on a
4 to 8 GB GPU. Users can enter any Hugging Face ID or local folder instead.
"""

from pydantic import BaseModel, ConfigDict

from tunehive.core.models.sources import ModelRef, ResolvedModel, resolve_model
from tunehive.core.models.vram import ModelShape, read_model_shape


class SuggestedModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    size: str
    license: str
    gated: bool = False
    """Gated models need a Hugging Face account that accepted the license."""


SUGGESTED_MODELS: tuple[SuggestedModel, ...] = (
    SuggestedModel(model_id="Qwen/Qwen2.5-0.5B-Instruct", size="0.5B", license="apache-2.0"),
    SuggestedModel(model_id="Qwen/Qwen2.5-1.5B-Instruct", size="1.5B", license="apache-2.0"),
    SuggestedModel(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct", size="1.7B", license="apache-2.0"
    ),
    SuggestedModel(
        model_id="meta-llama/Llama-3.2-1B-Instruct", size="1B", license="llama3.2", gated=True
    ),
)


class ModelInfo(BaseModel):
    """A resolved base model and its architecture. The memory estimate is computed
    from this on demand, so changing batch size or length needs no new download."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resolved: ResolvedModel
    shape: ModelShape


def inspect_model(ref: ModelRef) -> ModelInfo:
    """Resolve a model and read its size. Downloads only ``config.json`` and metadata.

    Raises ``TunehiveError`` (``model.not_found``, ``model.shape_unavailable``).
    """
    resolved = resolve_model(ref)
    return ModelInfo(resolved=resolved, shape=read_model_shape(resolved))
