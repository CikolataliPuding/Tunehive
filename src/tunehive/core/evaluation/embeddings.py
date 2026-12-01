"""Local sentence embeddings for ``semantic`` checks.

Runs on the CPU so it never competes with a model on the GPU. The default model is
small and multilingual; its revision is pinned at load time and recorded in reports.
"""

from collections.abc import Sequence

from tunehive.core.models.sources import ModelRef, resolve_model

DEFAULT_SEMANTIC_MODEL = ModelRef(
    source="hf", ref="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


class TransformerEmbedder:
    """Mean-pooled embeddings from a Hugging Face encoder model."""

    def __init__(self, ref: ModelRef = DEFAULT_SEMANTIC_MODEL, max_length: int = 256) -> None:
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()  # type: ignore[no-untyped-call]

        resolved = resolve_model(ref)
        revision = resolved.revision if resolved.source == "hf" else None
        self.model_id = resolved.model_id
        self.revision = resolved.revision
        self._max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(resolved.load_from, revision=revision)
        self._model = AutoModel.from_pretrained(resolved.load_from, revision=revision)
        self._model.eval()

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        import torch

        batch = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = self._model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vectors: list[list[float]] = pooled.tolist()
        return vectors
