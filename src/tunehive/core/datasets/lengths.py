"""How long the training examples are in tokens, and what a max length cuts off.

The trainer cuts every example at ``max_length`` tokens from the end, and only the
answer (completion) is trained on. An example longer than the limit loses the end of
its answer; one whose prompt alone fills the limit loses the whole answer and teaches
the model nothing. These counts are shown before training so the user can pick a
length that fits the data.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.datasets.formatting import DatasetFormat, prepare_dataset
from tunehive.core.datasets.loading import dataset_name_from_path, read_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.models.sources import ResolvedModel


class LengthStats(BaseModel):
    """Token counts of a dataset's examples, sorted ascending."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    totals: list[int]
    """Prompt plus answer, per example."""
    prompts: list[int]
    """Prompt only, per example."""

    @property
    def count(self) -> int:
        return len(self.totals)

    def cut(self, max_length: int) -> int:
        """Examples whose answer is cut short (or lost) at ``max_length``."""
        return sum(1 for total in self.totals if total > max_length)

    def answer_lost(self, max_length: int) -> int:
        """Examples whose prompt alone fills ``max_length``: nothing left to train on."""
        return sum(1 for prompt in self.prompts if prompt >= max_length)

    def percentile(self, fraction: float) -> int:
        """Length below which ``fraction`` of the examples fall (0 for no examples)."""
        if not self.totals:
            return 0
        index = min(len(self.totals) - 1, int(fraction * len(self.totals)))
        return self.totals[index]

    def needed_for(self, fraction: float = 0.95) -> int:
        """A max length that keeps ``fraction`` of the examples whole."""
        return self.percentile(fraction)


def measure_lengths(
    examples: Sequence[dict[str, Any]], dataset_format: DatasetFormat, tokenizer: Any
) -> LengthStats:
    """Count tokens the way the trainer formats each example."""
    if dataset_format == "instruction":
        prompts = [str(example["prompt"]) for example in examples]
        fulls = [str(example["prompt"]) + str(example["completion"]) for example in examples]
        prompt_counts = _count(tokenizer, prompts)
        # +1 for the end-of-text token the trainer appends.
        total_counts = [n + 1 for n in _count(tokenizer, fulls)]
    else:
        prompt_counts, total_counts = [], []
        for example in examples:
            prompt_ids = tokenizer.apply_chat_template(
                example["prompt"], tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                list(example["prompt"]) + list(example["completion"]), tokenize=True
            )
            prompt_counts.append(len(token_ids(prompt_ids)))
            total_counts.append(len(token_ids(full_ids)))
    return LengthStats(totals=sorted(total_counts), prompts=sorted(prompt_counts))


def measure_dataset_lengths(
    path: Path,
    model: ResolvedModel,
    dataset_format: DatasetFormat | Literal["auto"] = "auto",
) -> LengthStats:
    """Read and format a dataset file, then count its tokens with the model's tokenizer.

    Loads only the tokenizer (from the local cache, or a few MB from Hugging Face for a
    model the user chose there). Slow imports stay inside, so callers start fast.
    """
    from transformers import AutoTokenizer

    prepared = prepare_dataset(
        read_rows(path), name=dataset_name_from_path(path), dataset_format=dataset_format
    )
    revision = model.revision if model.source == "hf" else None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model.load_from, revision=revision)
    except OSError as exc:
        raise TunehiveError("model.not_found") from exc
    return measure_lengths(prepared.examples, prepared.format, tokenizer)


def token_ids(value: Any) -> list[Any]:
    """``apply_chat_template(tokenize=True)`` gives a list of ids, or (transformers 5) an
    encoding with ``input_ids``; counting the encoding itself would count its keys."""
    if isinstance(value, dict) or hasattr(value, "input_ids"):
        value = value["input_ids"]
    return list(value)


def _count(tokenizer: Any, texts: list[str]) -> list[int]:
    counts: list[int] = []
    for start in range(0, len(texts), 512):
        batch = tokenizer(texts[start : start + 512], add_special_tokens=False)
        counts.extend(len(ids) for ids in batch["input_ids"])
    return counts
