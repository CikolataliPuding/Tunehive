"""One training example as the model sees it: token by token, question and answer.

Built the same way the trainer and :mod:`tunehive.core.datasets.lengths` format an
example, so what Studio shows is what training uses: which tokens are the question,
which are the answer the model learns, and where ``max_length`` cuts.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunehive.core.datasets.formatting import DatasetFormat, prepare_dataset
from tunehive.core.datasets.lengths import token_ids
from tunehive.core.datasets.loading import dataset_name_from_path, read_rows
from tunehive.core.errors import TunehiveError
from tunehive.core.models.sources import ResolvedModel

MAX_SHOWN_TOKENS = 4096
"""Longer examples are shown up to here (a page of text is plenty to look at)."""

Role = Literal["prompt", "answer"]


class TokenPiece(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    """The token decoded on its own (spaces and newlines kept)."""
    token_id: int
    role: Role
    special: bool


class TokenizerInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """The tokenizer class, e.g. ``Qwen2TokenizerFast``."""
    vocab_size: int
    has_chat_template: bool
    eos_token: str | None
    pad_token: str | None
    pad_is_eos: bool
    """Padding uses the end-of-text token (Tunehive sets this when a model has none)."""


class TokenView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    count: int
    """Examples in the dataset."""
    pieces: list[TokenPiece]
    prompt_tokens: int
    total_tokens: int
    shown_all: bool
    tokenizer: TokenizerInfo

    def cut_at(self, max_length: int) -> int | None:
        """Index of the first token training drops at ``max_length``, if any."""
        return max_length if self.total_tokens > max_length else None


def tokenizer_info(tokenizer: Any) -> TokenizerInfo:
    eos, pad = tokenizer.eos_token, tokenizer.pad_token
    return TokenizerInfo(
        name=type(tokenizer).__name__,
        vocab_size=len(tokenizer),
        has_chat_template=bool(getattr(tokenizer, "chat_template", None)),
        eos_token=str(eos) if eos is not None else None,
        pad_token=str(pad) if pad is not None else None,
        pad_is_eos=pad is None or pad == eos,
    )


def example_tokens(
    example: dict[str, Any], dataset_format: DatasetFormat, tokenizer: Any
) -> tuple[list[int], int]:
    """(all token ids, how many of them are the prompt), as the trainer builds them."""
    if dataset_format == "instruction":
        prompt = tokenizer(str(example["prompt"]), add_special_tokens=False)["input_ids"]
        full = tokenizer(
            str(example["prompt"]) + str(example["completion"]), add_special_tokens=False
        )["input_ids"]
        if tokenizer.eos_token_id is not None:
            full = [*full, tokenizer.eos_token_id]  # the trainer appends end-of-text
        return list(full), len(prompt)
    prompt_ids = tokenizer.apply_chat_template(
        example["prompt"], tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(
        list(example["prompt"]) + list(example["completion"]), tokenize=True
    )
    return [int(t) for t in token_ids(full_ids)], len(token_ids(prompt_ids))


def view_example(
    examples: list[dict[str, Any]], index: int, dataset_format: DatasetFormat, tokenizer: Any
) -> TokenView:
    if not examples:
        raise TunehiveError("dataset.empty")
    index = max(0, min(index, len(examples) - 1))
    ids, prompt_count = example_tokens(examples[index], dataset_format, tokenizer)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    shown = ids[:MAX_SHOWN_TOKENS]
    pieces = [
        TokenPiece(
            text=tokenizer.decode([token]),
            token_id=token,
            role="prompt" if position < prompt_count else "answer",
            special=token in special,
        )
        for position, token in enumerate(shown)
    ]
    return TokenView(
        index=index,
        count=len(examples),
        pieces=pieces,
        prompt_tokens=prompt_count,
        total_tokens=len(ids),
        shown_all=len(shown) == len(ids),
        tokenizer=tokenizer_info(tokenizer),
    )


class TokenBrowser:
    """A dataset and a tokenizer, loaded once, to look at examples one by one."""

    def __init__(
        self,
        path: Path,
        model: ResolvedModel,
        dataset_format: DatasetFormat | Literal["auto"] = "auto",
    ) -> None:
        from transformers import AutoTokenizer

        prepared = prepare_dataset(
            read_rows(path), name=dataset_name_from_path(path), dataset_format=dataset_format
        )
        revision = model.revision if model.source == "hf" else None
        try:
            tokenizer = AutoTokenizer.from_pretrained(model.load_from, revision=revision)
        except OSError as exc:
            raise TunehiveError("model.not_found") from exc
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.examples = list(prepared.examples)
        self.format: DatasetFormat = prepared.format
        self.tokenizer = tokenizer

    def view(self, index: int) -> TokenView:
        return view_example(self.examples, index, self.format, self.tokenizer)
