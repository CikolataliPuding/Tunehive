"""Deterministic answer generation for evaluation.

The base model is loaded once, as it was trained (4-bit for QLoRA). Adapters are
attached by name; base answers come from the same model with adapters disabled.
Decoding is greedy with a fixed ``max_new_tokens`` so results are comparable.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tunehive.core.datasets.formatting import DatasetFormat, instruction_prompt
from tunehive.core.evaluation.evalset import EvalItem
from tunehive.core.models.hardware import detect_hardware, free_device_memory
from tunehive.core.models.sources import ResolvedModel

BASE = "base"


class GenerationSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decoding: Literal["greedy"] = "greedy"
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    batch_size: int = Field(default=8, ge=1, le=64)
    """Questions generated together (left-padded). Larger is faster but uses more memory."""


def render_prompt(tokenizer: Any, item: EvalItem, dataset_format: DatasetFormat) -> str:
    """Format a question the same way the training data was formatted."""
    if dataset_format == "instruction":
        return instruction_prompt({"instruction": item.prompt, "input": item.input})
    messages = []
    if item.system:
        messages.append({"role": "system", "content": item.system})
    context = item.input.strip()
    content = f"{context}\n\n{item.prompt}" if context else item.prompt
    messages.append({"role": "user", "content": content})
    text: str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text


def context_length(config: Any) -> int | None:
    """How many positions the model can attend to, if its config says."""
    for name in ("max_position_embeddings", "n_positions", "max_sequence_length"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def generation_budget(prompt_tokens: int, max_new_tokens: int, context: int | None) -> int:
    """New tokens that still fit in the context window after the prompt (at least 1)."""
    if context is None:
        return max_new_tokens
    return max(1, min(max_new_tokens, context - prompt_tokens))


def generate_answers(
    resolved: ResolvedModel,
    method: Literal["lora", "qlora"],
    dataset_format: DatasetFormat,
    device_preference: str,
    adapters: Mapping[str, Path],
    items: Sequence[EvalItem],
    settings: GenerationSettings,
    cancel_requested: Callable[[], bool] = lambda: False,
) -> dict[str, list[str]]:
    """Answers per variant: ``base`` plus one entry per named adapter.

    Checks ``cancel_requested`` between batches and raises ``JobCancelledError``.
    """
    import torch
    from peft import PeftModel
    from transformers.utils import logging as hf_logging

    from tunehive.core.jobs.child import JobCancelledError
    from tunehive.core.training.runner import choose_device, load_base_model

    hf_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
    hardware = detect_hardware()
    device = choose_device(device_preference, method, hardware)
    model, tokenizer = load_base_model(resolved, method, device, hardware)
    tokenizer.padding_side = "left"
    # A prompt longer than the context keeps its end: that's where the question is.
    tokenizer.truncation_side = "left"
    context = context_length(model.config)

    names = list(adapters)
    peft_model = PeftModel.from_pretrained(model, str(adapters[names[0]]), adapter_name=names[0])
    for name in names[1:]:
        peft_model.load_adapter(str(adapters[name]), adapter_name=name)
    if method != "qlora":
        peft_model.to(device)
    peft_model.eval()
    peft_model.config.use_cache = True

    prompts = [render_prompt(tokenizer, item, dataset_format) for item in items]
    add_special_tokens = dataset_format == "instruction"
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def answer_all(model: Any) -> list[str]:
        answers: list[str] = []
        for start in range(0, len(prompts), settings.batch_size):
            if cancel_requested():
                raise JobCancelledError
            batch = prompts[start : start + settings.batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                add_special_tokens=add_special_tokens,
                truncation=context is not None,
                max_length=context - 1 if context is not None else None,
            ).to(device)
            prompt_tokens = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=generation_budget(
                        prompt_tokens, settings.max_new_tokens, context
                    ),
                    do_sample=False,
                    pad_token_id=pad_token_id,
                )
            # Left padding: every row's prompt ends at the same position.
            new_tokens = output[:, inputs["input_ids"].shape[1] :]
            answers += [
                str(text).strip()
                for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            ]
        return answers

    results: dict[str, list[str]] = {}
    try:
        with peft_model.disable_adapter():
            results[BASE] = answer_all(peft_model)
        for name in names:
            peft_model.set_adapter(name)
            results[name] = answer_all(peft_model)
    finally:
        del peft_model, model
        free_device_memory()
    return results
