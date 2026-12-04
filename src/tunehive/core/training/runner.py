"""Runs one LoRA / QLoRA supervised fine-tuning job and reports it as events.

This runs inside the training subprocess (see ``worker.py``), but it is plain Python
so tests and scripts can also call it directly.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tunehive.core.datasets.formatting import DatasetFormat, PreparedDataset, prepare_dataset
from tunehive.core.datasets.loading import dataset_name_from_path, read_rows
from tunehive.core.datasets.sources import read_provenance
from tunehive.core.datasets.splits import (
    Example,
    SplitResult,
    no_validation,
    split_examples,
    use_validation_file,
)
from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import (
    Device,
    HardwareInfo,
    detect_hardware,
    is_out_of_memory,
    peak_memory_bytes,
    reset_peak_memory,
)
from tunehive.core.models.sources import ResolvedModel, resolve_model
from tunehive.core.training.callback import (
    Clock,
    EventCallback,
    ProgressThrottle,
    RunContext,
)
from tunehive.core.training.config import AdvancedSettings, TrainingConfig
from tunehive.core.training.record import (
    BaseModelRecord,
    DatasetRecord,
    RunRecord,
    library_versions,
    utc_now,
    write_run_record,
)
from tunehive.core.training.types import ADAPTER_DIR, EventSink
from tunehive.protocol.events import (
    DatasetLoaded,
    DatasetLoadedPayload,
    TrainingCancelled,
    TrainingCancelledPayload,
    TrainingFinished,
    TrainingFinishedPayload,
    TrainingStarted,
    TrainingStartedPayload,
)
from tunehive.protocol.jobs import EIGHT_BIT_OPTIMIZERS, Attention

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass(frozen=True)
class RunOutcome:
    status: Literal["finished", "cancelled"]
    completed_steps: int
    final_loss: float | None
    adapter_dir: Path | None
    validation_metrics: dict[str, float]


def run_training(
    config: TrainingConfig,
    sink: EventSink,
    cancel_requested: Callable[[], bool] = lambda: False,
    clock: Clock = time.monotonic,
) -> RunOutcome:
    """Train, emitting dataset.loaded, training.started, progress and a final event.

    With a validation set, ``evaluation.done`` (validation loss and perplexity) is
    emitted just before ``training.finished``. Raises :class:`TunehiveError` for
    problems the user can fix. Failure events are the caller's job, because the
    caller also has to report crashes.
    """
    started_clock = clock()
    started_at = utc_now()
    context = RunContext(config.actor, config.assistant_id, config.run_id)

    hardware = detect_hardware()
    device = choose_device(config.device, config.method, hardware)

    dataset = prepare_dataset(
        read_rows(config.dataset_path),
        name=dataset_name_from_path(config.dataset_path),
        dataset_format=config.dataset_format,
    )
    sink(
        DatasetLoaded(
            actor=config.actor,
            assistant_id=config.assistant_id,
            run_id=config.run_id,
            payload=DatasetLoadedPayload(
                dataset_version_id=dataset.version_id,
                dataset_name=dataset.name,
                num_rows=dataset.num_rows,
                format=dataset.format,
            ),
        )
    )
    split = _split(config, dataset)
    for warning in split.info.warnings:
        _log_warning(warning.key, warning.params)

    resolved = resolve_model(config.model)
    total_steps = config.total_steps(len(split.train))

    reset_peak_memory()
    validation_metrics: dict[str, float] = {}
    try:
        check_advanced(config.advanced, device)
        model, tokenizer = load_base_model(
            resolved, config.method, device, hardware, config.advanced.attention
        )
        if dataset.format == "chat" and not getattr(tokenizer, "chat_template", None):
            raise TunehiveError("dataset.chat_needs_template")
        callback = EventCallback(
            context,
            sink,
            total_steps,
            ProgressThrottle(config.progress_interval_seconds, clock),
            cancel_requested,
            clock,
            early_stopping_patience=config.advanced.early_stopping_patience,
        )
        trainer = _build_trainer(
            model,
            tokenizer,
            split,
            config,
            device,
            hardware,
            total_steps,
            _eval_steps(config, split, total_steps),
        )
        trainer.add_callback(callback)

        sink(
            TrainingStarted(
                **context.ids(),
                payload=TrainingStartedPayload(
                    base_model_id=resolved.model_id,
                    base_model_revision=_safe_revision(resolved.revision),
                    base_model_license=resolved.license,
                    method=config.method,
                    dataset_version_id=dataset.version_id,
                    dataset_name=dataset.name,
                    total_steps=total_steps,
                    hyperparameters=config.hyperparameters(),
                ),
            )
        )

        if not cancel_requested():
            trainer.train()
        callback.flush()
        cancelled = callback.cancelled or (cancel_requested() and callback.step < total_steps)
        if not cancelled and split.validation and callback.last_validation_step != callback.step:
            trainer.evaluate()  # the callback emits evaluation.done for it
        validation_metrics = callback.last_validation if not cancelled else {}
    except Exception as exc:
        if is_out_of_memory(exc):
            raise TunehiveError("training.out_of_memory") from exc
        raise

    adapter_dir: Path | None = None
    if not cancelled:
        adapter_dir = config.output_dir / ADAPTER_DIR
        trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(adapter_dir)

    outcome = RunOutcome(
        status="cancelled" if cancelled else "finished",
        completed_steps=callback.step,
        final_loss=callback.last_loss,
        adapter_dir=adapter_dir,
        validation_metrics=validation_metrics,
    )
    write_run_record(
        RunRecord(
            status=outcome.status,
            config=config,
            dataset=DatasetRecord(
                name=dataset.name,
                format=dataset.format,
                version_id=dataset.version_id,
                template_id=dataset.template_id,
                num_rows=dataset.num_rows,
                source=read_provenance(config.dataset_path),
            ),
            split=split.info,
            base_model=BaseModelRecord(
                model_id=resolved.model_id,
                source=resolved.source,
                revision=resolved.revision,
                license=resolved.license,
            ),
            device=device,
            total_steps=total_steps,
            completed_steps=outcome.completed_steps,
            final_loss=outcome.final_loss,
            validation_metrics=validation_metrics,
            peak_memory_bytes=peak_memory_bytes() if device == "cuda" else None,
            started_at=started_at,
            ended_at=utc_now(),
            library_versions=library_versions(),
        ),
        config.output_dir,
    )

    if cancelled:
        sink(
            TrainingCancelled(
                **context.ids(), payload=TrainingCancelledPayload(step=outcome.completed_steps)
            )
        )
        return outcome
    sink(
        TrainingFinished(
            **context.ids(),
            payload=TrainingFinishedPayload(
                total_steps=total_steps,
                final_loss=outcome.final_loss,
                duration_seconds=max(0.0, clock() - started_clock),
            ),
        )
    )
    return outcome


def _split(config: TrainingConfig, dataset: PreparedDataset) -> SplitResult:
    settings = config.validation
    if not settings.enabled:
        return no_validation(dataset.examples)
    if settings.path is not None:
        validation = prepare_dataset(
            read_rows(settings.path),
            name=dataset_name_from_path(settings.path),
            dataset_format=dataset.format,
        )
        return use_validation_file(dataset.examples, validation.examples)
    return split_examples(dataset.examples, settings.split)


def _eval_steps(config: TrainingConfig, split: SplitResult, total_steps: int) -> int | None:
    """Steps between validation passes, or None to validate only at the end."""
    passes = config.validation.passes
    if not split.validation or passes <= 1 or total_steps < 2:
        return None
    return max(1, total_steps // passes)


def _log_warning(key: str, params: dict[str, int | str]) -> None:
    import sys

    from tunehive.core.errors import render_message

    print(f"WARNING: {render_message(key, params)}", file=sys.stderr, flush=True)


def choose_device(preference: str, method: str, hardware: HardwareInfo) -> Device:
    """Resolve "auto" and check the device is usable for the training method."""
    device: Device = hardware.device if preference == "auto" else preference  # type: ignore[assignment]
    if device != "cpu" and device != hardware.device:
        raise TunehiveError("training.device_unavailable", device=device)
    if method == "qlora" and device != "cuda":
        raise TunehiveError("training.qlora_needs_cuda")
    return device


def _safe_revision(revision: str | None) -> str | None:
    """Revisions go into events only if they look like plain identifiers."""
    if revision and all(c.isalnum() or c in "._-" for c in revision) and len(revision) <= 128:
        return revision
    return None


def load_base_model(
    resolved: ResolvedModel,
    method: Literal["lora", "qlora"],
    device: Device,
    hardware: HardwareInfo,
    attention: Attention = "auto",
) -> "tuple[PreTrainedModel, PreTrainedTokenizerBase]":
    """Load the base model as training uses it (4-bit for QLoRA) and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    revision = resolved.revision if resolved.source == "hf" else None
    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved.load_from, revision=revision)
    except OSError as exc:
        raise TunehiveError("model.not_found") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"revision": revision, "use_safetensors": True}
    if attention != "auto":
        kwargs["attn_implementation"] = attention
    if method == "qlora":
        compute_dtype = torch.bfloat16 if hardware.bf16_supported else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = compute_dtype
    elif device == "cuda" and hardware.bf16_supported:
        kwargs["dtype"] = torch.bfloat16
    else:
        kwargs["dtype"] = torch.float32

    try:
        model = AutoModelForCausalLM.from_pretrained(resolved.load_from, **kwargs)
    except OSError as exc:
        if "safetensors" in str(exc).lower():
            raise TunehiveError("model.no_safetensors") from exc
        raise TunehiveError("model.not_found") from exc
    model.config.use_cache = False
    return model, tokenizer


def check_advanced(advanced: AdvancedSettings, device: Device) -> None:
    """Refuse expert settings this computer can't run, before loading anything."""
    import importlib.util

    if advanced.optimizer in EIGHT_BIT_OPTIMIZERS and device != "cuda":
        raise TunehiveError("training.optimizer_needs_cuda")
    if advanced.attention == "flash_attention_2":
        if device != "cuda":
            raise TunehiveError("training.flash_attention_needs_cuda")
        if importlib.util.find_spec("flash_attn") is None:
            raise TunehiveError("training.flash_attention_missing")


def _checkpointing_args(config_class: Any, enabled: bool) -> dict[str, Any]:
    """transformers 5.x renamed gradient_checkpointing to activation_checkpointing."""
    import dataclasses

    names = {field.name for field in dataclasses.fields(config_class)}
    prefix = "activation" if "activation_checkpointing" in names else "gradient"
    return {
        f"{prefix}_checkpointing": enabled,
        f"{prefix}_checkpointing_kwargs": {"use_reentrant": False},
    }


def _build_trainer(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    split: SplitResult,
    config: TrainingConfig,
    device: Device,
    hardware: HardwareInfo,
    total_steps: int,
    eval_steps: int | None,
) -> Any:
    from datasets import Dataset
    from peft import LoraConfig
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    use_bf16 = device == "cuda" and hardware.bf16_supported
    advanced = config.advanced
    extra: dict[str, Any] = {}
    if advanced.optimizer != "default":
        extra["optim"] = advanced.optimizer
    if advanced.neftune_noise_alpha is not None:
        extra["neftune_noise_alpha"] = advanced.neftune_noise_alpha
    args = SFTConfig(
        output_dir=str(config.output_dir / "trainer"),
        max_steps=total_steps,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        eval_strategy="steps" if eval_steps else "no",
        eval_steps=eval_steps,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        seed=config.seed,
        max_length=config.max_length,
        packing=advanced.packing,
        completion_only_loss=advanced.completion_only_loss,
        lr_scheduler_type=advanced.lr_scheduler,
        warmup_steps=advanced.warmup_ratio,  # a float below 1 is a share of the steps
        weight_decay=advanced.weight_decay,
        max_grad_norm=advanced.max_grad_norm,
        **extra,
        **_checkpointing_args(SFTConfig, config.gradient_checkpointing),
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataloader_num_workers=0,
        use_cpu=device == "cpu",
        bf16=use_bf16,
        fp16=device == "cuda" and not use_bf16,
    )
    peft_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=advanced.use_rslora,
        use_dora=advanced.use_dora,
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=_to_dataset(Dataset, split.train),
        eval_dataset=_to_dataset(Dataset, split.validation) if split.validation else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )


def _to_dataset(dataset_class: Any, examples: list[Example]) -> Any:
    return dataset_class.from_list(examples)


__all__ = [
    "ADAPTER_DIR",
    "DatasetFormat",
    "RunOutcome",
    "choose_device",
    "load_base_model",
    "run_training",
]
