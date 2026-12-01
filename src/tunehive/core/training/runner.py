"""Runs one LoRA / QLoRA supervised fine-tuning job and reports it as events.

This runs inside the training subprocess (see ``worker.py``), but it is plain Python
so tests and scripts can also call it directly.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tunehive.core.datasets.formatting import PreparedDataset, prepare_dataset
from tunehive.core.datasets.loading import dataset_name_from_path, read_jsonl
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
    EventSink,
    ProgressThrottle,
    RunContext,
)
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.record import (
    BaseModelRecord,
    DatasetRecord,
    RunRecord,
    library_versions,
    utc_now,
    write_run_record,
)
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

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

ADAPTER_DIR = "adapter"


@dataclass(frozen=True)
class RunOutcome:
    status: Literal["finished", "cancelled"]
    completed_steps: int
    final_loss: float | None
    adapter_dir: Path | None


def run_training(
    config: TrainingConfig,
    sink: EventSink,
    cancel_requested: Callable[[], bool] = lambda: False,
    clock: Clock = time.monotonic,
) -> RunOutcome:
    """Train, emitting dataset.loaded, training.started, progress and a final event.

    Raises :class:`TunehiveError` for problems the user can fix. Failure events are
    the caller's job, because the caller also has to report crashes.
    """
    started_clock = clock()
    started_at = utc_now()
    context = RunContext(config.actor, config.assistant_id, config.run_id)

    hardware = detect_hardware()
    device = _choose_device(config, hardware)

    dataset = prepare_dataset(
        read_jsonl(config.dataset_path),
        name=dataset_name_from_path(config.dataset_path),
        dataset_format=config.dataset_format,
    )
    sink(
        DatasetLoaded(
            actor=config.actor,
            assistant_id=config.assistant_id,
            payload=DatasetLoadedPayload(
                dataset_version_id=dataset.version_id,
                dataset_name=dataset.name,
                num_rows=dataset.num_rows,
                format=dataset.format,
            ),
        )
    )

    resolved = resolve_model(config.model)
    total_steps = config.total_steps(dataset.num_rows)

    reset_peak_memory()
    try:
        model, tokenizer = _load_model(resolved, config, device, hardware)
        if dataset.format == "chat" and not getattr(tokenizer, "chat_template", None):
            raise TunehiveError("dataset.chat_needs_template")
        callback = EventCallback(
            context,
            sink,
            total_steps,
            ProgressThrottle(config.progress_interval_seconds, clock),
            cancel_requested,
            clock,
        )
        trainer = _build_trainer(model, tokenizer, dataset, config, device, hardware, total_steps)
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
    except Exception as exc:
        if is_out_of_memory(exc):
            raise TunehiveError("training.out_of_memory") from exc
        raise

    callback.flush()
    cancelled = callback.cancelled or (cancel_requested() and callback.step < total_steps)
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
            ),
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
    else:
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


def _choose_device(config: TrainingConfig, hardware: HardwareInfo) -> Device:
    device: Device = hardware.device if config.device == "auto" else config.device
    if device != "cpu" and device != hardware.device:
        raise TunehiveError("training.device_unavailable", device=device)
    if config.method == "qlora" and device != "cuda":
        raise TunehiveError("training.qlora_needs_cuda")
    return device


def _safe_revision(revision: str | None) -> str | None:
    """Revisions go into events only if they look like plain identifiers."""
    if revision and all(c.isalnum() or c in "._-" for c in revision) and len(revision) <= 128:
        return revision
    return None


def _load_model(
    resolved: ResolvedModel, config: TrainingConfig, device: Device, hardware: HardwareInfo
) -> "tuple[PreTrainedModel, PreTrainedTokenizerBase]":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    revision = resolved.revision if resolved.source == "hf" else None
    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved.load_from, revision=revision)
    except OSError as exc:
        raise TunehiveError("model.not_found") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"revision": revision}
    if config.method == "qlora":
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
        raise TunehiveError("model.not_found") from exc
    model.config.use_cache = False
    return model, tokenizer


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
    dataset: PreparedDataset,
    config: TrainingConfig,
    device: Device,
    hardware: HardwareInfo,
    total_steps: int,
) -> Any:
    from datasets import Dataset
    from peft import LoraConfig
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    use_bf16 = device == "cuda" and hardware.bf16_supported
    args = SFTConfig(
        output_dir=str(config.output_dir / "trainer"),
        max_steps=total_steps,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        seed=config.seed,
        max_length=config.max_length,
        packing=False,
        completion_only_loss=True,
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
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(dataset.examples),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
