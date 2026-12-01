"""Command-line interface: ``tunehive check``, ``tunehive train`` and ``tunehive events``."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from tunehive.core.errors import TunehiveError, render_message
from tunehive.core.eventlog.store import EventLog
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import (
    DatasetLoaded,
    Event,
    TrainingCancelled,
    TrainingFailed,
    TrainingFinished,
    TrainingProgress,
    TrainingStarted,
)

EVENT_LOG_PATH = Path(".tunehive") / "events.sqlite"
LOG_FILE = "train.log"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="tunehive")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="estimate GPU memory for a config before training")
    check.add_argument("config", type=Path)

    train = commands.add_parser("train", help="fine-tune a model from a JSON config file")
    train.add_argument("config", type=Path)
    train.add_argument("--project", type=Path, default=Path("."), help="project folder")

    events = commands.add_parser("events", help="show events from the local event log")
    events.add_argument("--project", type=Path, default=Path("."), help="project folder")
    events.add_argument("--run", dest="run_id", default=None, help="only this run")

    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args.config)
    if args.command == "train":
        return _train(args.config, args.project)
    return _events(args.project, args.run_id)


def _load_config(config_path: Path) -> TrainingConfig | None:
    try:
        config = TrainingConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    except OSError:
        print(f"Could not read the config file '{config_path}'.", file=sys.stderr)
        return None
    except ValidationError as exc:
        print("The config file is not valid:", file=sys.stderr)
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "(file)"
            print(f"  {where}: {error['msg']}", file=sys.stderr)
        return None
    return config


def _check(config_path: Path) -> int:
    config = _load_config(config_path)
    if config is None:
        return 2
    from tunehive.core.models.hardware import detect_hardware
    from tunehive.core.models.sources import resolve_model
    from tunehive.core.models.vram import estimate_training_memory, read_model_shape

    try:
        hardware = detect_hardware()
        shape = read_model_shape(resolve_model(config.model))
    except TunehiveError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    estimate = estimate_training_memory(
        shape,
        method=config.method,
        lora_r=config.lora.r,
        batch_size=config.batch_size,
        max_length=config.max_length,
        gradient_checkpointing=config.gradient_checkpointing,
        hardware=hardware,
    )
    device = hardware.device_name or hardware.device.upper()
    print(f"Model: {shape.num_parameters / 1e9:.2f}B parameters, device: {device}")
    print(f"Estimated memory for {config.method.upper()} training (rough):")
    for label, value in [
        ("weights", estimate.weights_bytes),
        ("LoRA + optimizer", estimate.lora_bytes),
        ("activations", estimate.activations_bytes),
        ("logits", estimate.logits_bytes),
        ("CUDA overhead", estimate.overhead_bytes),
    ]:
        print(f"  {label:<18}{format_bytes(value):>10}")
    print(f"  {'total':<18}{format_bytes(estimate.total_bytes):>10}")
    if estimate.available_bytes is None:
        print("No CUDA GPU: memory use cannot be checked against a limit.")
        return 0
    available = format_bytes(estimate.available_bytes)
    messages = {
        "fits": f"Should fit in the {available} available.",
        "tight": f"Tight: close to the {available} available. It may run out of memory.",
        "too_large": (
            f"Likely too large for the {available} available. Try a smaller batch size, "
            "a shorter max_length, QLoRA or gradient checkpointing."
        ),
    }
    print(messages.get(estimate.verdict, ""))
    return 0 if estimate.verdict != "too_large" else 1


def format_bytes(value: int) -> str:
    return f"{value / 1024**3:.2f} GiB"


def _train(config_path: Path, project: Path) -> int:
    config = _load_config(config_path)
    if config is None:
        return 2

    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / LOG_FILE
    with (
        EventLog(project / EVENT_LOG_PATH) as event_log,
        log_path.open("a", encoding="utf-8") as log_file,
    ):

        def on_event(event: Event) -> None:
            event_log.append(event)
            print(format_event(event), flush=True)

        process = TrainingProcess(config, on_event, on_log=LogWriter(log_file))
        print(f"Run {config.run_id}: logs in {log_path}", flush=True)
        process.start()
        return _wait_with_cancel(process)


def _wait_with_cancel(process: TrainingProcess) -> int:
    """Wait for training. First Ctrl+C cancels gracefully, the second one kills."""
    while True:
        try:
            return process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            continue
        except KeyboardInterrupt:
            if process.running and not process.cancel_requested:
                print("Cancelling after the current step (Ctrl+C again to stop now)...", flush=True)
                process.cancel()
            else:
                print("Stopping now.", flush=True)
                process.kill()


class LogWriter:
    """Appends subprocess log lines to the run's log file."""

    def __init__(self, log_file: TextIO) -> None:
        self._file = log_file

    def __call__(self, line: str) -> None:
        self._file.write(line + "\n")
        self._file.flush()


def _events(project: Path, run_id: str | None) -> int:
    path = project / EVENT_LOG_PATH
    if not path.exists():
        print("No events yet.")
        return 0
    with EventLog(path) as event_log:
        for event in event_log.events(run_id):
            print(f"{event.timestamp:%Y-%m-%d %H:%M:%S}  {format_event(event)}")
    return 0


def format_event(event: Event) -> str:
    """One human-readable line per event."""
    match event:
        case DatasetLoaded(payload=p):
            name = p.dataset_name or "dataset"
            return f"Dataset '{name}' loaded: {p.num_rows} rows ({p.dataset_version_id[:19]}...)"
        case TrainingStarted(payload=p):
            return (
                f"Training {p.base_model_id} with {p.method.upper()} for {p.total_steps} steps "
                f"(run {event.run_id})"
            )
        case TrainingProgress(payload=p):
            parts = [f"step {p.step}/{p.total_steps}"]
            if p.loss is not None:
                parts.append(f"loss {p.loss:.4f}")
            if p.learning_rate is not None:
                parts.append(f"lr {p.learning_rate:.2e}")
            if p.eta_seconds is not None:
                parts.append(f"ETA {format_duration(p.eta_seconds)}")
            return "  ".join(parts)
        case TrainingFinished(payload=p):
            loss = f", final loss {p.final_loss:.4f}" if p.final_loss is not None else ""
            return f"Training finished in {format_duration(p.duration_seconds)}{loss}"
        case TrainingCancelled(payload=p):
            return f"Training cancelled at step {p.step}"
        case TrainingFailed(payload=p):
            return f"Training failed: {render_message(p.error_code)}"
        case _:
            return event.type


def format_duration(seconds: float) -> str:
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


if __name__ == "__main__":
    sys.exit(main())
