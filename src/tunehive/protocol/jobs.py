"""Schemas for remote training: workers, jobs and what moves between them and the Hub.

A worker is a GPU machine running ``tunehive-worker``. It connects out to the Hub
with its own token, takes queued jobs, trains, streams the usual training events and
uploads the result. Clients (Studio, the CLI) submit jobs and follow them.

A job carries the training settings and the content hash of the dataset, never a
local path: the dataset file itself is uploaded separately, content-addressed.
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from tunehive.protocol.events import DisplayName, Event, Id, MessageKey, ModelId, Name

JobState = Literal["queued", "running", "finished", "failed", "cancelled"]
TERMINAL_STATES: frozenset[str] = frozenset({"finished", "failed", "cancelled"})

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
"""Lowercase hex SHA-256 of a file's bytes."""

DatasetSuffix = Literal[".jsonl", ".csv", ".parquet"]

SHA256_HEADER = "X-Tunehive-SHA256"
SUFFIX_HEADER = "X-Tunehive-Suffix"
MAX_UPLOAD_BYTES = 4 * 1024**3
"""Largest dataset or result file the Hub accepts (4 GiB)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# --- workers ---------------------------------------------------------------------------


class WorkerHardware(_Model):
    device: Literal["cuda", "mps", "cpu"]
    device_name: Annotated[str, Field(max_length=200)] | None = None
    total_memory_bytes: Annotated[int, Field(ge=0)] | None = None


class WorkerHello(_Model):
    """A worker's heartbeat: it is alive, and on what hardware."""

    hardware: WorkerHardware
    running_job_id: Id | None = None


class WorkerTick(_Model):
    """The Hub's answer to a heartbeat."""

    cancel_job_ids: list[Id]
    """Jobs on this worker that their owner asked to cancel."""


class WorkerInfo(_Model):
    worker_id: Id
    name: DisplayName
    online: bool
    last_seen: AwareDatetime | None
    hardware: WorkerHardware | None
    running_job_id: Id | None
    queued_jobs: int
    """Jobs waiting for this worker, or for any worker."""


class NewWorker(_Model):
    name: DisplayName


class CreatedWorker(_Model):
    worker_id: Id
    name: DisplayName
    token: str
    """Shown once. The Hub stores only its hash."""


# --- jobs ------------------------------------------------------------------------------


class RemoteModel(_Model):
    """A Hugging Face model: a worker can't see local folders on the user's computer."""

    model_id: ModelId
    revision: Annotated[str, Field(max_length=100)] | None = None


Optimizer = Literal["default", "adamw_torch", "adamw_8bit", "paged_adamw_8bit", "adafactor"]
Scheduler = Literal["linear", "cosine", "constant", "constant_with_warmup"]
Attention = Literal["auto", "sdpa", "eager", "flash_attention_2"]
EIGHT_BIT_OPTIMIZERS = frozenset({"adamw_8bit", "paged_adamw_8bit"})


class AdvancedTraining(_Model):
    """Expert knobs on top of the basics. The defaults are what Tunehive always did, so a
    recipe without this section trains exactly as before."""

    lr_scheduler: Scheduler = "linear"
    warmup_ratio: float = Field(default=0.0, ge=0, le=0.5)
    """Share of the steps over which the learning rate rises from 0."""
    weight_decay: float = Field(default=0.0, ge=0, le=1)
    max_grad_norm: float = Field(default=1.0, gt=0, le=100)
    """Gradient clipping."""
    optimizer: Optimizer = "default"
    """``default``: the training library's own choice. 8-bit optimizers need CUDA."""
    completion_only_loss: bool = True
    """Learn from the answers only, not from the questions."""
    packing: bool = False
    """Pack several short examples into one sequence: faster on short data."""
    neftune_noise_alpha: float | None = Field(default=None, gt=0, le=20)
    """NEFTune: noise on the embeddings while training; 5 is a common value."""
    attention: Attention = "auto"
    """``flash_attention_2`` needs the flash-attn package and a recent NVIDIA GPU."""
    use_rslora: bool = False
    """Rank-stabilized LoRA: scales by alpha/sqrt(r), steadier at high ranks."""
    use_dora: bool = False
    """DoRA: weight-decomposed LoRA; often a little better, somewhat slower."""
    early_stopping_patience: int | None = Field(default=None, ge=1, le=20)
    """Stop when the validation loss has not improved for this many validation passes."""


class RemoteTraining(_Model):
    """The settings of a training run, as a worker needs them. No paths."""

    model: RemoteModel
    dataset_name: Name | None = None
    """Shown in the team panel; optional so it can be hidden."""
    dataset_sha256: Sha256
    dataset_suffix: DatasetSuffix
    dataset_format: Literal["auto", "instruction", "chat"] = "auto"
    validation: bool = True
    validation_passes: Annotated[int, Field(ge=1, le=100)] = 10
    split_seed: int = 0
    method: Literal["lora", "qlora"] = "qlora"
    lora_r: Annotated[int, Field(ge=1, le=1024)] = 16
    lora_alpha: Annotated[int, Field(ge=1)] = 32
    lora_dropout: Annotated[float, Field(ge=0, lt=1)] = 0.05
    lora_target_modules: list[Annotated[str, Field(max_length=100)]] | Literal["all-linear"] = (
        "all-linear"
    )
    learning_rate: Annotated[float, Field(gt=0, le=1)] = 2e-4
    num_epochs: Annotated[float, Field(gt=0, le=1000)] = 1.0
    max_steps: Annotated[int, Field(ge=1)] | None = None
    batch_size: Annotated[int, Field(ge=1, le=1024)] = 4
    gradient_accumulation_steps: Annotated[int, Field(ge=1, le=1024)] = 1
    max_length: Annotated[int, Field(ge=8, le=131072)] = 512
    seed: int = 42
    gradient_checkpointing: bool = True
    advanced: AdvancedTraining | None = None
    """Expert settings; left out when all are at their defaults, so older workers still
    take the job."""


class JobRequest(_Model):
    """A client asks the Hub to train a run on a worker."""

    assistant_id: Id
    run_id: Id
    training: RemoteTraining
    worker_id: Id | None = None
    """A specific worker, or None for the first free one."""


class JobProgress(_Model):
    step: int
    total_steps: int
    loss: float | None
    eta_seconds: float | None


class JobInfo(_Model):
    job_id: Id
    actor: Id
    """The user who submitted the job; events from it carry this actor."""
    assistant_id: Id
    run_id: Id
    worker_id: Id | None
    worker_name: DisplayName | None
    state: JobState
    cancel_requested: bool
    error_code: MessageKey | None
    created_at: AwareDatetime
    started_at: AwareDatetime | None
    ended_at: AwareDatetime | None
    progress: JobProgress | None
    result_sha256: Sha256 | None
    result_bytes: int | None


class JobList(_Model):
    jobs: list[JobInfo]


class ClaimedJob(_Model):
    """What a worker gets when it takes a job."""

    job: JobInfo
    training: RemoteTraining


class JobUpdate(_Model):
    """A worker reports that a job started or ended."""

    state: Literal["running", "finished", "failed", "cancelled"]
    error_code: MessageKey | None = None


class DatasetStatus(_Model):
    sha256: Sha256
    present: bool


RUN_EVENT_TYPES = frozenset(
    {
        "dataset.loaded",
        "evaluation.done",  # validation passes during training
        "training.started",
        "training.progress",
        "training.finished",
        "training.failed",
        "training.cancelled",
    }
)
"""What a training server may report about a run it trains: nothing else goes into the
user's own event log (and from there to the Hub as the user)."""


def is_run_event(event: Event, run_id: str, assistant_id: str) -> bool:
    """An event a training server may report for this run of this assistant."""
    return (
        event.type in RUN_EVENT_TYPES
        and event.run_id == run_id
        and event.assistant_id == assistant_id
        and event.version_id is None
    )
