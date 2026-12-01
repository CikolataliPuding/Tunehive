"""Device detection. The only place in Tunehive that talks to ``torch.cuda`` / MPS."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Device = Literal["cuda", "mps", "cpu"]


class HardwareInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Device
    device_name: str | None = None
    total_memory_bytes: int | None = None
    bf16_supported: bool = False


def detect_hardware() -> HardwareInfo:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return HardwareInfo(
            device="cuda",
            device_name=props.name,
            total_memory_bytes=props.total_memory,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    if torch.backends.mps.is_available():
        return HardwareInfo(device="mps", device_name="Apple MPS")
    return HardwareInfo(device="cpu")


def reset_peak_memory() -> None:
    """Start measuring peak device memory from now (CUDA only)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_bytes() -> int | None:
    """Peak memory reserved by PyTorch since the last reset, or None if not on CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_reserved())


def free_device_memory() -> None:
    """Release cached GPU memory after a model is no longer used."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_out_of_memory(exc: BaseException) -> bool:
    """True if ``exc`` is a CUDA or MPS out-of-memory error."""
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
