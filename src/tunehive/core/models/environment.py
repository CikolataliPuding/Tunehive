"""The software Tunehive trains with on this computer: versions, CUDA and what works.

Shown in Studio's "Environment" window and copied into bug reports. Reading it imports
torch, so callers run it off the UI thread.
"""

import importlib.util
import platform
import sys
from importlib import metadata

from pydantic import BaseModel, ConfigDict

import tunehive
from tunehive.core.models.hardware import HardwareInfo, detect_hardware

LIBRARIES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "flash-attn",
    "safetensors",
    "huggingface-hub",
    "PySide6-Essentials",
)


class EnvironmentInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tunehive_version: str
    python_version: str
    platform: str
    hardware: HardwareInfo
    torch_cuda: str | None
    """The CUDA version PyTorch was built with; None for a CPU-only build."""
    cudnn: str | None
    libraries: dict[str, str | None]
    """Installed version of each library in :data:`LIBRARIES`, None if missing."""
    qlora: bool
    """4-bit QLoRA can run here: CUDA and bitsandbytes."""
    flash_attention: bool
    """FlashAttention 2 can be chosen: CUDA and the flash-attn package."""

    def as_text(self) -> str:
        """Plain text for a bug report: versions only, no paths or data."""
        hw = self.hardware
        lines = [
            f"Tunehive {self.tunehive_version}",
            f"Python {self.python_version} on {self.platform}",
            f"Device: {hw.device} {hw.device_name or ''}".rstrip(),
            f"PyTorch CUDA: {self.torch_cuda or 'none'}, cuDNN: {self.cudnn or 'none'}",
        ]
        lines += [
            f"{name}: {version or 'not installed'}" for name, version in self.libraries.items()
        ]
        return "\n".join(lines)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def detect_environment() -> EnvironmentInfo:
    import torch

    hardware = detect_hardware()
    cuda = hardware.device == "cuda"
    cudnn_version = torch.backends.cudnn.version() if cuda else None  # type: ignore[no-untyped-call]
    libraries = {name: _version(name) for name in LIBRARIES}
    return EnvironmentInfo(
        tunehive_version=tunehive.__version__,
        python_version=platform.python_version(),
        platform=f"{sys.platform} ({platform.machine()})",
        hardware=hardware,
        torch_cuda=torch.version.cuda,
        cudnn=str(cudnn_version) if cudnn_version else None,
        libraries=libraries,
        qlora=cuda and importlib.util.find_spec("bitsandbytes") is not None,
        flash_attention=cuda and importlib.util.find_spec("flash_attn") is not None,
    )
