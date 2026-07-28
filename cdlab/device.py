"""Device selection + environment sanity checks.

The single most common reason a local CV notebook explodes on cell 1 is a
torch / torchvision version mismatch (they ship as a matched pair). We detect
that here instead of letting it surface 40 cells later as a cryptic
``operator torchvision::nms does not exist``.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass

# Let unimplemented MPS kernels silently fall back to CPU instead of raising.
# Must be set before the first torch op touches MPS.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402


@dataclass
class EnvReport:
    device: torch.device
    torch_version: str
    torchvision_version: str
    ok: bool
    notes: list[str]

    def __str__(self) -> str:
        head = f"device={self.device}  torch={self.torch_version}  torchvision={self.torchvision_version}"
        body = "\n".join(f"  - {n}" for n in self.notes)
        return f"{head}\n{body}" if body else head


def pick_device(prefer: str | None = None) -> torch.device:
    """cuda > mps > cpu, unless `prefer` forces one."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def check_env(prefer: str | None = None) -> EnvReport:
    notes: list[str] = []
    ok = True

    try:
        import torchvision

        tv_version = torchvision.__version__
    except Exception as exc:  # pragma: no cover - environment dependent
        return EnvReport(
            device=torch.device("cpu"),
            torch_version=torch.__version__,
            torchvision_version="<import failed>",
            ok=False,
            notes=[f"torchvision import failed: {exc}"],
        )

    # The real test: is the C++ extension loaded and registered?
    try:
        import torchvision.ops as tvops

        tvops.nms(
            torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            torch.tensor([0.9]),
            0.5,
        )
    except Exception as exc:
        ok = False
        notes.append(
            f"torchvision ops are dead ({type(exc).__name__}). torch {torch.__version__} "
            f"and torchvision {tv_version} are not a matched pair -- reinstall both together."
        )

    device = pick_device(prefer)

    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        notes.append(f"CUDA: {name} (sm_{cap[0]}{cap[1]}), torch built for CUDA {torch.version.cuda}")
        if cap[0] >= 12 and not torch.cuda.get_arch_list():
            ok = False
        arch_list = torch.cuda.get_arch_list()
        if f"sm_{cap[0]}{cap[1]}" not in arch_list:
            ok = False
            notes.append(
                f"This torch build has no kernels for sm_{cap[0]}{cap[1]} (has: {arch_list}). "
                "Blackwell (RTX 50xx) needs a cu128+ wheel: "
                "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
            )
    elif device.type == "mps":
        notes.append(
            "Apple MPS. Expect ~5-15x slower than a 5080 for detection training, and set "
            "num_workers=0..2 in DataLoader (fork + MPS deadlocks are common in notebooks)."
        )
        notes.append("PYTORCH_ENABLE_MPS_FALLBACK=1 is set, so missing kernels fall back to CPU silently.")
    else:
        notes.append("CPU only. Fine for the visualisation cells, painful for training.")

    notes.append(f"python {sys.version.split()[0]} on {platform.platform()}")
    return EnvReport(device, torch.__version__, tv_version, ok, notes)


def sync(device: torch.device) -> None:
    """Block until queued GPU work finishes -- required before any timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_everything(seed: int = 0) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
