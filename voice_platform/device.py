from __future__ import annotations

import os

import torch

_configured = False


def get_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def configure_torch(device: str | None = None) -> str:
    """Apply Apple Silicon / GPU friendly settings once at import."""
    global _configured
    if _configured:
        return get_device(device)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
    os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count() or 4))

    torch.set_num_threads(os.cpu_count() or 4)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(2, (os.cpu_count() or 4) // 2))

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    resolved = get_device(device)
    if resolved == "mps" and hasattr(torch.backends, "mps"):
        torch.backends.mps.allow_tf32 = True  # type: ignore[attr-defined]

    _configured = True
    return resolved


def device_info(device: str | None = None) -> dict:
    resolved = configure_torch(device)
    return {
        "device": resolved,
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "cpu_count": os.cpu_count(),
    }
