"""Patch transformers for coqui-tts when isin_mps_friendly was removed."""

from __future__ import annotations

import torch


def apply_transformers_compat() -> None:
    import transformers.pytorch_utils as pytorch_utils

    if hasattr(pytorch_utils, "isin_mps_friendly"):
        return

    pytorch_utils.isin_mps_friendly = torch.isin
