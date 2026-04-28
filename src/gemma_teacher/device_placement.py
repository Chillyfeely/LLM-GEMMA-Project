"""Selects Gemma-safe ``device_map`` values to avoid meta-device inconsistencies under accelerate."""

from __future__ import annotations

import os


def resolve_gemma_causal_lm_device_map() -> str | dict[str, str]:
    """
    Chooses a single-placement device map unless ``GEMMA_FORCE_DEVICE=auto``.

    Automatic ``device_map="auto"`` can offload layers to disk and leave buffers on PyTorch's
    ``meta`` device, which breaks Gemma 4 multimodal ``torch.where`` paths on some setups.

    Environment:

    - ``GEMMA_FORCE_DEVICE``: ``cpu`` forces CPU RAM; ``cuda`` or ``cuda:0`` prefers the first
      GPU when available; ``auto`` restores Hugging Face automatic sharding/offload behaviour.
      When unset: use ``cuda:0`` if CUDA is available, otherwise ``{\"\": \"cpu\"}``.
    """

    import torch

    raw_override = os.environ.get("GEMMA_FORCE_DEVICE", "")
    lowered_override = raw_override.strip().lower()
    if lowered_override == "auto":
        return "auto"
    if lowered_override in ("cpu",):
        return {"": "cpu"}
    if lowered_override in ("cuda", "cuda:0", "gpu"):
        if torch.cuda.is_available():
            return "cuda:0"
        raise RuntimeError(
            "GEMMA_FORCE_DEVICE asks for CUDA, but CUDA is not available."
        )
    if lowered_override:
        raise ValueError(
            "GEMMA_FORCE_DEVICE must be one of cpu, cuda, cuda:0, gpu, auto, or empty."
        )
    if torch.cuda.is_available():
        return "cuda:0"
    return {"": "cpu"}
