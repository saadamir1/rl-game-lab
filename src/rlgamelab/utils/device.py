"""Device selection: auto | cpu | cuda. Never hard-code a device."""

from __future__ import annotations

import logging
from typing import Literal

DeviceChoice = Literal["auto", "cpu", "cuda"]

logger = logging.getLogger(__name__)


def resolve_device(preference: DeviceChoice = "auto") -> str:
    """
    Return a torch device string ('cpu' or 'cuda').

    - auto: use CUDA only if available
    - cpu / cuda: honor override; fall back to cpu if cuda requested but missing
    """
    preference = (preference or "auto").lower()  # type: ignore[assignment]
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be auto|cpu|cuda, got {preference!r}")

    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        logger.warning("PyTorch not installed; using cpu")
        return "cpu"

    if preference == "cpu":
        device = "cpu"
    elif preference == "cuda":
        if not cuda_ok:
            logger.warning("CUDA requested but unavailable; falling back to cpu")
            device = "cpu"
        else:
            device = "cuda"
    else:  # auto
        device = "cuda" if cuda_ok else "cpu"

    if device == "cuda":
        try:
            import torch

            name = torch.cuda.get_device_name(0)
            logger.info("Using device=cuda (%s)", name)
        except Exception:
            logger.info("Using device=cuda")
    else:
        logger.info("Using device=cpu")

    return device
