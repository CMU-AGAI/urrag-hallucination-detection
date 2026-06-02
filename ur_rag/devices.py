from __future__ import annotations

import torch
import logging
logger = logging.getLogger(__name__)


def get_default_device() -> torch.device:
    """Return a good default device for running models.

    Preference order:
    - CUDA GPU if available
    - Apple MPS if available
    - CPU otherwise
    """
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    # Apple MPS (Apple Silicon)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_default_dtype() -> torch.dtype:
    """Return a default dtype depending on device.

    On GPU/MPS we use float16 for efficiency; on CPU we use float32.
    """
    device = get_default_device()
    if device.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32
