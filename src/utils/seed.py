"""Deterministic seeding across Python, NumPy, and PyTorch."""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int, *, cuda: bool = True) -> None:
    """Seed all RNGs for reproducibility.

    Args:
        seed: Non-negative integer seed.
        cuda: Also seed CUDA generators (all visible devices).
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Keep cuDNN deterministic where possible without killing throughput.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
