
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(
    seed: int,
    deterministic: bool = False,
) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    if seed < 0:
        raise ValueError("seed must be nonnegative.")

    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a boolean.")

    random.seed(seed)
    np.random.seed(seed % (2**32))

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
