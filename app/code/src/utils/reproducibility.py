"""Reproducibility utilities shared by training and inference."""

from __future__ import annotations

import os
import random

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch is optional for lightweight checks
    torch = None


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch when available."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
        if getattr(torch.backends, "cudnn", None) is not None:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def worker_init_fn(worker_id: int) -> None:
    """Deterministically initialize a DataLoader worker."""
    base_seed = int(os.environ.get("PYTHONHASHSEED", "0"))
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)
