"""Training checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch


def _capture_rng_state():
    """Capture random generator states for a closer resume."""
    checkpoint = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return checkpoint


def _restore_rng_state(checkpoint):
    """Restore random generator states saved in a checkpoint."""
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])


def save_checkpoint(
    path,
    model,
    optimizer,
    completed_epoch,
    best_val_f1,
    extra=None,
):
    """Save all training states needed to resume from the next epoch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "completed_epoch": completed_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_f1": best_val_f1,
        "extra": extra or {},
    }
    checkpoint.update(_capture_rng_state())

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path, model, optimizer=None, device="cpu", restore_rng=True):
    """Load a checkpoint into model and optimizer, then return resume metadata."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if restore_rng:
        _restore_rng_state(checkpoint)

    return {
        "completed_epoch": checkpoint.get("completed_epoch", 0),
        "best_val_f1": checkpoint.get("best_val_f1", 0.0),
        "extra": checkpoint.get("extra", {}),
    }
