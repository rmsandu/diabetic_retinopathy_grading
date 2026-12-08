"""Per-epoch training state so an interrupted run can continue where it stopped.

The best checkpoint (``model.safetensors``) holds only weights. Continuing a run also needs the
AdamW moments, the learning-rate schedule position, the selection/early-stopping counters and the
random-number state: the DataLoader draws its shuffle order and its workers' augmentation seeds
from the torch CPU generator when each epoch starts, so restoring the generator at the epoch
boundary replays the same data order and augmentations as an uninterrupted run (up to GPU kernel
non-determinism).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATE_FILENAME = "resume_state.pt"
STATE_VERSION = 1

# Arguments that fix the optimisation trajectory: a resumed run must use the same values.
LOCKED_ARGS = (
    "backbone",
    "epochs",
    "batch_size",
    "grad_accum",
    "lr",
    "weight_decay",
    "warmup_ratio",
    "max_grad_norm",
    "class_weights",
    "loss",
    "focal_gamma",
    "augment",
    "split_manifest",
    "id_registry",
    "eam_root",
    "eam_dir",
    "image_size",
    "max_train_samples",
    "seed",
    "select_metric",
)


def capture_rng_state() -> dict[str, Any]:
    """Python, NumPy, torch CPU and CUDA generator states, as tensors and plain types only."""
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (
            np_name,
            torch.from_numpy(np_keys.astype(np.int64)),
            int(np_pos),
            int(np_has_gauss),
            float(np_cached),
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np_name, np_keys, np_pos, np_has_gauss, np_cached = state["numpy"]
    np.random.set_state(
        (np_name, np_keys.numpy().astype(np.uint32), np_pos, np_has_gauss, np_cached)
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def locked_config(config: dict[str, Any]) -> dict[str, Any]:
    return {k: config.get(k) for k in LOCKED_ARGS}


def save_state(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the state atomically: a crash while saving leaves the previous epoch's file intact."""
    path = output_dir / STATE_FILENAME
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"version": STATE_VERSION, **payload}, tmp)
    os.replace(tmp, path)
    return path


def load_state(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Load the saved state and check the run's trajectory-defining arguments are unchanged."""
    path = output_dir / STATE_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"No {STATE_FILENAME} in {output_dir}: nothing to resume (the run finished, or it was "
            "started before resumable checkpoints existed)."
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"{path} has state version {state.get('version')}, need {STATE_VERSION}")
    saved, now = locked_config(state["config"]), locked_config(config)
    diffs = {k: (saved[k], now[k]) for k in LOCKED_ARGS if saved[k] != now[k]}
    if diffs:
        detail = ", ".join(
            f"--{k.replace('_', '-')} saved={a!r} now={b!r}" for k, (a, b) in diffs.items()
        )
        raise ValueError(
            f"Cannot resume {output_dir}: arguments differ from the saved run: {detail}"
        )
    return state


def clear_state(output_dir: Path) -> None:
    (output_dir / STATE_FILENAME).unlink(missing_ok=True)
