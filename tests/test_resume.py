"""Resumable training state: an interrupted-then-resumed run must match an uninterrupted one."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import get_cosine_schedule_with_warmup

from src import resume

CONFIG = {k: None for k in resume.LOCKED_ARGS} | {"epochs": 4, "lr": 1e-2, "seed": 0}


def _setup(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.Dropout(0.3), nn.ReLU(), nn.Linear(16, 5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, 2, 4 * 4)
    g = torch.Generator().manual_seed(123)
    data = TensorDataset(torch.randn(64, 8, generator=g), torch.randint(0, 5, (64,), generator=g))
    loader = DataLoader(data, batch_size=16, shuffle=True)
    return model, optimizer, scheduler, loader


def _train_epoch(model, optimizer, scheduler, loader) -> None:
    model.train()
    for x, y in loader:
        # NumPy and Python RNG feed augmentation in real runs; consume them here too.
        x = x + float(np.random.rand()) * 1e-3 + random.random() * 1e-3
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)


def test_resumed_run_matches_uninterrupted_run(tmp_path: Path) -> None:
    model, optimizer, scheduler, loader = _setup(seed=0)
    for _ in range(4):
        _train_epoch(model, optimizer, scheduler, loader)
    expected = {k: v.clone() for k, v in model.state_dict().items()}

    model, optimizer, scheduler, loader = _setup(seed=0)
    for _ in range(2):
        _train_epoch(model, optimizer, scheduler, loader)
    resume.save_state(
        tmp_path,
        {
            "epoch": 2,
            "config": CONFIG,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": resume.capture_rng_state(),
        },
    )
    assert not list(tmp_path.glob("*.tmp"))

    # New process: different seeds and fresh objects, then restore everything from disk.
    model, optimizer, scheduler, loader = _setup(seed=99)
    state = resume.load_state(tmp_path, CONFIG)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    resume.restore_rng_state(state["rng"])
    for _ in range(2):
        _train_epoch(model, optimizer, scheduler, loader)

    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k]), k
    assert scheduler.last_epoch == 16


def test_load_state_rejects_changed_trajectory_args(tmp_path: Path) -> None:
    resume.save_state(tmp_path, {"config": CONFIG | {"num_workers": 4}})
    # Arguments outside the locked set (workers, W&B, patience) may change.
    resume.load_state(tmp_path, CONFIG | {"num_workers": 12})
    with pytest.raises(ValueError, match="--lr saved=0.01 now=0.001"):
        resume.load_state(tmp_path, CONFIG | {"lr": 1e-3})


def test_load_state_without_file_explains(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        resume.load_state(tmp_path, CONFIG)
    resume.clear_state(tmp_path)  # no file: no error
