"""Tests for focal loss and the training-side loss tracking that uses it."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from scripts.train_swin import LossTracker
from src.losses import FocalLoss, focal_terms

WEIGHTS = torch.tensor([0.24, 0.96, 0.53, 1.92, 1.36])


def _batch(n: int = 64, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 5, generator=gen) * 3, torch.randint(0, 5, (n,), generator=gen)


def test_gamma_zero_equals_cross_entropy_and_weighted_cross_entropy() -> None:
    logits, labels = _batch()
    assert FocalLoss(0.0)(logits, labels) == pytest.approx(
        float(nn.CrossEntropyLoss()(logits, labels))
    )
    weighted = nn.CrossEntropyLoss(weight=WEIGHTS)(logits, labels)
    assert FocalLoss(0.0, alpha=WEIGHTS)(logits, labels) == pytest.approx(float(weighted), rel=1e-6)


def test_focal_terms_never_exceed_cross_entropy_and_match_formula() -> None:
    logits, labels = _batch()
    ce = focal_terms(logits, labels, 0.0)
    fl = focal_terms(logits, labels, 2.0)
    assert torch.all(fl <= ce + 1e-7)
    p = torch.softmax(logits, dim=-1)[torch.arange(len(labels)), labels]
    assert torch.allclose(fl, (1 - p) ** 2 * -torch.log(p), atol=1e-5)


def test_focal_loss_down_weights_easy_examples() -> None:
    # Two images of grade 0: one easy (p = 0.95), one hard (p = 0.3).
    def logits_for(p_true: float) -> torch.Tensor:
        rest = (1 - p_true) / 4
        return torch.log(torch.tensor([[p_true, rest, rest, rest, rest]]))

    labels = torch.tensor([0])
    easy_ratio = FocalLoss(2.0)(logits_for(0.95), labels) / nn.CrossEntropyLoss()(
        logits_for(0.95), labels
    )
    hard_ratio = FocalLoss(2.0)(logits_for(0.3), labels) / nn.CrossEntropyLoss()(
        logits_for(0.3), labels
    )
    assert float(easy_ratio) == pytest.approx(0.05**2, rel=1e-3)
    assert float(hard_ratio) == pytest.approx(0.7**2, rel=1e-3)


def test_focal_loss_is_finite_for_extreme_logits_and_bf16() -> None:
    logits = torch.tensor(
        [[80.0, -80.0, 0.0, 0.0, 0.0], [-80.0, 80.0, 0.0, 0.0, 0.0]], requires_grad=True
    )
    labels = torch.tensor([0, 0])  # one perfectly right, one perfectly wrong
    loss = FocalLoss(2.0, alpha=WEIGHTS)(logits.to(torch.bfloat16), labels)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_focal_loss_rejects_negative_gamma() -> None:
    with pytest.raises(ValueError):
        FocalLoss(-1.0)


def test_loss_tracker_objective_matches_focal_loss_across_batches() -> None:
    logits, labels = _batch(37, seed=3)
    tracker = LossTracker(WEIGHTS, gamma=2.0)
    for chunk in (slice(0, 16), slice(16, 32), slice(32, 37)):
        tracker.update(logits[chunk], labels[chunk])
    assert not tracker.is_plain
    assert tracker.objective == pytest.approx(
        float(FocalLoss(2.0, alpha=WEIGHTS)(logits, labels)), rel=1e-5
    )
    assert tracker.ce == pytest.approx(float(nn.CrossEntropyLoss()(logits, labels)), rel=1e-6)

    focal_only = LossTracker(None, gamma=2.0)
    focal_only.update(logits, labels)
    assert focal_only.objective == pytest.approx(float(FocalLoss(2.0)(logits, labels)), rel=1e-5)
    assert LossTracker().is_plain
