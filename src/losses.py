"""Classification losses: focal loss (Lin et al., 2017) with optional per-class alpha weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def focal_terms(logits: torch.Tensor, labels: torch.Tensor, gamma: float) -> torch.Tensor:
    """Per-image focal loss without alpha: -(1 - p_y)^gamma * log(p_y), computed in float32.

    gamma = 0 gives the per-image cross-entropy exactly.
    """
    log_p = F.log_softmax(logits.float(), dim=-1).gather(1, labels.long()[:, None]).squeeze(1)
    ce = -log_p
    if gamma == 0:
        return ce
    return (1.0 - log_p.exp()).clamp_min(0.0).pow(gamma) * ce


class FocalLoss(nn.Module):
    """Focal loss averaged like ``nn.CrossEntropyLoss(weight=alpha)``: sum(a_y * FL) / sum(a_y).

    With gamma = 0 it equals (weighted) cross-entropy, so CE, weighted CE and focal loss form one
    ablation. ``alpha`` is a per-class weight tensor (e.g. inverse square-root frequency) or None.
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = float(gamma)
        self.register_buffer("alpha", None if alpha is None else alpha.float())

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        terms = focal_terms(logits, labels, self.gamma)
        if self.alpha is None:
            return terms.mean()
        w = self.alpha.to(terms.device)[labels]
        return (w * terms).sum() / w.sum().clamp_min(1e-12)
