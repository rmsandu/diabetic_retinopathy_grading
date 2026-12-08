"""Post-hoc decision rules for a trained grader: per-grade logit offsets and ordinal thresholds.

All rules are fitted on validation predictions only and change which grade is reported, not the model.

- ``logit_adjustment_offsets``: subtract tau * log(train prior) from the log-probabilities
  (Menon et al., 2021); tau = 1 is the Bayes rule for balanced accuracy if the model is calibrated.
- ``fit_offsets``: per-grade offsets found by coordinate ascent on a validation metric.
- ``fit_ordinal_thresholds``: thresholds on the expected grade sum_k k * p_k, the usual way to
  optimise QWK for an ordinal scale.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.constants import REFERABLE_DR_THRESHOLD
from src.metrics import N_CLASSES, confusion_counts, kappa_from_confusion, macro_f1_from_confusion

Objective = Callable[[np.ndarray, np.ndarray], float]
DEFAULT_OFFSET_GRID = np.round(np.arange(-3.0, 3.0001, 0.05), 2)


def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def predict_with_offsets(logits: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """argmax_k (log p_k + offset_k); zero offsets give the plain argmax."""
    return np.argmax(log_softmax_np(np.asarray(logits, dtype=np.float64)) + offsets, axis=1)


def logit_adjustment_offsets(class_counts: np.ndarray, tau: float = 1.0) -> np.ndarray:
    prior = np.asarray(class_counts, dtype=np.float64)
    prior = prior / prior.sum()
    offsets = -tau * np.log(prior)
    return offsets - offsets[0]


def pred_metrics(labels: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    """Metrics that depend only on the reported grade (no probabilities)."""
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    cm = confusion_counts(labels, preds, N_CLASSES)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.full(N_CLASSES, np.nan), where=support > 0)
    ref_true = labels >= REFERABLE_DR_THRESHOLD
    ref_pred = preds >= REFERABLE_DR_THRESHOLD
    n_pos, n_neg = int(ref_true.sum()), int((~ref_true).sum())
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": macro_f1_from_confusion(cm),
        "cohen_kappa": kappa_from_confusion(cm),
        "qwk": kappa_from_confusion(cm, weights="quadratic"),
        "referable_dr_sensitivity": float((ref_true & ref_pred).sum() / n_pos) if n_pos else np.nan,
        "referable_dr_specificity": float((~ref_true & ~ref_pred).sum() / n_neg)
        if n_neg
        else np.nan,
        **{f"recall_{k}": float(recall[k]) for k in range(N_CLASSES)},
    }


def objective(name: str) -> Objective:
    """Validation metric to maximise: any key of :func:`pred_metrics`."""

    def score(labels: np.ndarray, preds: np.ndarray) -> float:
        return pred_metrics(labels, preds)[name]

    return score


def fit_offsets(
    logits: np.ndarray,
    labels: np.ndarray,
    metric: Objective,
    grid: np.ndarray = DEFAULT_OFFSET_GRID,
    n_rounds: int = 3,
) -> np.ndarray:
    """Per-grade offsets (grade 0 fixed at 0) maximising ``metric`` by coordinate ascent.

    Ties keep the current value, so the result never scores below zero offsets on the data it
    was fitted on.
    """
    log_p = log_softmax_np(np.asarray(logits, dtype=np.float64))
    offsets = np.zeros(log_p.shape[1])
    best = metric(labels, np.argmax(log_p, axis=1))
    for _ in range(n_rounds):
        improved = False
        for k in range(1, log_p.shape[1]):
            for value in grid:
                trial = offsets.copy()
                trial[k] = value
                score = metric(labels, np.argmax(log_p + trial, axis=1))
                if score > best + 1e-12:
                    best, offsets, improved = score, trial, True
        if not improved:
            break
    return offsets


def expected_grade(logits: np.ndarray) -> np.ndarray:
    probs = np.exp(log_softmax_np(np.asarray(logits, dtype=np.float64)))
    return probs @ np.arange(probs.shape[1])


def predict_ordinal(score: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Grade = number of (sorted) thresholds the score reaches."""
    return np.searchsorted(np.asarray(thresholds), score, side="right")


def fit_ordinal_thresholds(
    score: np.ndarray,
    labels: np.ndarray,
    metric: Objective,
    n_rounds: int = 3,
    step: float = 0.01,
) -> np.ndarray:
    """Thresholds t1 < t2 < t3 < t4 on ``score`` maximising ``metric`` by coordinate ascent."""
    thresholds = np.arange(0.5, N_CLASSES - 1, 1.0)
    best = metric(labels, predict_ordinal(score, thresholds))
    for _ in range(n_rounds):
        improved = False
        for k in range(len(thresholds)):
            low = thresholds[k - 1] + step if k > 0 else 0.0
            high = thresholds[k + 1] - step if k + 1 < len(thresholds) else N_CLASSES - 1.0
            for value in np.arange(low, high + 1e-9, step):
                trial = thresholds.copy()
                trial[k] = value
                s = metric(labels, predict_ordinal(score, trial))
                if s > best + 1e-12:
                    best, thresholds, improved = s, trial, True
        if not improved:
            break
    return thresholds
