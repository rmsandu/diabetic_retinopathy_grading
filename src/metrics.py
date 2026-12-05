"""Cohort-level DR grading metrics and percentile-bootstrap confidence intervals.

The scalar metrics are computed from a confusion matrix and rank statistics instead of the
sklearn scorers so that thousands of bootstrap resamples of a ~14k-image cohort stay fast.
``tests/test_metrics.py`` checks every one of them against sklearn.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from src.calibration import compute_ece
from src.constants import REFERABLE_DR_THRESHOLD

N_CLASSES = 5
DEFAULT_N_BOOTSTRAP = 2000
DEFAULT_CI_LEVEL = 0.95
DEFAULT_BOOTSTRAP_SEED = 42


def confusion_counts(
    labels: np.ndarray, preds: np.ndarray, n_classes: int = N_CLASSES
) -> np.ndarray:
    """Confusion matrix (rows = true, cols = predicted) via a single bincount."""
    idx = np.asarray(labels, dtype=np.int64) * n_classes + np.asarray(preds, dtype=np.int64)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def kappa_from_confusion(cm: np.ndarray, weights: str | None = None) -> float:
    """Cohen's kappa (unweighted, or ``weights='quadratic'``); NaN when undefined."""
    cm = cm.astype(np.float64)
    n = cm.sum()
    k = cm.shape[0]
    if n == 0:
        return float("nan")
    if weights == "quadratic":
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        w = (i - j) ** 2 / (k - 1) ** 2
    elif weights is None:
        w = 1.0 - np.eye(k)
    else:
        raise ValueError(f"unsupported weights: {weights}")
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    denom = float(np.sum(w * expected))
    if denom == 0.0:
        return float("nan")
    return float(1.0 - np.sum(w * cm) / denom)


def macro_f1_from_confusion(cm: np.ndarray) -> float:
    """Macro F1 over classes present in labels or predictions (sklearn's default)."""
    tp = np.diag(cm).astype(np.float64)
    support_or_pred = cm.sum(axis=1) + cm.sum(axis=0)
    present = support_or_pred > 0
    if not present.any():
        return float("nan")
    f1 = np.divide(2 * tp, support_or_pred, out=np.zeros_like(tp), where=support_or_pred > 0)
    return float(f1[present].mean())


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties get half credit); NaN if one class only."""
    y = np.asarray(y_true).astype(bool)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def scalar_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    referable_threshold: int = REFERABLE_DR_THRESHOLD,
) -> dict[str, float]:
    """All scalar cohort metrics from integer labels and (calibrated) class probabilities.

    Undefined values (e.g. sensitivity with no referable cases, AUROC with a missing class)
    are NaN rather than 0, so they are skipped, not counted, in bootstrap resamples.
    """
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = probs.shape[1]
    preds = np.argmax(probs, axis=1)
    cm = confusion_counts(labels, preds, n_classes)

    ref_true = labels >= referable_threshold
    ref_pred = preds >= referable_threshold
    tp = int(np.sum(ref_true & ref_pred))
    fn = int(np.sum(ref_true & ~ref_pred))
    tn = int(np.sum(~ref_true & ~ref_pred))
    fp = int(np.sum(~ref_true & ref_pred))

    per_class_auc = [binary_auroc(labels == c, probs[:, c]) for c in range(n_classes)]
    # Matches sklearn's multi_class="ovr", average="macro": undefined if any class is absent.
    macro_auroc = float("nan") if np.isnan(per_class_auc).any() else float(np.mean(per_class_auc))

    support = cm.sum(axis=1)
    present = support > 0
    # Mean recall over grades present in the labels (sklearn's balanced_accuracy_score).
    balanced_accuracy = (
        float(np.mean(np.diag(cm)[present] / support[present])) if present.any() else float("nan")
    )

    return {
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1_from_confusion(cm),
        "macro_auroc": macro_auroc,
        "cohen_kappa": kappa_from_confusion(cm),
        "qwk": kappa_from_confusion(cm, weights="quadratic"),
        "referable_dr_sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "referable_dr_specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "referable_dr_auroc": binary_auroc(ref_true, probs[:, referable_threshold:].sum(axis=1)),
        "ece": compute_ece(probs, labels),
    }


def bootstrap_ci(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    referable_threshold: int = REFERABLE_DR_THRESHOLD,
    groups: np.ndarray | None = None,
) -> dict:
    """Percentile-bootstrap CIs for every metric in :func:`scalar_metrics`.

    Without ``groups`` images are resampled with replacement; correlated images (both eyes of a
    patient) are then treated as independent and intervals are somewhat optimistic. With
    ``groups`` (one patient/group ID per image) whole groups are resampled with replacement
    (cluster bootstrap), which keeps that correlation. Resamples where a metric is undefined are
    dropped for that metric; ``n_valid`` reports how many remained.
    """
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(labels)
    if n == 0:
        raise ValueError("cannot bootstrap an empty cohort")

    members: list[np.ndarray] | None = None
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (n,):
            raise ValueError(
                f"groups must have one entry per image ({n}), got shape {groups.shape}"
            )
        _, inverse = np.unique(groups, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        members = np.split(order, np.cumsum(np.bincount(inverse))[:-1])

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n_bootstrap):
        if members is None:
            idx = rng.integers(0, n, size=n)
        else:
            picked = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[g] for g in picked])
        for key, value in scalar_metrics(labels[idx], probs[idx], referable_threshold).items():
            samples.setdefault(key, []).append(value)

    alpha = 1.0 - ci_level
    intervals: dict[str, dict[str, float | int]] = {}
    for key, values in samples.items():
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            low = high = float("nan")
        else:
            low, high = np.quantile(arr, [alpha / 2, 1 - alpha / 2])
        intervals[key] = {"low": float(low), "high": float(high), "n_valid": int(arr.size)}

    return {
        "method": "percentile_bootstrap",
        "unit": "image" if members is None else "group",
        "n_units": n if members is None else len(members),
        "n_bootstrap": n_bootstrap,
        "ci_level": ci_level,
        "seed": seed,
        "metrics": intervals,
    }
