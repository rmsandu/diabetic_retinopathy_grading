"""Post-hoc temperature scaling calibration and uncertainty quantification utilities."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.constants import DEFAULT_UNCERTAINTY_MARGIN, DEFAULT_UNCERTAINTY_MAX_PROB


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax probabilities with temperature scaling."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    logits_arr = np.asarray(logits, dtype=np.float64)
    scaled = logits_arr / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def negative_log_likelihood(
    logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0
) -> float:
    """Compute mean negative log-likelihood (cross-entropy) for logits and integer labels."""
    probs = softmax_np(logits, temperature=temperature)
    labels_arr = np.asarray(labels, dtype=np.int64)
    eps = 1e-12
    chosen = np.clip(probs[np.arange(len(labels_arr)), labels_arr], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(labels_arr)
    if n_samples == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    nll_before = negative_log_likelihood(logits_arr, labels_arr, temperature=1.0)
    ece_before = compute_ece(softmax_np(logits_arr, temperature=1.0), labels_arr)

    res = minimize_scalar(
        lambda log_t: negative_log_likelihood(
            logits_arr, labels_arr, temperature=float(np.exp(log_t))
        ),
        bounds=(np.log(0.05), np.log(10.0)),
        method="bounded",
    )
    temperature = float(np.exp(res.x))
    calibrated_probs = softmax_np(logits_arr, temperature=temperature)
    nll_after = negative_log_likelihood(logits_arr, labels_arr, temperature=temperature)
    ece_after = compute_ece(calibrated_probs, labels_arr)

    return {
        "temperature": temperature,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
    }


def normalized_entropy(probs: np.ndarray) -> float:
    """Compute normalized Shannon entropy in [0.0, 1.0] for a 1D probability vector."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    n_classes = probs_arr.shape[-1]
    if n_classes <= 1:
        return 0.0
    clipped = np.clip(probs_arr, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    return float(entropy / np.log(n_classes))


def assess_uncertainty(
    probs: np.ndarray,
    max_prob_threshold: float = DEFAULT_UNCERTAINTY_MAX_PROB,
    margin_threshold: float = DEFAULT_UNCERTAINTY_MARGIN,
) -> tuple[bool, str | None]:
    """Flag low-confidence or borderline predictions for human-in-the-loop review."""
    probs_arr = np.sort(np.asarray(probs, dtype=np.float64))[::-1]
    top1 = float(probs_arr[0])
    top2 = float(probs_arr[1]) if len(probs_arr) > 1 else 0.0
    margin = top1 - top2

    reasons: list[str] = []
    if top1 < max_prob_threshold:
        reasons.append(f"top-1 confidence {top1:.1%} < {max_prob_threshold:.0%}")
    if margin < margin_threshold:
        reasons.append(f"top-2 margin {margin:.1%} < {margin_threshold:.0%}")

    if reasons:
        return True, "Borderline / uncertain prediction (" + "; ".join(reasons) + ")."
    return False, None
