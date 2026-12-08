"""CPU-only tests for the fast cohort metrics and percentile-bootstrap confidence intervals."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)

from scripts.evaluate_model import compute_cohort_metrics, format_with_ci
from src.calibration import compute_ece, softmax_np
from src.metrics import (
    binary_auroc,
    bootstrap_ci,
    confusion_counts,
    kappa_from_confusion,
    scalar_metrics,
)


def _synthetic_cohort(n: int, seed: int = 0, signal: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Imbalanced 5-grade labels with logits that are informative but noisy."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(5, size=n, p=[0.5, 0.1, 0.2, 0.1, 0.1])
    logits = rng.normal(0.0, 1.0, size=(n, 5))
    logits[np.arange(n), labels] += signal
    return labels, logits


def _sklearn_reference(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    ref_true = labels >= 2
    ref_pred = preds >= 2
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "macro_auroc": roc_auc_score(labels, probs, multi_class="ovr", average="macro"),
        "cohen_kappa": cohen_kappa_score(labels, preds),
        "qwk": cohen_kappa_score(labels, preds, weights="quadratic"),
        "referable_dr_sensitivity": np.sum(ref_true & ref_pred) / np.sum(ref_true),
        "referable_dr_specificity": np.sum(~ref_true & ~ref_pred) / np.sum(~ref_true),
        "referable_dr_auroc": roc_auc_score(ref_true, probs[:, 2:].sum(axis=1)),
        "ece": compute_ece(probs, labels),
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scalar_metrics_match_sklearn(seed: int) -> None:
    labels, logits = _synthetic_cohort(400, seed=seed)
    probs = softmax_np(logits)
    ours = scalar_metrics(labels, probs)
    ref = _sklearn_reference(labels, probs)
    assert ours.keys() == ref.keys()
    for key, expected in ref.items():
        assert ours[key] == pytest.approx(expected, abs=1e-10), key


def test_macro_f1_ignores_classes_absent_from_labels_and_preds() -> None:
    labels = np.array([0, 0, 2, 2, 4])
    preds = np.array([0, 2, 2, 2, 0])
    probs = np.eye(5)[preds]
    expected = f1_score(labels, preds, average="macro", zero_division=0)
    assert scalar_metrics(labels, probs)["macro_f1"] == pytest.approx(expected)


def test_binary_auroc_handles_ties_like_sklearn() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    scores = np.array([0.1, 0.5, 0.5, 0.9, 0.3, 0.3, 0.7, 0.7])
    assert binary_auroc(y, scores) == pytest.approx(roc_auc_score(y, scores))


def test_undefined_metrics_are_nan_not_zero() -> None:
    # Only grade 0 present: no referable cases, one class for every AUROC, kappa undefined.
    labels = np.zeros(10, dtype=int)
    probs = np.tile([0.9, 0.025, 0.025, 0.025, 0.025], (10, 1))
    out = scalar_metrics(labels, probs)
    assert math.isnan(out["referable_dr_sensitivity"])
    assert math.isnan(out["referable_dr_auroc"])
    assert math.isnan(out["macro_auroc"])
    assert math.isnan(out["qwk"])
    assert out["referable_dr_specificity"] == 1.0
    assert out["accuracy"] == 1.0


def _qwk_textbook(y: np.ndarray, p: np.ndarray, k: int = 5) -> float:
    """Kaggle DR-competition QWK written out with explicit loops, independent of sklearn."""
    observed = np.zeros((k, k))
    for a, b in zip(y, p, strict=True):
        observed[a, b] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    return float(1 - (w * observed).sum() / (w * expected).sum())


def test_qwk_matches_textbook_definition_and_known_values() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(20, 2000))
        y = rng.integers(0, 5, n)
        p = np.clip(y + rng.integers(-2, 3, n) * (rng.random(n) < 0.4), 0, 4)
        ours = kappa_from_confusion(confusion_counts(y, p), weights="quadratic")
        assert ours == pytest.approx(_qwk_textbook(y, p), abs=1e-12)

    y = np.repeat(np.arange(5), 100)
    qwk = lambda p: kappa_from_confusion(confusion_counts(y, p), weights="quadratic")
    assert qwk(y) == pytest.approx(1.0)
    assert qwk(4 - y) == pytest.approx(-1.0)
    # Ordinal: one grade-0 image called grade 4 costs more than one called grade 1.
    assert qwk(np.r_[[4], y[1:]]) < qwk(np.r_[[1], y[1:]]) < 1.0


def test_qwk_keeps_grade_spacing_when_a_grade_is_missing() -> None:
    # Grade 1 absent from both: sklearn without labels= would treat 0 -> 2 as one step.
    y = np.array([0, 0, 2, 2, 3, 4])
    p = np.array([0, 2, 2, 3, 3, 4])
    ours = kappa_from_confusion(confusion_counts(y, p), weights="quadratic")
    assert ours == pytest.approx(_qwk_textbook(y, p))
    assert ours == pytest.approx(
        cohen_kappa_score(y, p, weights="quadratic", labels=list(range(5)))
    )
    assert ours != pytest.approx(cohen_kappa_score(y, p, weights="quadratic"))


def test_kappa_is_zero_for_constant_predictions() -> None:
    cm = confusion_counts(np.array([0, 1, 2, 3, 4, 0]), np.zeros(6, dtype=int))
    assert kappa_from_confusion(cm, weights="quadratic") == pytest.approx(0.0)


def test_bootstrap_ci_brackets_point_estimate() -> None:
    labels, logits = _synthetic_cohort(500, seed=3)
    probs = softmax_np(logits)
    point = scalar_metrics(labels, probs)
    ci = bootstrap_ci(labels, probs, n_bootstrap=300, seed=0)

    assert ci["method"] == "percentile_bootstrap"
    assert ci["n_bootstrap"] == 300
    assert ci["metrics"].keys() == point.keys()
    for key, bounds in ci["metrics"].items():
        assert bounds["n_valid"] == 300, key
        assert bounds["low"] <= point[key] <= bounds["high"], key
        assert bounds["low"] < bounds["high"], key


def test_bootstrap_ci_is_reproducible_with_seed() -> None:
    labels, logits = _synthetic_cohort(200, seed=4)
    probs = softmax_np(logits)
    a = bootstrap_ci(labels, probs, n_bootstrap=100, seed=7)
    b = bootstrap_ci(labels, probs, n_bootstrap=100, seed=7)
    c = bootstrap_ci(labels, probs, n_bootstrap=100, seed=8)
    assert a == b
    assert a["metrics"]["qwk"] != c["metrics"]["qwk"]


def test_bootstrap_accuracy_ci_matches_normal_approximation() -> None:
    # Accuracy is a binomial proportion, so the 95% CI should be close to p +/- 1.96*SE.
    n = 2000
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 5, size=n)
    preds = np.where(rng.random(n) < 0.7, labels, (labels + 1) % 5)
    probs = np.eye(5)[preds] * 0.6 + 0.08
    p = float(np.mean(preds == labels))
    half_width = 1.96 * math.sqrt(p * (1 - p) / n)

    bounds = bootstrap_ci(labels, probs, n_bootstrap=1000, seed=1)["metrics"]["accuracy"]
    assert bounds["low"] == pytest.approx(p - half_width, abs=0.005)
    assert bounds["high"] == pytest.approx(p + half_width, abs=0.005)


def test_bootstrap_ci_narrows_with_more_samples() -> None:
    def qwk_width(n: int) -> float:
        labels, logits = _synthetic_cohort(n, seed=6)
        bounds = bootstrap_ci(labels, softmax_np(logits), n_bootstrap=200, seed=0)
        return bounds["metrics"]["qwk"]["high"] - bounds["metrics"]["qwk"]["low"]

    assert qwk_width(2000) < qwk_width(100)


def test_bootstrap_ci_skips_undefined_resamples() -> None:
    # 1 referable case in 60: many resamples miss it, so sensitivity is NaN there and dropped.
    labels = np.zeros(60, dtype=int)
    labels[0] = 3
    probs = np.tile([0.6, 0.1, 0.1, 0.1, 0.1], (60, 1))
    probs[0] = [0.1, 0.1, 0.1, 0.6, 0.1]
    ci = bootstrap_ci(labels, probs, n_bootstrap=200, seed=0)["metrics"]

    assert 0 < ci["referable_dr_sensitivity"]["n_valid"] < 200
    assert ci["referable_dr_sensitivity"]["low"] == ci["referable_dr_sensitivity"]["high"] == 1.0
    assert ci["macro_auroc"]["n_valid"] == 0  # grades 1, 2, 4 never occur
    assert math.isnan(ci["macro_auroc"]["low"])
    assert ci["accuracy"]["n_valid"] == 200


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_bootstrap": 0}, "n_bootstrap"),
        ({"ci_level": 1.0}, "ci_level"),
        ({"ci_level": 0.0}, "ci_level"),
    ],
)
def test_bootstrap_ci_rejects_bad_arguments(kwargs: dict, message: str) -> None:
    labels, logits = _synthetic_cohort(20)
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(labels, softmax_np(logits), **kwargs)


def test_bootstrap_ci_rejects_empty_cohort() -> None:
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci(np.array([], dtype=int), np.zeros((0, 5)), n_bootstrap=10)


def test_compute_cohort_metrics_reports_cis_and_stays_json_serializable() -> None:
    labels, logits = _synthetic_cohort(300, seed=9)
    paths = [f"img_{i}.png" for i in range(len(labels))]
    metrics = compute_cohort_metrics(logits, labels, paths, temperature=1.5, n_bootstrap=150)

    ref = _sklearn_reference(labels, softmax_np(logits, temperature=1.5))
    assert metrics["qwk"] == pytest.approx(ref["qwk"])
    assert metrics["ece_after"] == pytest.approx(ref["ece"])
    assert "ece" not in metrics

    ci = metrics["confidence_intervals"]
    assert ci["n_bootstrap"] == 150
    assert "ece_after" in ci["metrics"] and "ece" not in ci["metrics"]
    for key, bounds in ci["metrics"].items():
        assert bounds["low"] <= metrics[key] <= bounds["high"], key

    json.loads(json.dumps(metrics))
    assert format_with_ci(metrics, "qwk").startswith(f"{metrics['qwk']:.4f} [")


def test_compute_cohort_metrics_can_disable_bootstrap() -> None:
    labels, logits = _synthetic_cohort(50)
    paths = [f"img_{i}.png" for i in range(len(labels))]
    metrics = compute_cohort_metrics(logits, labels, paths, temperature=1.0, n_bootstrap=0)
    assert "confidence_intervals" not in metrics
    assert format_with_ci(metrics, "accuracy") == f"{metrics['accuracy']:.4f}"


def test_balanced_accuracy_ignores_grades_absent_from_labels() -> None:
    labels = np.array([0, 0, 0, 2, 2])
    probs = np.eye(5)[[0, 0, 1, 2, 4]]
    assert scalar_metrics(labels, probs)["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_group_bootstrap_resamples_whole_groups() -> None:
    labels, logits = _synthetic_cohort(600, seed=4)
    probs = softmax_np(logits)
    # Duplicate every image: with image resampling the copies look like independent evidence.
    labels2, probs2 = np.repeat(labels, 2), np.repeat(probs, 2, axis=0)
    groups = np.repeat(np.arange(600), 2)
    image = bootstrap_ci(labels2, probs2, n_bootstrap=300, seed=1)
    grouped = bootstrap_ci(labels2, probs2, n_bootstrap=300, seed=1, groups=groups)
    single = bootstrap_ci(labels, probs, n_bootstrap=300, seed=1)

    def width(ci: dict) -> float:
        acc = ci["metrics"]["accuracy"]
        return acc["high"] - acc["low"]

    assert grouped["unit"] == "group" and grouped["n_units"] == 600
    assert image["unit"] == "image" and image["n_units"] == 1200
    assert width(grouped) > 1.25 * width(image)  # ~sqrt(2) wider
    assert width(grouped) == pytest.approx(width(single), rel=0.15)
    with pytest.raises(ValueError, match="one entry per image"):
        bootstrap_ci(labels, probs, n_bootstrap=5, groups=groups)


def test_compute_cohort_metrics_passes_groups_to_bootstrap() -> None:
    labels, logits = _synthetic_cohort(80, seed=5)
    paths = [f"img_{i}.png" for i in range(len(labels))]
    groups = np.arange(80) // 2
    metrics = compute_cohort_metrics(logits, labels, paths, 1.0, n_bootstrap=20, groups=groups)
    assert metrics["confidence_intervals"]["unit"] == "group"
    assert metrics["confidence_intervals"]["n_units"] == 40
