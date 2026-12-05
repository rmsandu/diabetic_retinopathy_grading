"""Tests for post-hoc decision rules (logit offsets, ordinal thresholds) and grade-only metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from src.decision import (
    expected_grade,
    fit_offsets,
    fit_ordinal_thresholds,
    logit_adjustment_offsets,
    objective,
    pred_metrics,
    predict_ordinal,
    predict_with_offsets,
)


def _imbalanced(n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ordinal 5-grade data where a prior-heavy model under-predicts the rare grades."""
    rng = np.random.default_rng(seed)
    prior = np.array([0.75, 0.05, 0.15, 0.02, 0.03])
    labels = rng.choice(5, size=n, p=prior)
    logits = np.log(prior)[None, :] + rng.normal(0, 1.0, size=(n, 5))
    logits[np.arange(n), labels] += 1.5
    return labels, logits


def test_pred_metrics_match_sklearn() -> None:
    labels, logits = _imbalanced()
    preds = logits.argmax(1)
    m = pred_metrics(labels, preds)
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(labels, preds))
    assert m["cohen_kappa"] == pytest.approx(cohen_kappa_score(labels, preds))
    assert m["qwk"] == pytest.approx(cohen_kappa_score(labels, preds, weights="quadratic"))
    assert m["macro_f1"] == pytest.approx(f1_score(labels, preds, average="macro"))
    assert m["recall_0"] == pytest.approx(np.mean(preds[labels == 0] == 0))


def test_zero_offsets_are_argmax_and_logit_adjustment_lifts_rare_grades() -> None:
    labels, logits = _imbalanced()
    assert (predict_with_offsets(logits, np.zeros(5)) == logits.argmax(1)).all()
    offsets = logit_adjustment_offsets(np.array([750, 50, 150, 20, 30]), tau=1.0)
    assert offsets[0] == 0 and offsets[3] == pytest.approx(np.log(750 / 20))
    adjusted = predict_with_offsets(logits, offsets)
    bacc = objective("balanced_accuracy")
    assert bacc(labels, adjusted) > bacc(labels, logits.argmax(1)) + 0.05


def test_fit_offsets_never_scores_below_argmax_and_keeps_grade0_fixed() -> None:
    labels, logits = _imbalanced(seed=1)
    for name in ("balanced_accuracy", "cohen_kappa", "accuracy"):
        offsets = fit_offsets(logits, labels, objective(name))
        assert offsets[0] == 0
        score = objective(name)(labels, predict_with_offsets(logits, offsets))
        assert score >= objective(name)(labels, logits.argmax(1))
    assert fit_offsets(logits, labels, objective("balanced_accuracy"))[1:].max() > 0


def test_ordinal_thresholds_sorted_and_improve_qwk() -> None:
    labels, logits = _imbalanced(seed=2)
    score = expected_grade(logits)
    assert score.min() >= 0 and score.max() <= 4
    assert (
        predict_ordinal(np.array([0.0, 0.5, 1.49, 3.9]), np.array([0.5, 1.5, 2.5, 3.5]))
        == [0, 1, 1, 4]
    ).all()
    thresholds = fit_ordinal_thresholds(score, labels, objective("qwk"))
    assert np.all(np.diff(thresholds) > 0)
    qwk = objective("qwk")
    assert qwk(labels, predict_ordinal(score, thresholds)) >= qwk(
        labels, predict_ordinal(score, np.array([0.5, 1.5, 2.5, 3.5]))
    )
