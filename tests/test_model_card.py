"""The web UI's model page (frontend/src/data/model-card.json) must match the evaluated run.

If this fails after a re-evaluation or a new serving model, rebuild the card:
    python scripts/build_model_card.py --database-url sqlite:////tmp/dr_check.db
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "frontend/src/data/model-card.json"


@pytest.fixture(scope="module")
def card() -> dict:
    return json.loads(CARD.read_text())


def test_card_metrics_match_eval_summary(card):
    run = REPO / "models" / card["run"]
    ev = json.loads((run / "eval_summary.json").read_text())["cohorts"]
    assert set(card["cohorts"]) <= set(ev)
    for key, c in card["cohorts"].items():
        assert c["n"] == ev[key]["n_samples"]
        assert c["confusionMatrix"] == ev[key]["confusion_matrix"]
        ci = ev[key]["confidence_intervals"]["metrics"]
        for name, m in c["metrics"].items():
            assert m["value"] == pytest.approx(ev[key][name], abs=1e-4), (key, name)
            assert m["low"] == pytest.approx(ci[name]["low"], abs=1e-4), (key, name)
            assert m["high"] == pytest.approx(ci[name]["high"], abs=1e-4), (key, name)


def test_card_matches_the_served_calibration_and_config(card):
    run = REPO / "models" / card["run"]
    cal = json.loads((run / "calibration.json").read_text())
    cfg = json.loads((run / "training_config.json").read_text())
    assert card["calibration"]["temperature"] == pytest.approx(cal["temperature"], abs=1e-4)
    assert card["calibration"]["uncertaintyMaxProb"] == cal["uncertainty_max_prob"]
    assert card["calibration"]["uncertaintyMargin"] == cal["uncertainty_margin"]
    assert card["training"]["backbone"] == cfg["backbone"]
    assert card["training"]["imageSize"] == cfg["image_size"]
    # the Docker image serves this run (Dockerfile MODEL_DIR)
    assert f"models/{card['run']}" in (REPO / "Dockerfile").read_text()


def test_served_idrid_curves_are_well_formed(card):
    served = card["servedIdrid"]
    if served is None:
        pytest.skip("card built without a scores database")
    assert served["modelVersion"].startswith(card["run"] + "@")
    roc = served["roc"]
    assert roc[0] == {"fpr": 0, "tpr": 0, "threshold": 1.0} and (roc[-1]["fpr"], roc[-1]["tpr"]) == (1, 1)
    assert all(a["fpr"] <= b["fpr"] and a["tpr"] <= b["tpr"] for a, b in itertools.pairwise(roc))
    assert 0.5 < served["referableAuc"] <= 1
    assert sum(b["n"] for b in served["reliability"]) == served["n"]
