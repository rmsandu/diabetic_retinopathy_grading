"""The served model, through the serving code, reproduces its offline IDRiD evaluation.

Runs only where the trained weights (models/clean_v1_A_ce_512/model.safetensors, not in git) and
IDRiD (data/idrid) are present, e.g. the 4090; skipped in CI. It catches a serving path that drifts
from the evaluated one: preprocessing, temperature, quality gate refusing real photos, wrong labels.
Skip it with -m "not real_model".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "models/clean_v1_A_ce_512"
IDRID_DIR = REPO / "data/idrid"
TOLERANCE = 0.01  # GPU kernels are not bit-identical between runs; a real drift is far larger

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="trained weights not here"),
    pytest.mark.skipif(not IDRID_DIR.exists(), reason="IDRiD not downloaded"),
]


def test_serving_predictor_matches_offline_idrid_evaluation():
    from PIL import Image

    from scripts.download_data import load_idrid_records
    from src.inference import Predictor
    from src.metrics import N_CLASSES, confusion_counts, kappa_from_confusion

    expected = json.loads((MODEL_DIR / "eval_summary.json").read_text())["cohorts"]["idrid_external"]
    records = load_idrid_records(IDRID_DIR)
    assert len(records) == expected["n_samples"]

    predictor = Predictor.load(MODEL_DIR)
    preds, statuses = [], []
    for i in range(0, len(records), 16):
        batch = records[i:i + 16]
        images = []
        for r in batch:
            with Image.open(r["file_path"]) as im:
                images.append(im.convert("RGB"))
        for out in predictor.predict_batch(images):
            statuses.append(out["status"])
            preds.append(out["pred_grade"])
    assert statuses.count("ungradable") == 0, "the quality gate must let every IDRiD photo through"

    true = np.array([int(r["dr_grade"]) for r in records])
    pred = np.array(preds)
    cm = confusion_counts(true, pred, N_CLASSES)
    ref_t, ref_p = true >= 2, pred >= 2
    got = {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "qwk": kappa_from_confusion(cm, weights="quadratic"),
        "referable_dr_sensitivity": float((ref_t & ref_p).sum() / ref_t.sum()),
        "referable_dr_specificity": float((~ref_t & ~ref_p).sum() / (~ref_t).sum()),
    }
    for key, value in got.items():
        assert abs(value - expected[key]) <= TOLERANCE, f"{key}: served {value:.4f}, offline {expected[key]:.4f}"
