"""Build the data behind the web UI's model page (frontend/src/data/model-card.json).

Everything the page shows comes from files the training and evaluation already wrote, so the page
cannot drift from the results:

  models/<run>/eval_summary.json     metrics, 95% bootstrap CIs, confusion matrices (EAM test, IDRiD)
  models/<run>/calibration.json      temperature and the "uncertain" thresholds the server uses
  models/<run>/training_config.json  backbone, resolution, optimiser settings
  models/logs/<run>.log              per-epoch train/val loss and val metrics
  data/splits/eam_clean_v1_summary.json   images per split and grade

and, optionally, a workbench database with the served model's scores of the IDRiD photos and their
labels (the step 3 check of docs/serving_guide.md writes one). From it come the referable-DR ROC
curve and the reliability diagram of the exact deployed weights.

    python scripts/build_model_card.py                       # defaults below
    python scripts/build_model_card.py --database-url sqlite:////tmp/dr_check.db
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRADES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
METRICS = [
    "qwk", "referable_dr_auroc", "macro_auroc", "referable_dr_sensitivity",
    "referable_dr_specificity", "accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa",
]
EPOCH_LINE = re.compile(
    r"Epoch (\d+) \| train_loss=([\d.]+) \| val_loss=([\d.]+) \| acc=([\d.]+) \| bacc=([\d.]+)"
    r" \| f1=([\d.]+) \| qwk=([\d.]+)"
)
COHORTS = {"eam_test": "EAM test", "idrid_external": "IDRiD"}


def r4(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def cohort(c: dict) -> dict:
    ci = c.get("confidence_intervals", {}).get("metrics", {})
    return {
        "n": c["n_samples"],
        "ciUnit": c.get("confidence_intervals", {}).get("unit"),
        "metrics": {
            m: {"value": r4(c[m]), "low": r4(ci.get(m, {}).get("low")), "high": r4(ci.get(m, {}).get("high"))}
            for m in METRICS
        },
        "ece": r4(c.get("ece_after")),
        "confusionMatrix": c["confusion_matrix"],
        "perClass": [
            {
                "grade": i, "label": g,
                "precision": r4(c["per_class"][g]["precision"]),
                "recall": r4(c["per_class"][g]["recall"]),
                "f1": r4(c["per_class"][g]["f1-score"]),
                "support": int(c["per_class"][g]["support"]),
            }
            for i, g in enumerate(GRADES)
        ],
    }


def training_curve(log: Path) -> list[dict]:
    rows = {}
    for m in EPOCH_LINE.finditer(log.read_text(errors="replace")):
        e, tl, vl, acc, bacc, f1, qwk = m.groups()
        rows[int(e)] = {"epoch": int(e), "trainLoss": float(tl), "valLoss": float(vl), "accuracy": float(acc),
                        "balancedAccuracy": float(bacc), "macroF1": float(f1), "qwk": float(qwk)}
    return [rows[e] for e in sorted(rows)]


def roc_points(y: np.ndarray, score: np.ndarray, max_points: int = 120) -> tuple[list[dict], float]:
    """ROC curve (all distinct thresholds, then thinned for the page) and its exact AUC."""
    order = np.argsort(-score, kind="mergesort")
    y, s = y[order], score[order]
    distinct = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0, tps / y.sum()]
    fpr = np.r_[0, fps / (y.size - y.sum())]
    thr = np.r_[1.0, s[distinct]]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    keep = np.unique(np.r_[np.linspace(0, tpr.size - 1, max_points).astype(int), tpr.size - 1])
    return [{"fpr": r4(fpr[i]), "tpr": r4(tpr[i]), "threshold": r4(thr[i])} for i in keep], auc


def served_idrid(database_url: str) -> dict | None:
    """ROC and reliability of the served model on IDRiD, from a scored workbench database."""
    from sqlalchemy import create_engine, text

    eng = create_engine(database_url)
    with eng.connect() as conn:
        rows = conn.execute(text(
            "select a.probabilities, a.p_referable, a.grade, a.model_version, g.dr_grade "
            "from ai_scores a join ground_truth g on g.image_id = a.image_id "
            "where a.grade is not null")).all()
        refused = conn.execute(text("select count(*) from ai_scores where grade is null")).scalar()
    if not rows:
        return None
    versions = sorted({r.model_version for r in rows})
    probs = np.array([[json.loads(r.probabilities)[g] if isinstance(r.probabilities, str)
                       else r.probabilities[g] for g in GRADES] for r in rows])
    truth = np.array([r.dr_grade for r in rows])
    pred = probs.argmax(1)
    referable = (truth >= 2).astype(int)
    p_ref = np.array([r.p_referable for r in rows])
    roc, auc = roc_points(referable, p_ref)
    pred_ref = pred >= 2
    conf = probs.max(1)
    correct = pred == truth
    edges = np.linspace(0, 1, 11)
    bins, ece = [], 0.0
    for lo, hi in itertools.pairwise(edges):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
            bins.append({"low": r4(lo), "high": r4(hi), "n": int(mask.sum()),
                         "confidence": r4(conf[mask].mean()), "accuracy": r4(correct[mask].mean())})
    return {
        "modelVersion": versions[0] if len(versions) == 1 else ", ".join(versions),
        "n": len(rows),
        "refusedByQualityGate": int(refused or 0),
        "referableAuc": r4(auc),
        "roc": roc,
        "operatingPoint": {  # the UI's "AI referable" = predicted grade >= 2
            "sensitivity": r4(pred_ref[referable == 1].mean()),
            "specificity": r4((~pred_ref)[referable == 0].mean()),
        },
        "reliability": bins,
        "ece10": r4(ece),
        "accuracy": r4(correct.mean()),
    }


def build(run_dir: Path, log: Path, split_summary: Path, database_url: str | None) -> dict:
    ev = json.loads((run_dir / "eval_summary.json").read_text())
    cal = json.loads((run_dir / "calibration.json").read_text())
    cfg = json.loads((run_dir / "training_config.json").read_text())
    curve = training_curve(log)
    best = max(curve, key=lambda r: r["qwk"]) if curve else None
    split = json.loads(split_summary.read_text())
    card = {
        "run": run_dir.name,
        "training": {
            "backbone": cfg["backbone"],
            "imageSize": cfg["image_size"],
            "epochs": cfg["epochs"],
            "epochsRun": len(curve),
            "selectedEpoch": best["epoch"] if best else None,
            "selectionMetric": "validation QWK",
            "batchSize": cfg["batch_size"],
            "gradAccum": cfg["grad_accum"],
            "learningRate": cfg["lr"],
            "weightDecay": cfg["weight_decay"],
            "warmupRatio": cfg["warmup_ratio"],
            "loss": cfg["loss"],
            "classWeights": cfg["class_weights"],
            "augment": cfg["augment"],
            "patience": cfg["patience"],
            "seed": cfg["seed"],
            "splitManifest": Path(cfg["split_manifest"]).name,
        },
        "calibration": {
            "temperature": r4(cal["temperature"]),
            "uncertaintyMaxProb": cal.get("uncertainty_max_prob"),
            "uncertaintyMargin": cal.get("uncertainty_margin"),
            "valEce": r4(cal.get("ece_after")),
        },
        "data": {
            "splitCounts": split["split_counts"],
            "patients": split["patient_ids"],
            "sourcePhotos": split["source_photos"],
            "idridOverlap": split.get("idrid_matches"),
        },
        "cohorts": {key: cohort(ev["cohorts"][key]) | {"label": label}
                    for key, label in COHORTS.items() if key in ev["cohorts"]},
        "curve": curve,
        "servedIdrid": served_idrid(database_url) if database_url else None,
    }
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=REPO / "models/clean_v1_A_ce_512")
    ap.add_argument("--log", type=Path, default=REPO / "models/logs/clean_A_ce_512.log")
    ap.add_argument("--split-summary", type=Path, default=REPO / "data/splits/eam_clean_v1_summary.json")
    ap.add_argument("--database-url", default="sqlite:////tmp/dr_check.db",
                    help="workbench DB with the served model's IDRiD scores and labels; '' to skip")
    ap.add_argument("--out", type=Path, default=REPO / "frontend/src/data/model-card.json")
    a = ap.parse_args(argv)
    card = build(a.run_dir, a.log, a.split_summary, a.database_url or None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(card, indent=1) + "\n")
    served = card["servedIdrid"]
    print(f"Wrote {a.out} ({a.out.stat().st_size // 1024} KB); "
          f"{len(card['curve'])} epochs; served IDRiD scores: {served['n'] if served else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
