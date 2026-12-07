"""Check the AI scores stored in Lovable against IDRiD's reference grades.

Lovable Cloud has no SQL access from outside, so the check runs on a CSV export:
Lovable > Backend > Database > (table or view with both grades) > Export CSV.

    python scripts/check_ai_scores.py export.csv --true-col true_grade --pred-col pred_grade

Prints n, accuracy, QWK, referable (grade >= 2) sensitivity/specificity and the confusion matrix,
next to the offline evaluation of the same model (eval_summary.json). Large gaps mean the served
path (1024-px copies, quality gate, wrong image-to-label join) differs from the evaluated one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import N_CLASSES, confusion_counts, kappa_from_confusion

LABEL_TO_GRADE = {
    "no dr": 0, "mild npdr": 1, "moderate npdr": 2, "severe npdr": 3, "proliferative dr": 4,
}


def to_grade(series: pd.Series) -> pd.Series:
    """Accept 0-4 numbers or the ICDR label text."""
    num = pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip().str.lower().map(LABEL_TO_GRADE)
    return num.fillna(text)


def agreement(true: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_counts(true, pred, N_CLASSES)
    ref_t, ref_p = true >= 2, pred >= 2
    return {
        "n": len(true),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "qwk": kappa_from_confusion(cm, weights="quadratic"),
        "referable_sensitivity": float((ref_t & ref_p).sum() / max(ref_t.sum(), 1)),
        "referable_specificity": float((~ref_t & ~ref_p).sum() / max((~ref_t).sum(), 1)),
        "confusion_matrix": cm.tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--true-col", default="true_grade")
    ap.add_argument("--pred-col", default="pred_grade")
    ap.add_argument("--eval-summary", type=Path,
                    default=ROOT / "models/clean_v1_A_ce_512/eval_summary.json")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.csv)
    for col in (args.true_col, args.pred_col):
        if col not in df.columns:
            print(f"Column '{col}' not in the CSV. Columns: {', '.join(df.columns)}")
            return 1
    true, pred = to_grade(df[args.true_col]), to_grade(df[args.pred_col])
    missing = int(pred.isna().sum())
    keep = true.notna() & pred.notna()
    res = agreement(true[keep].astype(int).to_numpy(), pred[keep].astype(int).to_numpy())

    print(f"Rows: {len(df)}, compared: {res['n']}, without AI grade (ungradable/unscored): {missing}")
    ref = {}
    if args.eval_summary.exists():
        ref = json.loads(args.eval_summary.read_text())["cohorts"].get("idrid_external", {})
    rows = [("accuracy", "accuracy"), ("qwk", "qwk"),
            ("referable_sensitivity", "referable_dr_sensitivity"),
            ("referable_specificity", "referable_dr_specificity")]
    print(f"{'metric':<24}{'Lovable':>10}{'offline eval':>14}")
    for key, ref_key in rows:
        offline = f"{ref[ref_key]:.3f}" if ref_key in ref else "-"
        print(f"{key:<24}{res[key]:>10.3f}{offline:>14}")
    print("Confusion matrix (rows = IDRiD grade 0-4, cols = AI grade 0-4):")
    for i, r in enumerate(res["confusion_matrix"]):
        print(f"  {i}: " + " ".join(f"{v:4d}" for v in r))
    if ref:
        print(f"Offline eval used {ref.get('n_samples')} images (all 516 originals, no duplicate removal).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
