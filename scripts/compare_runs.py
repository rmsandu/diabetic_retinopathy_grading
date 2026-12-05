"""Paired patient-group bootstrap comparison of runs on the clean val/test splits and IDRiD.

    uv run python -m scripts.compare_runs --out models/clean_v1_comparison \
        A=models/clean_v1_A_ce B=models/clean_v1_B_ce_sqrt C=models/clean_v1_C_focal_sqrt

Every model is scored on the same resampled patient groups, so differences between runs get
paired CIs. Writes logits.npz (cache) and paired.json to --out.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

from scripts.download_data import load_idrid_records
from scripts.evaluate_model import PathLabelDataset, collect_logits
from src.calibration import softmax_np
from src.clean_split import load_clean_split
from src.metrics import scalar_metrics

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument(
    "runs", nargs="+", help="NAME=MODEL_DIR, compared in pairs (later minus earlier)"
)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--n-bootstrap", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
RUNS = dict(r.split("=", 1) for r in args.runs)
KEYS = [
    "qwk",
    "balanced_accuracy",
    "cohen_kappa",
    "macro_f1",
    "macro_auroc",
    "referable_dr_sensitivity",
    "referable_dr_specificity",
    "referable_dr_auroc",
    "accuracy",
]

clean = load_clean_split(
    Path("data/splits/eam_clean_v1.csv.gz"),
    Path("data/splits/eam_id_registry.csv.gz"),
    Path("data/eam/augmented_resized_V2"),
)
cohorts = {
    "val": clean["val"],
    "test": clean["test"],
    "idrid": load_idrid_records(Path("data/idrid")),
}
cache = OUT / "logits.npz"
# Logits are cached per run name together with the model dir; only missing or changed runs are
# recomputed, so a new run can be added to an existing comparison.
data = dict(np.load(cache)) if cache.exists() else {}
missing = [
    r for r in RUNS if data.get(f"dir_{r}", np.array("")).item() != str(Path(RUNS[r]).resolve())
]
if missing:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in missing:
        proc = AutoImageProcessor.from_pretrained(RUNS[run])
        model = AutoModelForImageClassification.from_pretrained(RUNS[run]).to(device).eval()
        for name, recs in cohorts.items():
            loader = DataLoader(PathLabelDataset(recs, proc), batch_size=64, num_workers=8)
            logits, labels, _ = collect_logits(model, loader, device, f"{run} {name}")
            data[f"{run}_{name}"] = logits
            if f"labels_{name}" in data and not np.array_equal(data[f"labels_{name}"], labels):
                raise SystemExit(f"Cached labels for {name} do not match; delete {cache}")
            data[f"labels_{name}"] = labels
        data[f"dir_{run}"] = np.array(str(Path(RUNS[run]).resolve()))
    np.savez(cache, **data)

report: dict = {}
for name, recs in cohorts.items():
    labels = data[f"labels_{name}"]
    probs = {r: softmax_np(data[f"{r}_{name}"]) for r in RUNS}
    groups = np.array([r.get("group_id", str(i)) for i, r in enumerate(recs)])
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    point = {r: scalar_metrics(labels, p) for r, p in probs.items()}
    rng = np.random.default_rng(args.seed)
    samples = {r: {k: [] for k in KEYS} for r in RUNS}
    for _ in range(args.n_bootstrap):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for r, p in probs.items():
            m = scalar_metrics(labels[idx], p[idx])
            for k in KEYS:
                samples[r][k].append(m[k])
    out = {
        "n": len(labels),
        "units": len(members),
        "point": {r: {k: point[r][k] for k in KEYS} for r in RUNS},
        "ci": {},
        "diff": {},
    }
    for r in RUNS:
        out["ci"][r] = {k: np.nanquantile(samples[r][k], [0.025, 0.975]).tolist() for k in KEYS}
    for b, a in combinations(RUNS, 2):
        out["diff"][f"{a}-{b}"] = {}
        for k in KEYS:
            d = np.asarray(samples[a][k]) - np.asarray(samples[b][k])
            d = d[~np.isnan(d)]
            out["diff"][f"{a}-{b}"][k] = {
                "point": point[a][k] - point[b][k],
                "ci": np.quantile(d, [0.025, 0.975]).tolist(),
                "p_le_0": float(np.mean(d <= 0)),
            }
    preds = {r: probs[r].argmax(1) for r in RUNS}
    out["recall"] = {
        r: [float(np.mean(preds[r][labels == c] == c)) for c in range(5)] for r in RUNS
    }
    report[name] = out
    print(name, "n", out["n"], "units", out["units"])
    for r in RUNS:
        print(
            " ",
            r,
            {k: round(out["point"][r][k], 4) for k in KEYS[:4]},
            "recall",
            [round(x, 3) for x in out["recall"][r]],
        )
    for pair, dd in out["diff"].items():
        print(
            " ",
            pair,
            {
                k: f"{v['point']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]"
                for k, v in dd.items()
                if k in KEYS[:4] + ["referable_dr_sensitivity"]
            },
        )
(OUT / "paired.json").write_text(json.dumps(report, indent=2))
