"""Fit post-hoc decision rules for one run on clean val, then evaluate them once on test and IDRiD.

    uv run python -m scripts.tune_decision --logits models/clean_v1_comparison/logits.npz \\
        --run A --reference B --out models/clean_v1_decision

Uses the logits cached by ``scripts.compare_runs``. Every rule is fitted on the val split only;
test (patient-group bootstrap) and IDRiD (image bootstrap) are scored once, paired against the
plain argmax of ``--run`` and of ``--reference``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.clean_split import load_clean_split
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

KAPPA_TOLERANCE = 0.01
REPORT_KEYS = (
    "qwk",
    "cohen_kappa",
    "balanced_accuracy",
    "macro_f1",
    "accuracy",
    "referable_dr_sensitivity",
    "referable_dr_specificity",
)


def group_members(groups: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def paired_bootstrap(
    labels: np.ndarray, preds: dict[str, np.ndarray], members: list[np.ndarray], n: int, seed: int
) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, list[float]]] = {name: {} for name in preds}
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for name, p in preds.items():
            for key, value in pred_metrics(labels[idx], p[idx]).items():
                out[name].setdefault(key, []).append(value)
    return {name: {k: np.asarray(v) for k, v in m.items()} for name, m in out.items()}


def ci(values: np.ndarray) -> list[float]:
    values = values[~np.isnan(values)]
    return np.quantile(values, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--logits", type=Path, default=Path("models/clean_v1_comparison/logits.npz")
    )
    parser.add_argument("--run", default="A")
    parser.add_argument("--reference", default="B")
    parser.add_argument(
        "--split-manifest", type=Path, default=Path("data/splits/eam_clean_v1.csv.gz")
    )
    parser.add_argument(
        "--id-registry", type=Path, default=Path("data/splits/eam_id_registry.csv.gz")
    )
    parser.add_argument("--eam-root", type=Path, default=Path("data/eam/augmented_resized_V2"))
    parser.add_argument("--out", type=Path, default=Path("models/clean_v1_decision"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.logits)
    clean = load_clean_split(args.split_manifest, args.id_registry, args.eam_root)
    train_counts = np.bincount([r["dr_grade"] for r in clean["train"]], minlength=5)
    run, ref = args.run, args.reference

    # --- fit on val only ---
    val_logits, val_labels = data[f"{run}_val"], data["labels_val"]
    base_kappa = pred_metrics(val_labels, val_logits.argmax(1))["cohen_kappa"]

    def balanced_keeping_kappa(labels: np.ndarray, preds: np.ndarray) -> float:
        m = pred_metrics(labels, preds)
        return m["balanced_accuracy"] if m["cohen_kappa"] >= base_kappa - KAPPA_TOLERANCE else -1.0

    rules: dict[str, dict] = {
        "argmax": {"kind": "offsets", "params": np.zeros(5)},
        "logit_adjust_tau1": {
            "kind": "offsets",
            "params": logit_adjustment_offsets(train_counts, 1.0),
        },
        "offsets_max_balanced": {
            "kind": "offsets",
            "params": fit_offsets(val_logits, val_labels, objective("balanced_accuracy")),
        },
        "offsets_balanced_kappa_kept": {
            "kind": "offsets",
            "params": fit_offsets(val_logits, val_labels, balanced_keeping_kappa),
        },
        "offsets_max_kappa": {
            "kind": "offsets",
            "params": fit_offsets(val_logits, val_labels, objective("cohen_kappa")),
        },
        "ordinal_max_qwk": {
            "kind": "ordinal",
            "params": fit_ordinal_thresholds(
                expected_grade(val_logits), val_labels, objective("qwk")
            ),
        },
    }

    def predict(rule: dict, logits: np.ndarray) -> np.ndarray:
        if rule["kind"] == "ordinal":
            return predict_ordinal(expected_grade(logits), rule["params"])
        return predict_with_offsets(logits, rule["params"])

    report: dict = {
        "run": run,
        "reference": ref,
        "fitted_on": "val",
        "kappa_tolerance": KAPPA_TOLERANCE,
        "rules": {
            k: {"kind": v["kind"], "params": np.round(v["params"], 4).tolist()}
            for k, v in rules.items()
        },
        "cohorts": {},
    }
    ref_name = f"{ref}_argmax"
    cohort_groups = {
        "val": np.array([r["group_id"] for r in clean["val"]]),
        "test": np.array([r["group_id"] for r in clean["test"]]),
        "idrid": np.arange(len(data["labels_idrid"])).astype(str),
    }
    for cohort, groups in cohort_groups.items():
        labels = data[f"labels_{cohort}"]
        preds = {name: predict(rule, data[f"{run}_{cohort}"]) for name, rule in rules.items()}
        preds[ref_name] = data[f"{ref}_{cohort}"].argmax(1)
        point = {name: pred_metrics(labels, p) for name, p in preds.items()}
        boot = paired_bootstrap(labels, preds, group_members(groups), args.n_bootstrap, args.seed)
        res: dict = {"n": len(labels), "units": len(set(groups.tolist())), "rules": {}}
        for name in preds:
            entry = {"point": point[name], "ci": {k: ci(boot[name][k]) for k in REPORT_KEYS}}
            for base in ("argmax", ref_name):
                if name != base:
                    entry[f"diff_vs_{base}"] = {
                        k: {
                            "point": point[name][k] - point[base][k],
                            "ci": ci(boot[name][k] - boot[base][k]),
                        }
                        for k in REPORT_KEYS
                    }
            res["rules"][name] = entry
        report["cohorts"][cohort] = res

        print(f"\n{cohort} (n={res['n']}, {res['units']} bootstrap units)")
        print(f"  {'rule':<30}" + "".join(f"{k[:12]:>13}" for k in REPORT_KEYS) + "   recall 0-4")
        for name, entry in res["rules"].items():
            p = entry["point"]
            recalls = " ".join(f"{p[f'recall_{k}']:.2f}" for k in range(5))
            print(
                f"  {name:<30}" + "".join(f"{p[k]:>13.4f}" for k in REPORT_KEYS) + f"   {recalls}"
            )

    for name, rule in report["rules"].items():
        print(f"{name}: {rule['kind']} {rule['params']}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decision_rules.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out / 'decision_rules.json'}")


if __name__ == "__main__":
    main()
