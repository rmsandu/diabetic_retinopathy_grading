"""Compare evaluated runs side by side (EAM internal test vs IDRiD external), with bootstrap CIs.

Each --run is ``label=model_dir`` where model_dir holds eval_summary.json from evaluate_model:

    uv run python -m scripts.compare_runs \\
        --run "CE=models/orig_ce" --run "sqrt CE=models/orig_sqrt" --run "focal=models/orig_focal" \\
        --out reports/loss_comparison

Writes <out>.md (table) and <out>.png (figure): per-cohort QWK, referable-DR sensitivity and
specificity, ECE with 95% CIs, plus recall per grade so the effect on Severe NPDR is visible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.constants import EVAL_SUMMARY_FILENAME, ICDR_LABELS

COHORTS = {"eam_test": "EAM test", "idrid_external": "IDRiD (external)"}
CI_METRICS = {
    "qwk": "QWK",
    "referable_dr_sensitivity": "Referable sens.",
    "referable_dr_specificity": "Referable spec.",
    "ece_after": "ECE (calibrated)",
}


def load_runs(specs: list[str]) -> list[tuple[str, dict]]:
    runs = []
    for spec in specs:
        label, _, model_dir = spec.partition("=")
        if not model_dir:
            label, model_dir = Path(spec).name, spec
        path = Path(model_dir) / EVAL_SUMMARY_FILENAME
        with path.open("r", encoding="utf-8") as f:
            runs.append((label, json.load(f)))
    return runs


def metric_with_ci(cohort: dict, key: str) -> tuple[float, float | None, float | None]:
    ci = cohort.get("confidence_intervals", {}).get("metrics", {}).get(key)
    return float(cohort[key]), (ci["low"] if ci else None), (ci["high"] if ci else None)


def recalls(cohort: dict) -> list[float]:
    return [
        float(cohort["per_class"].get(ICDR_LABELS[c], {}).get("recall", np.nan)) for c in range(5)
    ]


def markdown_table(runs: list[tuple[str, dict]]) -> str:
    lines = []
    for ckey, cname in COHORTS.items():
        present = [(lbl, s["cohorts"][ckey]) for lbl, s in runs if ckey in s.get("cohorts", {})]
        if not present:
            continue
        lines.append(f"### {cname}\n")
        head = ["Run", "n", *CI_METRICS.values(), *[f"Recall {c}" for c in range(5)]]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        for lbl, coh in present:
            cells = [lbl, str(coh["n_samples"])]
            for key in CI_METRICS:
                v, lo, hi = metric_with_ci(coh, key)
                cells.append(f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if lo is not None else f"{v:.3f}")
            cells += [f"{r:.2f}" for r in recalls(coh)]
            lines.append("| " + " | ".join(cells) + " |")
            tr = coh.get("as_trained")
            if tr:
                tcells = [
                    f"{lbl} (as trained)",
                    str(coh["n_samples"]),
                    f"{tr['qwk']:.3f}",
                    f"{tr['referable_dr_sensitivity']:.3f}",
                    f"{tr['referable_dr_specificity']:.3f}",
                    "-",
                ]
                tcells += [f"{r:.2f}" for r in tr["recall_per_grade"]]
                lines.append("| " + " | ".join(tcells) + " |")
        lines.append(
            "\n_Rows marked (as trained) keep the class-weighted logits; the main rows undo the "
            "weights (logit - log w) before temperature scaling._\n"
        )
    setup = [
        "### Setups\n",
        "| Run | loss | class weights | augment | EAM images |",
        "|---|---|---|---|---|",
    ]
    for lbl, s in runs:
        t = s.get("train_setup", {})
        loss = t.get("loss") or "ce"
        if loss == "focal":
            loss += f" (gamma={t.get('focal_gamma')})"
        setup.append(
            f"| {lbl} | {loss} | {t.get('class_weights')} | {t.get('augment')} | {s.get('eam_images')} |"
        )
    return "\n".join(lines + setup) + "\n"


def plot(runs: list[tuple[str, dict]], out_png: Path) -> None:
    cohorts = [c for c in COHORTS if any(c in s.get("cohorts", {}) for _, s in runs)]
    n_cols = len(CI_METRICS) + 1
    fig, axes = plt.subplots(
        len(cohorts), n_cols, figsize=(3.2 * n_cols, 3.0 * len(cohorts)), squeeze=False
    )
    colors = plt.get_cmap("tab10").colors
    for r, ckey in enumerate(cohorts):
        for c, (mkey, mname) in enumerate(CI_METRICS.items()):
            ax = axes[r][c]
            for i, (lbl, s) in enumerate(runs):
                coh = s.get("cohorts", {}).get(ckey)
                if coh is None:
                    continue
                v, lo, hi = metric_with_ci(coh, mkey)
                err = [[v - lo], [hi - v]] if lo is not None else None
                ax.errorbar(i, v, yerr=err, fmt="o", color=colors[i % 10], capsize=4, label=lbl)
            ax.set_xticks(
                range(len(runs)), [lbl for lbl, _ in runs], rotation=30, ha="right", fontsize=8
            )
            ax.set_title(f"{COHORTS[ckey]}: {mname}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
        ax = axes[r][-1]
        width = 0.8 / max(len(runs), 1)
        for i, (lbl, s) in enumerate(runs):
            coh = s.get("cohorts", {}).get(ckey)
            if coh is None:
                continue
            ax.bar(
                np.arange(5) + (i - (len(runs) - 1) / 2) * width,
                recalls(coh),
                width,
                color=colors[i % 10],
                label=lbl,
            )
        ax.set_xticks(range(5), [str(g) for g in range(5)])
        ax.set_xlabel("ICDR grade")
        ax.set_ylim(0, 1)
        ax.set_title(f"{COHORTS[ckey]}: recall per grade", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Loss comparison (95% bootstrap CIs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated DR runs.")
    parser.add_argument(
        "--run", action="append", required=True, help="label=model_dir (repeatable)"
    )
    parser.add_argument("--out", type=Path, default=Path("reports/loss_comparison"))
    args = parser.parse_args()

    runs = load_runs(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = markdown_table(runs)
    args.out.with_suffix(".md").write_text(table, encoding="utf-8")
    plot(runs, args.out.with_suffix(".png"))
    print(table)
    print(f"Saved {args.out.with_suffix('.md')} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
