"""Data-distribution and image-quality figures for EAM (provided and clean split v1) and IDRiD.

Inputs: the EAM folders, the frozen clean-split files in `data/splits/`, the IDRiD ground truth, and
`reports/data_overview/image_quality.csv.gz` (from `scripts/image_quality_scan.py`).
Outputs (all in `reports/data_overview/`): numbered PNG figures, `summary.json`,
`flagged_images.csv` (every image flagged as unusable or poor quality, with the best model's grade).

Quality flags (heuristic, thresholds set by inspecting contact sheets of the sorted measures):
  unusable  black          mean fundus brightness < 18 or green-channel std < 1.5 (no retina visible)
  unusable  washed_out     >= 60% of the fundus disc saturated (gray >= 245)
  poor      very_dark      mean fundus brightness 18-22 (retina barely visible)
  poor      overexposed    25-60% of the disc saturated (part of the retina hidden by flare)
  poor      blurry         Laplacian variance of the green channel < 16 (out of focus / haze)

Usage:
  .venv/bin/python scripts/data_overview.py [--model-dir models/clean_v1_A_ce_512] [--no-model]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clean_split import crop_to_fundus, scan_eam  # noqa: E402
from src.constants import ICDR_LABELS  # noqa: E402

EAM_ROOT = ROOT / "data/eam/augmented_resized_V2"
IDRID_ROOT = ROOT / "data/idrid/B. Disease Grading"
OUT = ROOT / "reports/data_overview"

# ---- palette (validated with the dataviz validator: ordinal ramp + 3 categorical slots) --------
GRADE_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # ordinal: grade 0 -> 4
GRADE_TEXT = ["#191919", "#191919", "#ffffff", "#ffffff", "#ffffff"]
C_ORIG, C_AUG, C_THIRD = "#257de0", "#f47230", "#00b894"
C_UNUSABLE, C_POOR = "#dc3c3d", "#f18a59"  # status: critical / serious
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
SHORT = {0: "0 No DR", 1: "1 Mild", 2: "2 Moderate", 3: "3 Severe", 4: "4 PDR"}

FLAGS = [  # (name, tier, description)
    ("black", "unusable", "Black / near-black frame"),
    ("washed_out", "unusable", "Washed out (>=60% saturated)"),
    ("very_dark", "poor", "Very dark (retina barely visible)"),
    ("overexposed", "poor", "Partly over-exposed (25-60%)"),
    ("blurry", "poor", "Blurry / hazy"),
]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def title(fig, text: str, sub: str = "") -> None:
    fig.text(0.01, 0.985, text, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.935, sub, ha="left", va="top", fontsize=9.5, color=INK2, wrap=True)


def save(fig, name: str) -> str:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")
    return name


def fmt(n) -> str:
    return f"{int(n):,}"


# ------------------------------------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------------------------------------


def load_provided() -> pd.DataFrame:
    recs = scan_eam(EAM_ROOT)
    return pd.DataFrame({
        "split": [r.folder_split for r in recs],
        "grade": [r.grade for r in recs],
        "source": [r.parsed.source for r in recs],
        "gf": [r.parsed.gf for r in recs],
        "aug": [r.parsed.aug.lstrip("-") for r in recs],
        "source_key": [r.parsed.source_key for r in recs],
    })


def load_clean() -> pd.DataFrame:
    reg = pd.read_csv(ROOT / "data/splits/eam_id_registry.csv.gz")
    split = pd.read_csv(ROOT / "data/splits/eam_clean_v1.csv.gz")
    return split.merge(reg[["image_id", "source", "eye", "source_key", "canonical_file"]],
                       on="image_id")


def load_idrid() -> pd.DataFrame:
    gt = IDRID_ROOT / "2. Groundtruths"
    parts = []
    for part, csv in (("train", "a. IDRiD_Disease Grading_Training Labels.csv"),
                      ("test", "b. IDRiD_Disease Grading_Testing Labels.csv")):
        lab = pd.read_csv(gt / csv).iloc[:, :3].dropna()
        lab.columns = ["image", "grade", "dme"]
        lab["split"] = part
        parts.append(lab)
    df = pd.concat(parts, ignore_index=True)
    df[["grade", "dme"]] = df[["grade", "dme"]].astype(int)
    return df


def add_flags(q: pd.DataFrame) -> pd.DataFrame:
    q = q.copy()
    rules = {
        "black": (q.mean_lum < 18) | (q.green_std < 1.5),
        "washed_out": q.sat_frac >= 0.6,
        "very_dark": (q.mean_lum >= 18) & (q.mean_lum < 22),
        "overexposed": (q.sat_frac >= 0.25) & (q.sat_frac < 0.6),
        "blurry": q.sharpness < 16,
    }
    q["flag"] = ""
    for name, _, _ in reversed(FLAGS):  # first rule in FLAGS wins
        q.loc[rules[name], "flag"] = name
    tier = {n: t for n, t, _ in FLAGS}
    q["tier"] = q.flag.map(tier).fillna("ok")
    return q


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------


def fig_provided_orig_vs_aug(prov: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"wspace": 0.28})
    title(fig, "EAM as provided: original photos vs offline-augmented copies, per grade",
          "Stacked bars: un-augmented files (blue) + augmented copies (orange). Labels: total files and "
          "the inflation factor (files ÷ originals). Grade 0 is never augmented; each panel has its own scale.")
    for ax, split in zip(axes, ["train", "val", "test", "all"]):
        d = prov if split == "all" else prov[prov.split == split]
        orig = d[d.aug == ""].groupby("grade").size().reindex(range(5), fill_value=0)
        aug = d[d.aug != ""].groupby("grade").size().reindex(range(5), fill_value=0)
        x = np.arange(5)
        ax.bar(x, orig, 0.62, color=C_ORIG, edgecolor="white", linewidth=1.5, label="Original (un-augmented)")
        ax.bar(x, aug, 0.62, bottom=orig, color=C_AUG, edgecolor="white", linewidth=1.5,
               label="Augmented copy")
        top = (orig + aug).max()
        for i in range(5):
            tot = orig[i] + aug[i]
            ax.text(i, tot + top * 0.015, f"{fmt(tot)}\n×{tot / max(orig[i], 1):.1f}", ha="center",
                    va="bottom", fontsize=8, color=INK)
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks(x, [SHORT[g].replace(" ", "\n", 1) for g in range(5)], fontsize=8.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
        n_aug = int(aug.sum())
        ax.set_title(f"{split.capitalize()}  ·  {fmt(len(d))} files, {n_aug / len(d):.0%} augmented",
                     fontsize=10)
    axes[0].set_ylabel("Files")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.subplots_adjust(top=0.78)
    return save(fig, "01_eam_provided_original_vs_augmented.png")


def fig_aug_types(prov: pd.DataFrame) -> str:
    a = prov[prov.aug != ""].copy()
    top = a.aug.value_counts()
    keep = list(top.index[:16])
    a["code"] = np.where(a.aug.isin(keep), a.aug, "other (" + str(len(top) - len(keep)) + " codes)")
    rows = keep + [c for c in a.code.unique() if c.startswith("other")]
    cols = [(s, g) for s in ("train", "val", "test") for g in range(5)]
    m = a.groupby(["code", "split", "grade"]).size().unstack(["split", "grade"]).reindex(
        index=rows, columns=pd.MultiIndex.from_tuples(cols)).fillna(0)
    fig, ax = plt.subplots(figsize=(14, 7.6))
    title(fig, "Which augmentation was applied depends on the grade and on the split",
          "Files per offline augmentation code (filename suffix). Rows: the 16 most frequent codes. "
          "E.g. Moderate (2) uses ALL in train/val but HBF in test; HBF appears in train only for Severe (3).")
    v = m.values
    ax.imshow(np.log1p(v), cmap=SEQ, aspect="auto")
    vmax = np.log1p(v).max()
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if v[i, j] > 0:
                ax.text(j, i, fmt(v[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if np.log1p(v[i, j]) > 0.6 * vmax else INK)
    ax.set_xticks(range(15), [f"{g}" for _, g in cols])
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    for k, s in enumerate(("train", "val", "test")):
        ax.text(k * 5 + 2, -1.1, s.upper(), ha="center", fontsize=10, fontweight="bold", color=INK)
        if k:
            ax.axvline(k * 5 - 0.5, color="white", linewidth=4)
    ax.set_xlabel("ICDR grade within split  (0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 PDR)")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(top=0.84)
    return save(fig, "02_eam_augmentation_types_by_grade_and_split.png")


def stacked_rows(ax, rows: list[tuple[str, np.ndarray]]) -> None:
    for y, (label, counts) in enumerate(rows):
        share = counts / counts.sum()
        left = 0.0
        for g in range(5):
            ax.barh(y, share[g], left=left, height=0.62, color=GRADE_COLORS[g], edgecolor="white",
                    linewidth=1.5, label=SHORT[g] if y == 0 else None)
            if share[g] >= 0.045:
                ax.text(left + share[g] / 2, y, f"{share[g]:.0%}", ha="center", va="center",
                        fontsize=8.5, color=GRADE_TEXT[g])
            left += share[g]
        ratio = counts[0] / max(counts[1:].min(), 1)
        small = "  ".join(f"{SHORT[g].split()[1]} {share[g]:.1%}" for g in range(5) if 0 < share[g] < 0.045)
        ax.text(1.01, y, f"n = {fmt(counts.sum())}  ·  No DR : rarest = {ratio:.0f} : 1" + (f"\n{small}" if small else ""),
                va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def fig_grade_mix(prov, clean, idrid) -> str:
    def cnt(s):
        return s.value_counts().reindex(range(5), fill_value=0).values
    rows = [
        ("EAM provided: all files", cnt(prov.grade)),
        ("EAM provided: originals only", cnt(prov[prov.aug == ""].grade)),
        ("EAM clean v1: train (best model)", cnt(clean[clean.split == "train"].grade)),
        ("EAM clean v1: val", cnt(clean[clean.split == "val"].grade)),
        ("EAM clean v1: test", cnt(clean[clean.split == "test"].grade)),
        ("IDRiD: external test set (all)", cnt(idrid.grade)),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    title(fig, "Grade mix across cohorts",
          "Share of each ICDR grade. Augmented copies hide the true imbalance (7:1 on files vs ~63:1 on photos). "
          "IDRiD is enriched for referable disease (63% grade ≥ 2 vs 20% in EAM).")
    stacked_rows(ax, rows)
    for y in (1.5, 4.5):
        ax.axhline(y, color=AXIS, linewidth=0.8)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.subplots_adjust(top=0.8, right=0.72)
    return save(fig, "03_grade_mix_across_cohorts.png")


def grade_bars(ax, counts: np.ndarray, label_pct=True) -> None:
    x = np.arange(5)
    ax.bar(x, counts, 0.62, color=GRADE_COLORS, edgecolor="white", linewidth=1.5)
    top = counts.max()
    for i, c in enumerate(counts):
        txt = f"{fmt(c)}\n{c / counts.sum():.1%}" if label_pct else fmt(c)
        ax.text(i, c + top * 0.015, txt, ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylim(0, top * 1.25)
    ax.set_xticks(x, [SHORT[g].replace(" ", "\n", 1) for g in range(5)], fontsize=8.5)


def fig_clean_split(clean: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"wspace": 0.25})
    title(fig, "Data used by the best model: EAM clean split v1 (80 / 10 / 10)",
          "One un-augmented image per photograph, patient-grouped (both eyes of an EyePACS patient in the "
          "same split), stratified by grade. 88,710 images, 47,202 patients.")
    for ax, s in zip(axes, ["train", "val", "test"]):
        d = clean[clean.split == s]
        grade_bars(ax, d.grade.value_counts().reindex(range(5), fill_value=0).values)
        ax.set_title(f"{s.capitalize()}  ·  {fmt(len(d))} images, {fmt(d.patient_id.nunique())} patients",
                     fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].set_ylabel("Images")
    fig.subplots_adjust(top=0.78)
    return save(fig, "04_eam_clean_split_best_model.png")


def fig_clean_composition(clean: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1.25, 1]})
    title(fig, "EAM clean split v1: source datasets, laterality and patients",
          "No age, sex or ethnicity is published for EyePACS, APTOS or IDRiD; source, eye and patient "
          "grouping are the only demographic-like fields available.")
    # (a) source per split
    ax = axes[0]
    splits = ["train", "val", "test"]
    srcs = [("EyePACS", C_ORIG), ("APTOS", C_AUG)]
    x = np.arange(3)
    bottom = np.zeros(3)
    for src, col in srcs:
        v = np.array([((clean.split == s) & (clean.source == src)).sum() for s in splits])
        ax.bar(x, v, 0.6, bottom=bottom, color=col, edgecolor="white", linewidth=1.5, label=src)
        for i in range(3):
            tot = (clean.split == splits[i]).sum()
            ax.text(i, bottom[i] + v[i] / 2 if v[i] / tot > 0.08 else bottom[i] + v[i],
                    f"{fmt(v[i])}\n({v[i] / tot:.1%})", ha="center",
                    va="center" if v[i] / tot > 0.08 else "bottom", fontsize=8,
                    color="white" if v[i] / tot > 0.08 else INK)
        bottom += v
    ax.set_xticks(x, [s.capitalize() for s in splits])
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_title("(a) Source dataset per split")
    ax.legend(loc="upper right")
    # (b) grade distribution by source
    ax = axes[1]
    rows = [(f"{src}", clean[clean.source == src].grade.value_counts().reindex(range(5), fill_value=0).values)
            for src in ("EyePACS", "APTOS")]
    for y, (lab, c) in enumerate(rows):
        share = c / c.sum()
        left = 0
        for g in range(5):
            ax.barh(y, share[g], left=left, height=0.55, color=GRADE_COLORS[g], edgecolor="white",
                    linewidth=1.5, label=SHORT[g] if y == 0 else None)
            if share[g] >= 0.065:
                ax.text(left + share[g] / 2, y, f"{share[g]:.0%}", ha="center", va="center",
                        fontsize=8.5, color=GRADE_TEXT[g])
            left += share[g]
    ax.set_yticks([0, 1], [f"EyePACS\nn={fmt(rows[0][1].sum())}", f"APTOS\nn={fmt(rows[1][1].sum())}"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("(b) Grade mix by source (all splits)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    # (c) images per patient / laterality
    ax = axes[2]
    ep = clean[clean.source == "EyePACS"]
    per_pat = ep.groupby("patient_id").size()
    vals = [(per_pat == 2).sum(), (per_pat == 1).sum(), (clean.source == "APTOS").sum()]
    labs = ["EyePACS: both\neyes", "EyePACS: one\neye only", "APTOS (1 photo\n= 1 patient*)"]
    cols = [C_ORIG, C_ORIG, C_AUG]
    ax.bar(range(3), vals, 0.6, color=cols, edgecolor="white", linewidth=1.5)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.01, fmt(v), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(3), labs, fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylabel("Patients")
    nl, nr = (ep.eye == "left").sum(), (ep.eye == "right").sum()
    ax.set_title("(c) Patients by number of eyes")
    ax.text(0.02, -0.3, f"EyePACS laterality: {fmt(nl)} left / {fmt(nr)} right.  "
            "*APTOS has no patient ids.", transform=ax.transAxes, fontsize=8, color=INK2)
    ax.set_ylim(0, max(vals) * 1.15)
    fig.subplots_adjust(top=0.78)
    return save(fig, "05_eam_clean_sources_laterality_patients.png")


def fig_idrid(idrid: pd.DataFrame) -> str:
    n = len(idrid)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"wspace": 0.3, "width_ratios": [1.1, 0.9, 1]})
    title(fig, f"IDRiD Disease Grading: our external test set ({n} images)",
          "All 516 images are used for testing (none for training). One clinic (Nanded, India), one camera, "
          "4288×2848 px. No patient ids, age or sex are published.")
    grade_bars(axes[0], idrid.grade.value_counts().reindex(range(5), fill_value=0).values)
    axes[0].set_title("(a) DR grade (ICDR)")
    axes[0].set_ylabel("Images")
    x3 = np.arange(3)
    c = idrid.dme.value_counts().reindex(range(3), fill_value=0).values
    axes[1].bar(x3, c, 0.6, color=C_ORIG, edgecolor="white", linewidth=1.5)
    for i, v in enumerate(c):
        axes[1].text(x3[i], v + c.max() * 0.015, f"{v}\n{v / c.sum():.1%}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, c.max() * 1.25)
    axes[1].set_xticks(x3, ["0 No hard\nexudates", "1 Exudates\n>1 DD from\nmacula", "2 Exudates\n≤1 DD from\nmacula"],
                       fontsize=8.5)
    axes[1].set_title("(b) Risk of macular edema (DME)")
    ax = axes[2]
    m = pd.crosstab(idrid.grade, idrid.dme).reindex(index=range(5), columns=range(3), fill_value=0).values
    ax.imshow(m, cmap=SEQ, aspect="auto", vmin=0)
    for i in range(5):
        for j in range(3):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] > 0.55 * m.max() else INK)
    ax.set_xticks(range(3), ["DME 0", "DME 1", "DME 2"])
    ax.set_yticks(range(5), [SHORT[g] for g in range(5)])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"(c) DR grade × DME risk (n={n})")
    fig.subplots_adjust(top=0.78)
    return save(fig, "06_idrid_grade_and_dme.png")


def fig_quality_hist(q: pd.DataFrame) -> str:
    e = q[q.dataset == "EAM"]
    i = q[q.dataset == "IDRiD"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"wspace": 0.25})
    title(fig, "Image-quality measures: EAM (88,710 clean images) vs IDRiD (516)",
          "Share of images per bin (each dataset sums to 100%). Dashed lines: thresholds for the "
          "'unusable' (red) and 'poor' (orange) flags. IDRiD has no image beyond any threshold.")
    specs = [
        ("mean_lum", "Mean brightness of the fundus disc (0-255)", np.linspace(0, 255, 52), False,
         [(18, C_UNUSABLE), (22, C_POOR)]),
        ("sharpness", "Sharpness: Laplacian variance (log scale)", np.logspace(0, 4, 50), True,
         [(16, C_POOR)]),
        ("sat_frac", "Share of the disc over-exposed (gray ≥ 245)", np.linspace(0, 1, 41), False,
         [(0.25, C_POOR), (0.6, C_UNUSABLE)]),
    ]
    for ax, (col, lab, bins, logx, thr) in zip(axes, specs):
        for d, c, name in ((e, C_ORIG, "EAM"), (i, C_AUG, "IDRiD")):
            vals = d[col].clip(bins[0] + 1e-9, bins[-1])
            ax.hist(vals, bins=bins, weights=np.full(len(d), 1 / len(d)), histtype="step",
                    linewidth=2, color=c, label=name)
        for t, c in thr:
            ax.axvline(t, color=c, linestyle="--", linewidth=1.3)
        if logx:
            ax.set_xscale("log")
        if col == "sat_frac":
            ax.set_yscale("log")
            ax.set_ylabel("Share of images (log)")
        if col == "sat_frac":
            ax.set_ylim(1e-5, 1.5)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:g}%"))
        else:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Share of images")
    axes[0].legend(loc="upper right")
    fig.subplots_adjust(top=0.8)
    return save(fig, "07_image_quality_distributions.png")


def fig_flag_counts(q: pd.DataFrame) -> str:
    cohorts = [("EAM train", (q.dataset == "EAM") & (q.split == "train")),
               ("EAM val", (q.dataset == "EAM") & (q.split == "val")),
               ("EAM test", (q.dataset == "EAM") & (q.split == "test")),
               ("IDRiD (all)", q.dataset == "IDRiD")]
    rows = [d for _, _, d in FLAGS] + ["Total unusable", "Total poor", "Total flagged"]
    m = np.zeros((len(rows), len(cohorts)), int)
    n = np.array([mask.sum() for _, mask in cohorts])
    for j, (_, mask) in enumerate(cohorts):
        d = q[mask]
        for k, (name, _, _) in enumerate(FLAGS):
            m[k, j] = (d.flag == name).sum()
        m[5, j] = (d.tier == "unusable").sum()
        m[6, j] = (d.tier == "poor").sum()
        m[7, j] = (d.tier != "ok").sum()
    fig, ax = plt.subplots(figsize=(12, 5.6))
    title(fig, "Unusable and poor-quality images per cohort",
          "Count and share of the cohort. Each image counts once, under its first matching flag (top to "
          "bottom). Flags are heuristic thresholds, checked visually; 'poor' includes borderline gradable images.")
    share = m / n
    ax.imshow(np.where(m > 0, np.log1p(m), 0), cmap=SEQ, aspect="auto", vmin=0, vmax=np.log1p(m).max() * 1.15)
    for i in range(len(rows)):
        for j in range(len(cohorts)):
            txt = f"{m[i, j]}  ({share[i, j]:.2%})" if m[i, j] else "0"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.5,
                    fontweight="bold" if i >= 5 else "normal",
                    color="white" if np.log1p(m[i, j]) > 0.62 * np.log1p(m).max() * 1.15 else INK)
    ax.set_xticks(range(len(cohorts)), [f"{c}\nn={fmt(k)}" for (c, _), k in zip(cohorts, n)])
    ax.xaxis.tick_top()
    tiers = [t for _, t, _ in FLAGS]
    ax.set_yticks(range(len(rows)), [f"{'UNUSABLE' if t == 'unusable' else 'poor'} · {r}" for r, t in zip(rows[:5], tiers)] + rows[5:])
    ax.axhline(4.5, color="white", linewidth=4)
    ax.axvline(2.5, color="white", linewidth=4)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(top=0.78)
    return save(fig, "08_unusable_images_per_cohort.png")


def fig_flag_grades(q: pd.DataFrame) -> str:
    e = q[(q.dataset == "EAM") & (q.tier != "ok")]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    title(fig, "Labels given to the flagged EAM images (all clean splits)",
          "Grade labels on images where the retina is barely or not visible. A black frame labelled Moderate "
          "or PDR is label noise the model is trained or scored on.")
    rows = [(f"{d}  (n={(e.flag == nm).sum()})", e[e.flag == nm].grade.value_counts().reindex(range(5), fill_value=0).values)
            for nm, _, d in FLAGS]
    for y, (lab, c) in enumerate(rows):
        left = 0
        for g in range(5):
            if c[g]:
                ax.barh(y, c[g], left=left, height=0.6, color=GRADE_COLORS[g], edgecolor="white",
                        linewidth=1.5)
                if c[g] >= 4:
                    ax.text(left + c[g] / 2, y, str(c[g]), ha="center", va="center", fontsize=8.5,
                            color=GRADE_TEXT[g])
            left += c[g]
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Images")
    ax.legend(handles=[matplotlib.patches.Patch(color=GRADE_COLORS[g], label=SHORT[g]) for g in range(5)],
              ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.subplots_adjust(top=0.74)
    return save(fig, "09_flagged_images_by_grade.png")


def thumb(path: Path, side=220, crop=False) -> Image.Image:
    img = Image.open(path)
    img.draft("RGB", (side * 3, side * 3))
    img = img.convert("RGB")
    if crop:
        img = crop_to_fundus(img)
    img.thumbnail((side, side))
    canvas = Image.new("RGB", (side, side), "black")
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def gallery(df: pd.DataFrame, name: str, head: str, sub: str, ncol=8, caption=None, crop=False,
            cap_lines=4) -> str:
    nrow = int(np.ceil(len(df) / ncol))
    cap_in = 0.17 * cap_lines + 0.1
    row_in = 2.0 + cap_in
    head_in = 0.85
    height = nrow * row_in + head_in
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(ncol * 2.05, 9), height))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), df.itertuples()):
        ax.imshow(thumb(r.path, crop=crop))
        ax.set_title(caption(r), fontsize=7.2, color=INK, loc="center", fontweight="normal")
    fig.text(0.005, 1 - 0.08 / height, head, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.005, 1 - 0.42 / height, sub, ha="left", va="top", fontsize=9.5, color=INK2)
    fig.subplots_adjust(top=1 - (head_in + cap_in) / height, bottom=0.01, left=0.005, right=0.995,
                        hspace=cap_in / 2.0, wspace=0.05)
    return save(fig, name)


def flag_caption(r) -> str:
    desc = {n: d.split(" (")[0] for n, _, d in FLAGS}[r.flag]
    pred = "" if pd.isna(getattr(r, "pred", np.nan)) else f"\nmodel: {SHORT[int(r.pred)]} ({r.pred_conf:.0%})"
    return f"{r.image_id} · {r.split}\nlabel: {SHORT[r.grade]}\n{desc}{pred}"


def fig_aug_example(prov: pd.DataFrame) -> str:
    d = prov[(prov.split == "train") & (prov.grade == 3) & (prov.source == "EyePACS")]
    key = d.groupby("source_key").size().sort_values(ascending=False).index[0]
    files = prov[prov.source_key == key].sort_values("aug")
    rows = []
    for r in files.itertuples():
        stem = f"{'GF-' if False else ''}{r.source_key}-600{'-' + r.aug if r.aug else ''}.jpg"
        rows.append({"path": EAM_ROOT / r.split / str(r.grade) / stem, "aug": r.aug or "original",
                     "split": r.split})
    df = pd.DataFrame(rows)
    return gallery(df, "10_example_offline_augmentations.png",
                   f"One photograph, {len(df)} files: offline augmentation in EAM (Severe NPDR, EyePACS)",
                   "Every copy keeps the original's label and sits in the same split folder, so the split counts this "
                   "photo several times. Titles are the dataset's filename suffixes (their meaning is not documented).",
                   ncol=len(df), caption=lambda r: r.aug, cap_lines=1)


def fig_examples_per_grade(clean: pd.DataFrame, idrid: pd.DataFrame) -> str:
    rng = np.random.default_rng(7)
    rows = []
    for g in range(5):
        c = clean[(clean.split == "test") & (clean.grade == g) & (clean.source == "EyePACS")]
        r = c.iloc[rng.integers(len(c))]
        rows.append({"path": EAM_ROOT / r.canonical_file, "cap": f"EAM test · {SHORT[g]}\n{r.image_id}"})
    for g in range(5):
        c = idrid[idrid.grade == g]
        r = c.iloc[rng.integers(len(c))]
        folder = "a. Training Set" if r.split == "train" else "b. Testing Set"
        rows.append({"path": IDRID_ROOT / "1. Original Images" / folder / f"{r.image}.jpg",
                     "cap": f"IDRiD · {SHORT[g]}\n{folder[:2]} {r.image}"})
    return gallery(pd.DataFrame(rows), "11_example_images_per_grade.png",
                   "Example images per grade: EAM clean test (top) vs IDRiD (bottom)",
                   "Random picks (seed 7). EAM images are pre-cropped 600×600 JPEGs from many cameras; IDRiD is "
                   "4288×2848 from one camera; both shown cropped to the fundus. a./b. = IDRiD folder (names repeat across folders).", ncol=5,
                   caption=lambda r: r.cap, crop=True, cap_lines=2)


# ------------------------------------------------------------------------------------------------
# Model predictions on flagged images
# ------------------------------------------------------------------------------------------------


def predict(paths: list[Path], model_dir: Path) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).to(dev).eval()
    t = json.loads((model_dir / "calibration.json").read_text()).get("temperature", 1.0)
    probs = []
    with torch.no_grad():
        for k in range(0, len(paths), 32):
            imgs = [Image.open(p).convert("RGB") for p in paths[k:k + 32]]
            pv = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
            probs.append(torch.softmax(model(pixel_values=pv).logits.float() / t, -1).cpu().numpy())
    return np.concatenate(probs)


# ------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/clean_v1_A_ce_512")
    ap.add_argument("--no-model", action="store_true", help="skip model predictions on flagged images")
    args = ap.parse_args(argv)
    style()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    prov, clean, idrid = load_provided(), load_clean(), load_idrid()
    q = add_flags(pd.read_csv(OUT / "image_quality.csv.gz"))
    q["path"] = [
        (EAM_ROOT / f) if ds == "EAM" else (IDRID_ROOT / "1. Original Images" / f)
        for ds, f in zip(q.dataset, q.file)
    ]

    flagged = q[q.tier != "ok"].copy()
    if not args.no_model and len(flagged):
        print(f"Predicting {len(flagged)} flagged images with {args.model_dir.name} ...")
        p = predict(list(flagged.path), args.model_dir)
        flagged["pred"] = p.argmax(1)
        flagged["pred_conf"] = p.max(1)
        for g in range(5):
            flagged[f"p{g}"] = p[:, g]
    order = {n: k for k, (n, _, _) in enumerate(FLAGS)}
    split_order = {"test": 0, "val": 1, "train": 2}
    flagged = flagged.sort_values(
        ["dataset", "split", "flag", "image_id"],
        key=lambda s: s.map(order) if s.name == "flag" else s.map(split_order) if s.name == "split" else s)
    cols = ["dataset", "split", "image_id", "source", "grade", "tier", "flag", "file", "mean_lum",
            "green_std", "sat_frac", "sharpness"] + [c for c in ("pred", "pred_conf", "p0", "p1", "p2", "p3", "p4") if c in flagged]
    flagged[cols].to_csv(OUT / "flagged_images.csv", index=False, float_format="%.4g")

    print("Figures ...")
    figs = [
        fig_provided_orig_vs_aug(prov),
        fig_aug_types(prov),
        fig_grade_mix(prov, clean, idrid),
        fig_clean_split(clean),
        fig_clean_composition(clean),
        fig_idrid(idrid),
        fig_quality_hist(q),
        fig_flag_counts(q),
        fig_flag_grades(q),
        fig_aug_example(prov),
        fig_examples_per_grade(clean, idrid),
    ]
    test_flag = flagged[(flagged.dataset == "EAM") & (flagged.split == "test")]
    figs.append(gallery(test_flag, "12_flagged_eam_test.png",
                        f"All {len(test_flag)} flagged images in the EAM clean test set (the best model's test set)",
                        "Label = ground truth; model = best model's (512 px, run A, 15 epochs) calibrated prediction "
                        "and confidence.", ncol=7, caption=flag_caption))
    unusable = flagged[(flagged.dataset == "EAM") & (flagged.tier == "unusable")]
    figs.append(gallery(unusable, "13_unusable_eam_all_splits.png",
                        f"All {len(unusable)} unusable EAM images (clean v1, all splits)",
                        "Black / near-black frames and fully washed-out photos: no retina can be assessed, yet each "
                        "carries a grade label.", ncol=9, caption=flag_caption))
    qi = q[q.dataset == "IDRiD"]
    worst = pd.concat([qi.nsmallest(5, "mean_lum"), qi.nsmallest(5, "sharpness")]).drop_duplicates("file")
    figs.append(gallery(worst, "14_idrid_lowest_quality.png",
                        "IDRiD: the darkest and least sharp images are still gradable",
                        f"The 5 darkest and 5 least sharp of all 516 images ({len(worst)} distinct; same measures as EAM). None reaches "
                        "a flag threshold. a./b. = IDRiD folder (file names repeat across the two folders).",
                        ncol=len(worst),
                        caption=lambda r: f"{r.file[:2]} {r.image_id} · {SHORT[r.grade]}\nbright {r.mean_lum:.0f} · sharp {r.sharpness:.0f}",
                        crop=True, cap_lines=2))

    # ---- summary JSON ----
    def gc(s):
        return {int(g): int(v) for g, v in s.value_counts().reindex(range(5), fill_value=0).items()}
    summary = {
        "provided": {
            s: {"files": gc(d.grade), "originals": gc(d[d.aug == ""].grade),
                "augmented": gc(d[d.aug != ""].grade), "gf_files": int(d.gf.sum())}
            for s, d in list(prov.groupby("split")) + [("all", prov)]
        },
        "augmentation_codes": {k: int(v) for k, v in prov[prov.aug != ""].aug.value_counts().items()},
        "clean_v1": {
            s: {"images": gc(d.grade), "patients": int(d.patient_id.nunique()),
                "sources": {k: int(v) for k, v in d.source.value_counts().items()},
                "eyes": {k: int(v) for k, v in d.eye.value_counts().items()}}
            for s, d in clean.groupby("split")
        },
        "clean_v1_grade_by_source": {src: gc(d.grade) for src, d in clean.groupby("source")},
        "idrid": {
            s: {"grade": gc(d.grade), "dme": {int(k): int(v) for k, v in d.dme.value_counts().sort_index().items()}}
            for s, d in [("all", idrid)]
        },
        "quality_flags": {
            key: {"n": int(len(d)), **{n: int((d.flag == n).sum()) for n, _, _ in FLAGS},
                  "unusable": int((d.tier == "unusable").sum()), "poor": int((d.tier == "poor").sum())}
            for key, d in [(f"EAM_{s}", d) for s, d in q[q.dataset == "EAM"].groupby("split")]
            + [("IDRiD_all", q[q.dataset == "IDRiD"])]
        },
        "age_available": False,
        "figures": figs,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"  wrote {(OUT / 'summary.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
