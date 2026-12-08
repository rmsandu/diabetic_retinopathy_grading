"""How the served model behaves on IDRiD photos made noisier, blurrier or darker.

Notes: docs/noise_failure_mode.md (noise, blur, darkness).

For each of the 510 distinct IDRiD photos (the 6 byte-identical copies are counted once) and each
level of one corruption:
  1. resize to 1024 px (LANCZOS), as the copies stored for serving;
  2. corrupt it:
       noise  Gaussian N(0, sigma) per pixel and channel, clipped; seed = image index * 1000 + sigma
       blur   Gaussian blur with the given radius (px at 1024 px; PIL GaussianBlur)
       dark   every pixel multiplied by the given factor (an under-exposed photo)
  3. encode as JPEG q92 and decode again (what the API receives);
  4. measure the quality gate (src/quality_gate.py) and run the model with the gate OFF, so the
     model's own behaviour is visible at every level; the gate's decision is recorded next to it.

Outputs in reports/robustness/<corruption>/:
  predictions.csv.gz  one row per image and level: measures, gate decision, probabilities
  summary.json        per-level metrics (QWK, referable sensitivity/specificity, share called No DR,
                      confidence, app uncertainty flag, share refused / warned by the gate) and the
                      share called No DR per reference grade
  model_vs_<corruption>.png

Usage (GPU machine, ~5 min per corruption on a 4090):
  .venv/bin/python scripts/corruption_robustness.py noise blur dark [--model-dir models/clean_v1_A_ce_512]
  .venv/bin/python scripts/corruption_robustness.py blur --figure-only     # redraw from summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import quality_gate as qg
from src.calibration import assess_uncertainty
from src.constants import ICDR_LABELS
from src.metrics import N_CLASSES, confusion_counts, kappa_from_confusion

IDRID_IMAGES = ROOT / "data/idrid/B. Disease Grading/1. Original Images"
METADATA = ROOT / "data/splits/idrid/idrid_metadata_synthetic_v1.csv"
QUALITY_SCAN = ROOT / "reports/data_overview/image_quality.csv.gz"
OUT_ROOT = ROOT / "reports/robustness"
MAX_SIDE = 1024


def _noise(base: np.ndarray, level: float, k: int) -> np.ndarray:
    return base + np.random.default_rng(k * 1000 + int(level)).normal(0, level, base.shape)


def _blur(base: np.ndarray, level: float, k: int) -> np.ndarray:
    img = Image.fromarray(base.astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(level)), np.float32)


def _dark(base: np.ndarray, level: float, k: int) -> np.ndarray:
    return base * level


# baseline = the level with no corruption; lines = gate thresholds (value, label, tier)
CORRUPTIONS = {
    "noise": {
        "apply": _noise, "baseline": 0, "levels": (0, 5, 10, 15, 20, 30, 40, 60, 80, 110, 150),
        "level_name": "sigma added", "measure": "noise_sigma", "log": True, "worse": "higher",
        "xlabel": "Measured pixel noise at 512 px (log scale; the gate's noise_sigma)",
        "lines": [(qg.NOISY_WARNING_SIGMA, "warning\nfrom 3", "poor"), (qg.NOISY_SIGMA, "refused\nfrom 8", "unusable")],
        "title": "More noise, more 'No DR', more confidence", "done": "made noisier",
    },
    "blur": {
        "apply": _blur, "baseline": 0, "levels": (0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12),
        "level_name": "blur radius in px", "measure": "sharpness", "log": True, "worse": "lower",
        "xlabel": "Measured sharpness at 512 px (log scale; the gate's Laplacian variance; blurrier to the right)",
        "lines": [(qg.BLURRY_SHARPNESS, "warning\nbelow 16", "poor")],
        "title": "More blur, more 'No DR'", "done": "blurred",
    },
    "dark": {
        "apply": _dark, "baseline": 1.0, "levels": (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1),
        "level_name": "brightness factor", "measure": "mean_lum", "log": False, "worse": "lower",
        "xlabel": "Measured mean brightness of the fundus disc (0-255; the gate's mean_lum; darker to the right)",
        "lines": [(qg.DARK_MEAN_LUM, "warning\nbelow 22", "poor"), (qg.BLACK_MEAN_LUM, "refused\nbelow 18", "unusable")],
        "title": "Only very dark photos drift to 'No DR'", "done": "darkened",
    },
}


def unique_images() -> pd.DataFrame:
    meta = pd.read_csv(METADATA)
    meta["path"] = [str(IDRID_IMAGES / f / f"{n}.jpg") for f, n in zip(meta.source_folder, meta.source_image)]
    meta["sha"] = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in meta.path]
    return meta.drop_duplicates("sha").reset_index(drop=True)  # keeps the first image_id per photo


def variants(job: tuple[int, str], corruption: str) -> list[dict]:
    """All levels of one photo: JPEG bytes + quality-gate result."""
    spec = CORRUPTIONS[corruption]
    k, path = job
    with Image.open(path) as im:
        img = im.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    base = np.asarray(img, np.float32)
    out = []
    for level in spec["levels"]:
        a = base if level == spec["baseline"] else spec["apply"](base, level, k)
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
        gate = qg.assess(buf.getvalue())
        out.append({"level": level, "jpeg": buf.getvalue(), "gate_tier": gate["tier"],
                    "gate_flags": ",".join(gate["flags"]), **gate["measures"]})
    return out


def referable_rates(t: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    rt, rp = t >= 2, p >= 2
    return float((rt & rp).sum() / max(rt.sum(), 1)), float((~rt & ~rp).sum() / max((~rt).sum(), 1))


def summarise(df: pd.DataFrame, corruption: str) -> list[dict]:
    spec = CORRUPTIONS[corruption]
    m = spec["measure"]
    clean = df[df.level == spec["baseline"]].set_index("image_id").pred
    rows = []
    for level in spec["levels"]:
        d = df[df.level == level]
        t, p = d.true_grade.to_numpy(), d.pred.to_numpy()
        cm = confusion_counts(t, p, N_CLASSES)
        sens, spec_ = referable_rates(t, p)
        dis = d[d.true_grade >= 1]
        flags = pd.Series([f for fs in d.gate_flags.fillna("") for f in fs.split(",") if f]).value_counts()
        rows.append({
            "level": level,
            "n": len(d),
            "measure_median": round(float(d[m].median()), 2),
            "measure_min": round(float(d[m].min()), 2),
            "measure_max": round(float(d[m].max()), 2),
            "refused_by_gate": round(float((d.gate_tier == "unusable").mean()), 4),
            "warned_by_gate": round(float((d.gate_tier == "poor").mean()), 4),
            "gate_flags": {k: round(v / len(d), 4) for k, v in flags.items()},
            "qwk": round(float(kappa_from_confusion(cm, weights="quadratic")), 4),
            "accuracy": round(float(np.trace(cm) / cm.sum()), 4),
            "same_grade_as_clean": round(float((p == clean.loc[d.image_id].to_numpy()).mean()), 4),
            "graded_lower": round(float((p < t).mean()), 4),
            "graded_higher": round(float((p > t).mean()), 4),
            "referable_sensitivity": round(sens, 4),
            "referable_specificity": round(spec_, 4),
            "called_no_dr": round(float((p == 0).mean()), 4),
            "diseased_called_no_dr": round(float((dis.pred == 0).mean()), 4),
            "median_confidence": round(float(d.confidence.median()), 4),
            "app_uncertain": round(float(d.uncertain.mean()), 4),
            "mean_p_referable": round(float(d.p_referable.mean()), 4),
            "mean_pred_grade": round(float(p.mean()), 3),
        })
    return rows


def real_photo_tail(measure: str, worse: str) -> tuple[float, int] | None:
    """Worst value among all real photos (EAM clean split + IDRiD), skipping the black frames."""
    if not QUALITY_SCAN.exists():
        return None
    q = qg.flag_frame(pd.read_csv(QUALITY_SCAN, usecols=["dataset", *qg.MEASURE_KEYS]))
    q = q[q.tier != "unusable"] if measure != "noise_sigma" else q
    v = q[measure]
    return (float(v.max() if worse == "higher" else v.quantile(0.001)), len(q))


def figure(summary: list[dict], corruption: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = CORRUPTIONS[corruption]
    s = pd.DataFrame(summary)
    x = s.measure_median.clip(lower=0.3)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    series = [  # (column, label, colour) - categorical palette order, text in ink colours
        ("called_no_dr", "Share of photos called No DR", "#257de0"),
        ("median_confidence", "Median confidence of the top grade", "#f47230"),
        ("referable_sensitivity", "Referable DR sensitivity", "#00b894"),
    ]
    for col, lab, c in series:
        ax.plot(x, s[col], color=c, linewidth=2, marker="o", markersize=6, label=lab)
    if spec["log"]:
        ax.set_xscale("log")
    lo, hi = float(x.min()), float(x.max())
    pad = (hi / lo) ** 0.06 if spec["log"] else (hi - lo) * 0.06
    xlim = (lo / pad, hi * pad) if spec["log"] else (lo - pad, hi + pad)
    tail = real_photo_tail(spec["measure"], spec["worse"])
    if tail is not None:
        bound, n = tail
        if spec["worse"] == "higher":
            ax.axvspan(xlim[0], bound, color="#efefef", zorder=0)
            note = f"range of all {n:,}\nreal photos (max {bound:.1f})"
        else:
            ax.axvspan(bound, xlim[1], color="#efefef", zorder=0)
            note = f"99.9% of {n:,} real\nphotos (above {bound:.0f})"
        ax.text(0.01, 0.03, note, transform=ax.transAxes, fontsize=9, color="#666666", va="bottom")
    two = len(spec["lines"]) == 2
    for j, (value, label, tier) in enumerate(spec["lines"]):
        colour = "#dc3c3d" if tier == "unusable" else "#e8a33d"
        ax.axvline(value, color=colour, linestyle="--", linewidth=1.3)
        # the milder threshold sits on the "good" side: push its label that way, the other away
        ha = "center" if not two else ("right" if j == 0 else "left")
        ax.annotate(label, (value, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0 if not two else
                    (-4 if j == 0 else 4), 4), textcoords="offset points", color="#191919", fontsize=8.5,
                    ha=ha, va="bottom")
    ax.set_xlim(*xlim)
    if spec["worse"] == "lower":
        ax.invert_xaxis()
    if spec["log"]:
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 3, 5)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(spec["xlabel"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=9)
    fig.suptitle(f"{spec['title']}: 510 IDRiD photos {spec['done']}", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905, f"Model clean_v1_A_ce_512, quality gate off. One point per {spec['level_name']} "
             "(applied at 1024 px, then JPEG q92). Dashed: the gate's thresholds.", fontsize=9, color="#666666")
    fig.subplots_adjust(top=0.78, right=0.97)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(corruption: str, predictor, meta: pd.DataFrame, workers: int, batch_size: int) -> None:
    from src.inference import load_image_bytes

    out_dir = OUT_ROOT / corruption
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = CORRUPTIONS[corruption]["levels"]
    print(f"{corruption}: {len(meta)} distinct IDRiD photos x {len(levels)} levels", flush=True)
    records = []
    with Pool(workers) as pool:
        jobs = list(enumerate(meta.path))
        for k, vs in enumerate(pool.imap(partial(variants, corruption=corruption), jobs, chunksize=2)):
            r = meta.iloc[k]
            for v in vs:
                records.append({"image_id": r.image_id, "true_grade": int(r.dr_grade), **v})
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(meta)} photos prepared", flush=True)
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        for rec, out in zip(chunk, predictor.predict_batch([load_image_bytes(r.pop("jpeg")) for r in chunk])):
            probs = np.array([out["probabilities"][lab] for lab in ICDR_LABELS.values()])
            uncertain, _ = assess_uncertainty(probs, predictor.max_prob_threshold, predictor.margin_threshold)
            rec |= {"pred": out["pred_grade"], "confidence": out["confidence"], "p_referable": out["p_referable"],
                    "uncertain": bool(uncertain), **{f"p{g}": float(probs[g]) for g in range(5)}}
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "predictions.csv.gz", index=False, float_format="%.5g")
    summary = summarise(df, corruption)
    by_grade = (df.assign(no_dr=df.pred == 0)
                .pivot_table(index="level", columns="true_grade", values="no_dr", aggfunc="mean").round(4))
    (out_dir / "summary.json").write_text(json.dumps({
        "corruption": corruption, "model_version": predictor.model_version, "images": len(meta),
        "levels": list(levels), "level_name": CORRUPTIONS[corruption]["level_name"],
        "measure": CORRUPTIONS[corruption]["measure"], "per_level": summary,
        "called_no_dr_by_true_grade": {str(lv): {int(g): float(v) for g, v in row.items()}
                                       for lv, row in by_grade.iterrows()},
    }, indent=2))
    figure(summary, corruption, out_dir / f"model_vs_{corruption}.png")
    cols = ["level", "measure_median", "refused_by_gate", "warned_by_gate", "qwk", "referable_sensitivity",
            "called_no_dr", "diseased_called_no_dr", "graded_lower", "graded_higher", "median_confidence",
            "app_uncertain"]
    print(pd.DataFrame(summary)[cols].to_string(index=False))
    print(by_grade.to_string(), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corruptions", nargs="+", choices=sorted(CORRUPTIONS))
    ap.add_argument("--figure-only", action="store_true", help="redraw the figures from summary.json")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/clean_v1_A_ce_512")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)
    if args.figure_only:
        for c in args.corruptions:
            d = OUT_ROOT / c
            figure(json.loads((d / "summary.json").read_text())["per_level"], c, d / f"model_vs_{c}.png")
        return 0

    from src.inference import Predictor

    meta = unique_images()
    predictor = Predictor.load(args.model_dir, quality_gate=False)
    for c in args.corruptions:
        run(c, predictor, meta, args.workers, args.batch_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
