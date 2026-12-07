"""Image-quality scan of the EAM canonical images and IDRiD.

Computes simple, explainable per-image quality measures (no learned model) and writes them to
`reports/data_overview/image_quality.csv.gz`. The flags and thresholds are applied in
`scripts/data_overview.py`, so they can be tuned without re-scanning.

Measures (computed after cropping to the fundus and resizing to 512 px):
  fov_frac      share of pixels brighter than the black background (gray > 15) in the full frame
  max_lum       99.9th percentile of gray in the full frame (all-black frames stay < ~20)
  mean_lum      mean gray inside the fundus disc
  green_std     contrast: std of the green channel inside the (eroded) disc
  sat_frac      share of disc pixels with gray >= 245 (over-exposure / flare)
  sharpness     variance of the Laplacian of the green channel inside the disc (blur)
  noise_sigma   pixel-noise estimate (Immerkaer 1996) of the green channel inside the disc

Usage:
  .venv/bin/python scripts/image_quality_scan.py [--workers 20]
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EAM_ROOT = ROOT / "data/eam/augmented_resized_V2"
IDRID_ROOT = ROOT / "data/idrid/B. Disease Grading"
OUT = ROOT / "reports/data_overview/image_quality.csv.gz"
SIDE = 512
BG_THRESHOLD = 15


def measure(path: str) -> dict:
    img = Image.open(path)
    img.draft("RGB", (1100, 1100))  # fast JPEG downscale for the 4288x2848 IDRiD photos
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask_full = gray > BG_THRESHOLD
    out = {
        "fov_frac": float(mask_full.mean()),
        "max_lum": float(np.percentile(gray, 99.9)),
    }
    if mask_full.sum() < 100:
        return out | {"mean_lum": float(gray.mean()), "green_std": 0.0, "sat_frac": 0.0,
                      "sharpness": 0.0, "noise_sigma": 0.0}
    rows = np.where(mask_full.any(axis=1))[0]
    cols = np.where(mask_full.any(axis=0))[0]
    crop = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    crop = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    g = crop[..., 1]
    gr = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    disc = gr > BG_THRESHOLD
    inner = cv2.erode(disc.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if inner.sum() < 100:
        inner = disc
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3)
    # Immerkaer (1996) fast noise estimate: a 3x3 kernel that cancels smooth structure.
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    resid = np.abs(cv2.filter2D(g.astype(np.float32), cv2.CV_32F, k))
    return out | {
        "mean_lum": float(gr[disc].mean()),
        "green_std": float(g[inner].std()),
        "sat_frac": float((gr[disc] >= 245).mean()),
        "sharpness": float(lap[inner].var()),
        "noise_sigma": float(np.sqrt(np.pi / 2) / 6 * resid[inner].mean()),
    }


def _job(item):
    key, path = item
    try:
        return key | measure(path) | {"error": ""}
    except Exception as exc:  # noqa: BLE001 - a corrupt file is itself a finding
        return key | {"error": repr(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args(argv)

    reg = pd.read_csv(ROOT / "data/splits/eam_id_registry.csv.gz")
    split = pd.read_csv(ROOT / "data/splits/eam_clean_v1.csv.gz")[["image_id", "split"]]
    reg = reg[reg.status == "active"].merge(split, on="image_id")
    items = [
        ({"dataset": "EAM", "image_id": r.image_id, "source": r.source, "grade": int(r.grade),
          "split": r.split, "file": r.canonical_file},
         str(EAM_ROOT / r.canonical_file))
        for r in reg.itertuples()
    ]
    gt = IDRID_ROOT / "2. Groundtruths"
    for part, csv, folder in (
        ("train", "a. IDRiD_Disease Grading_Training Labels.csv", "a. Training Set"),
        ("test", "b. IDRiD_Disease Grading_Testing Labels.csv", "b. Testing Set"),
    ):
        lab = pd.read_csv(gt / csv).iloc[:, :3]
        lab.columns = ["image", "grade", "dme"]
        for r in lab.dropna().itertuples():
            name = str(r.image).strip()
            items.append((
                {"dataset": "IDRiD", "image_id": name, "source": "IDRiD", "grade": int(r.grade),
                 "split": part, "file": f"{folder}/{name}.jpg", "dme": int(r.dme)},
                str(IDRID_ROOT / "1. Original Images" / folder / f"{name}.jpg"),
            ))
    print(f"Scanning {len(items):,} images with {args.workers} workers ...", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(_job, items, chunksize=64)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(df):,} rows, {int((df.error != '').sum())} read errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
