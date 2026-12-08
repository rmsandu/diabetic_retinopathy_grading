"""Image-quality scan of the EAM canonical images and IDRiD.

Computes simple, explainable per-image quality measures (no learned model) and writes them to
`reports/data_overview/image_quality.csv.gz`. Measures, flags and thresholds are defined once in
src/quality_gate.py, the same code the app's quality gate runs before the model:
fov_frac, max_lum, mean_lum, green_std, sat_frac, sharpness, noise_sigma.
`scripts/data_overview.py` applies the flags to this file, so rules can change without re-scanning.

Usage:
  .venv/bin/python scripts/image_quality_scan.py [--workers 20]
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import quality_gate

EAM_ROOT = ROOT / "data/eam/augmented_resized_V2"
IDRID_ROOT = ROOT / "data/idrid/B. Disease Grading"
OUT = ROOT / "reports/data_overview/image_quality.csv.gz"


def measure(path: str) -> dict:
    return quality_gate.measure(quality_gate.load_rgb(path))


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
