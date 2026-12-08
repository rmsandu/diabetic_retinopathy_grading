"""Build the IDRiD metadata table: image id, patient id, eye and age (partly SYNTHETIC).

IDRiD Disease Grading publishes only the image, the DR grade and the macular-edema risk. This script
adds, for each of the 516 images:

  image_id    IDRID-I-0001 ... : stable id. Needed because file names repeat across the two IDRiD
              folders (IDRiD_001.jpg exists in both and they are different photos).
  patient_id  IDRID-P-0001 ... : SYNTHETIC. The true patient of each image is unknown, so every image is
              treated as a different patient (same assumption as for APTOS in the EAM registry).
  eye         left / right: DERIVED from the image, not synthetic. The optic disc lies on the nasal side,
              which in a standard (non-inverted) fundus photograph is the image's right side for a right
              eye. The disc is found as the brightest smoothed spot left or right of the centre and
              cross-checked against the macula (darkest central spot), which lies on the opposite side.
              All 516 detections were reviewed on contact sheets; the 4 detector errors (bright lesions
              taken for the disc) are fixed in EYE_OVERRIDES below.
  age         SYNTHETIC: integer years drawn from Normal(55, 10) clipped to [25, 80], seed 42, independent
              of grade. This is an assumption for demos and pipeline tests, NOT IDRiD data: never report
              these ages as the cohort's demographics or use them in an analysis.

Output (committed, frozen like the EAM split files):
  data/splits/idrid/idrid_metadata_synthetic_v1.csv
  data/splits/idrid/SHA256SUMS

Usage:
  .venv/bin/python scripts/build_idrid_metadata.py            # build (refuses to overwrite v1)
  .venv/bin/python scripts/build_idrid_metadata.py --verify   # rebuild in memory, compare byte for byte
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clean_split import crop_to_fundus  # noqa: E402

IDRID_ROOT = ROOT / "data/idrid/B. Disease Grading"
OUT_DIR = ROOT / "data/splits/idrid"
OUT_NAME = "idrid_metadata_synthetic_v1.csv"
FOLDERS = (
    ("a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"),
    ("b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv"),
)
SEED = 42
AGE_MEAN, AGE_SD, AGE_MIN, AGE_MAX = 55.0, 10.0, 25, 80
SIDE = 256

# Detector errors found in the visual review: a bright lesion was taken for the optic disc.
EYE_OVERRIDES: dict[tuple[str, str], str] = {
    ("a. Training Set", "IDRiD_077"): "left",  # large exudate cluster right of centre
    ("a. Training Set", "IDRiD_081"): "left",  # large bright lesion over the macula
    ("a. Training Set", "IDRiD_115"): "left",  # exudate cluster below the macula
    ("b. Testing Set", "IDRiD_102"): "left",  # exudate cluster right of centre
}

COLUMNS = [
    "image_id", "patient_id", "eye", "age",
    "source_folder", "source_image", "dr_grade", "dme_risk",
    "eye_method", "patient_id_synthetic", "age_synthetic",
]


def detect_eye(path: str) -> tuple[str, bool]:
    """Return (eye, macula_agrees) from the optic-disc position."""
    img = Image.open(path)
    img.draft("RGB", (1100, 1100))
    img = crop_to_fundus(img.convert("RGB"), 15)
    a = cv2.resize(np.asarray(img), (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = a.mean(axis=2)
    mask = cv2.erode((gray > 15).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    c = SIDE / 2
    disc = cv2.GaussianBlur(gray, (0, 0), 8)
    disc[~((np.abs(yy - c) < 0.3 * SIDE) & (np.abs(xx - c) > 0.12 * SIDE) & mask)] = 0
    _, dx = np.unravel_index(disc.argmax(), disc.shape)
    mac = cv2.GaussianBlur(gray, (0, 0), 6)
    mac[~((np.abs(yy - c) < 0.2 * SIDE) & (np.abs(xx - c) < 0.25 * SIDE) & mask)] = 1e9
    _, mx = np.unravel_index(mac.argmin(), mac.shape)
    eye = "right" if dx > c else "left"
    return eye, bool((dx > mx) == (dx > c))


def build(workers: int) -> tuple[bytes, dict]:
    rows = []
    for folder, csv in FOLDERS:
        lab = pd.read_csv(IDRID_ROOT / "2. Groundtruths" / csv).iloc[:, :3].dropna()
        lab.columns = ["image", "grade", "dme"]
        for r in lab.itertuples():
            name = str(r.image).strip()
            rows.append({"source_folder": folder, "source_image": name, "dr_grade": int(r.grade),
                         "dme_risk": int(r.dme)})
    df = pd.DataFrame(rows).sort_values(["source_folder", "source_image"]).reset_index(drop=True)
    if len(df) != 516:
        raise ValueError(f"Expected 516 IDRiD images, found {len(df)}")
    paths = [str(IDRID_ROOT / "1. Original Images" / f / f"{n}.jpg")
             for f, n in zip(df.source_folder, df.source_image)]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} IDRiD images missing, e.g. {missing[0]}")

    with Pool(workers) as pool:
        det = pool.map(detect_eye, paths)
    df["eye"] = [e for e, _ in det]
    df["eye_method"] = "auto_optic_disc"
    for (folder, name), eye in EYE_OVERRIDES.items():
        hit = (df.source_folder == folder) & (df.source_image == name)
        if hit.sum() != 1:
            raise ValueError(f"Override {folder}/{name} matches {hit.sum()} rows")
        df.loc[hit, ["eye", "eye_method"]] = [eye, "manual_review"]

    n = len(df)
    df["image_id"] = [f"IDRID-I-{i:04d}" for i in range(1, n + 1)]
    df["patient_id"] = [f"IDRID-P-{i:04d}" for i in range(1, n + 1)]
    rng = np.random.default_rng(SEED)
    df["age"] = np.clip(np.rint(rng.normal(AGE_MEAN, AGE_SD, n)), AGE_MIN, AGE_MAX).astype(int)
    df["patient_id_synthetic"] = True
    df["age_synthetic"] = True

    buf = io.StringIO()
    df[COLUMNS].to_csv(buf, index=False, lineterminator="\n")
    stats = {
        "images": n,
        "eye": df.eye.value_counts().to_dict(),
        "eye_overrides": len(EYE_OVERRIDES),
        "macula_disagreements": int(sum(not a for _, a in det)),
        "age": df.age.describe().round(1).to_dict(),
    }
    return buf.getvalue().encode(), stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true", help="rebuild and compare with the committed file")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)

    data, stats = build(args.workers)
    out = OUT_DIR / OUT_NAME
    if args.verify:
        if not out.exists():
            print(f"[FAIL] {out} does not exist")
            return 1
        same = out.read_bytes() == data
        print(f"[{'OK' if same else 'FAIL'}] rebuild {'matches' if same else 'differs from'} {out.relative_to(ROOT)}")
        return 0 if same else 1
    if out.exists():
        print(f"[ERROR] {out.relative_to(ROOT)} exists and is frozen; use --verify, or bump the version.")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    (OUT_DIR / "SHA256SUMS").write_text(f"{hashlib.sha256(data).hexdigest()}  {OUT_NAME}\n")
    print(f"Wrote {out.relative_to(ROOT)} and SHA256SUMS")
    print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
