"""Demo examples for the quality gate: 2 real black EAM frames and 2 IDRiD photos buried in noise.

They are imported next to the IDRiD images (scripts/import_idrid_to_db.py) as cases with
dataset = 'quality-example', so the demo shows what the app does with an unreadable photo: the gate
refuses it before the model runs, and no AI grade is given.

The list is frozen in data/splits/quality_examples/quality_examples_v1.csv:
  black  two EyePACS frames from the EAM clean split that are completely black (brightness ~2;
         EAM labels them No DR). Uploaded byte for byte.
  noisy  two IDRiD test photos graded PDR (grade 4), resized to 1024 px like the other uploads,
         plus seeded Gaussian noise (sigma 150 per channel, clipped), saved as JPEG q92. Lesions
         and vessels are no longer visible. Without the gate the model calls such images No DR at
         ~98% confidence. Rebuilt deterministically at upload time; not stored in git.
The examples carry no reference grade (true_grade null): a label on an unreadable image is noise.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/splits/quality_examples/quality_examples_v1.csv"
DATASET = "quality-example"
EAM_DIR = ROOT / "data/eam/augmented_resized_V2"
IDRID_IMAGES = Path("B. Disease Grading/1. Original Images")
MAX_SIDE = 1024
JPEG_QUALITY = 92


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    return pd.read_csv(path, dtype={"origin_folder": str, "origin_image": str}).to_dict("records")


def example_bytes(ex: dict, eam_dir: Path, idrid_dir: Path) -> bytes:
    """The JPEG uploaded for one manifest row."""
    if ex["kind"] == "black":
        return (Path(eam_dir) / ex["origin_folder"] / f"{ex['origin_image']}.jpg").read_bytes()
    if ex["kind"] == "noisy":
        src = Path(idrid_dir) / IDRID_IMAGES / ex["origin_folder"] / f"{ex['origin_image']}.jpg"
        with Image.open(src) as im:
            img = im.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        rng = np.random.default_rng(int(ex["seed"]))
        a = np.asarray(img, np.float32) + rng.normal(0, float(ex["noise_sigma"]), (img.height, img.width, 3))
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=JPEG_QUALITY)
        return buf.getvalue()
    raise ValueError(f"Unknown example kind {ex['kind']!r}")


def example_rows(eam_dir: Path, idrid_dir: Path, metadata_csv: Path, manifest: Path = MANIFEST) -> list[dict]:
    """Table rows for all examples. Raises FileNotFoundError when a source image is missing."""
    return [example_row(ex, eam_dir, idrid_dir, metadata_csv) for ex in load_manifest(manifest)]


def example_row(ex: dict, eam_dir: Path, idrid_dir: Path, metadata_csv: Path) -> dict:
    """Table row for one manifest entry, with its image bytes under "data".

    Raises FileNotFoundError when the source image is missing on this machine.
    """
    data = example_bytes(ex, eam_dir, idrid_dir)
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
    eye = None
    if ex["origin_dataset"] == "IDRiD":  # the noise hides the retina, not which eye it is
        meta = pd.read_csv(metadata_csv).set_index(["source_folder", "source_image"])
        eye = meta.loc[(ex["origin_folder"], ex["origin_image"]), "eye"]
    return {
        "image_id": ex["image_id"],
        "patient_id": "QC-P-" + ex["image_id"].removeprefix("QC-"),
        "dataset": DATASET,
        "source_folder": f"{ex['origin_dataset']} {ex['origin_folder']}",
        "source_image": ex["origin_image"],
        "eye": eye,
        "eye_method": "idrid_metadata" if eye else None,
        "age": None,
        "patient_id_synthetic": True,
        "age_synthetic": False,
        "true_grade": None,
        "dme_grade": None,
        "image_path": f"examples/{ex['image_id']}.jpg",
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "width": width,
        "height": height,
        "data": data,
    }
