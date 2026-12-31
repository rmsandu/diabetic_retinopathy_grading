"""Build the data of the public GitHub Pages demo (no server: see frontend/src/lib/static-demo.ts).

The demo shows the same photos as the workbench import (scripts/import_idrid_to_db.py): the 510
unique IDRiD photos, resized to 1024 px, plus the 2 quality-gate examples made from IDRiD photos
buried in noise. The 2 black example frames are left out: they come from EAM (EyePACS-derived
Kaggle data), which may not be redistributed. IDRiD is CC BY 4.0 (Porwal et al., 2018).

Two steps, because the model weights are not in git:

  --score   once per model, on a machine with the weights: runs the model on every photo, as
            the import job does, and writes frontend/static-demo/demo.json (case metadata, AI
            scores, IDRiD reference grades, source checksums). Commit that file.
  (default) in the Pages workflow (deploy/build_pages.sh): writes the resized photos to
            OUT/demo/images/ and copies demo.json to OUT/demo/, after checking that the
            downloaded photos are byte for byte the ones demo.json was scored on.

    python scripts/download_data.py --dataset idrid --data-dir data   # IDRiD from Zenodo
    python scripts/build_pages_demo.py --score                        # needs the weights
    python scripts/build_pages_demo.py --out frontend/dist/client     # photos + demo.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.idrid_catalog import (
    METADATA_CSV,
    drop_content_duplicates,
    file_sha256,
    load_catalog,
    resize_jpeg,
)
from src import quality_examples

DEMO_JSON = ROOT / "frontend/static-demo/demo.json"
MAX_SIDE = 1024  # as the workbench import


def demo_photos(idrid_dir: Path, metadata_csv: Path = METADATA_CSV) -> list[dict]:
    """One dict per demo photo: the case as the UI reads it, its reference grade (IDRiD photos
    only), its path under demo/, and how to get the model input and the shown JPEG."""
    records = load_catalog(idrid_dir, metadata_csv)
    for r in records:
        r["source_sha256"] = file_sha256(r["file_path"])
    records, _ = drop_content_duplicates(records)
    photos = []
    for r in records:
        photos.append({
            "case": {
                "imageId": r["image_id"], "patientId": r["patient_id"],
                "eye": r["eye"] if r["eye"] in ("left", "right") else "unknown", "age": r["age"],
                "patientIdSynthetic": r["patient_id_synthetic"], "ageSynthetic": r["age_synthetic"],
                "split": "external_test", "image": f"images/{r['image_path']}",
                "sourceSha256": r["source_sha256"],
            },
            "reference": {"imageId": r["image_id"], "drGrade": r["true_grade"], "dmeRisk": r["dme_grade"]},
            "model_input": lambda r=r: Path(r["file_path"]).read_bytes(),  # the original, as the import
            "jpeg": lambda r=r: resize_jpeg(r["file_path"], MAX_SIDE)[0],
        })
    no_eam = ROOT / "data/does-not-exist"  # the black frames are not part of the public demo
    for ex in quality_examples.load_manifest():
        if ex["origin_dataset"] != "IDRiD":
            continue
        row = quality_examples.example_row(ex, no_eam, idrid_dir, metadata_csv)
        photos.append({
            "case": {
                "imageId": row["image_id"], "patientId": row["patient_id"],
                "eye": row["eye"] if row["eye"] in ("left", "right") else "unknown", "age": None,
                "patientIdSynthetic": True, "ageSynthetic": False,
                # the IDRiD original it is made from: the noisy JPEG itself is generated again on every
                # build, and its bytes depend on the Pillow and numpy versions
                "image": f"images/{row['image_path']}",
                "sourceSha256": file_sha256(Path(idrid_dir) / quality_examples.IDRID_IMAGES
                                            / ex["origin_folder"] / f"{ex['origin_image']}.jpg"),
            },
            "reference": None,  # not a real case: no ground truth
            "model_input": lambda row=row: row["data"],
            "jpeg": lambda row=row: row["data"],
        })
    return sorted(photos, key=lambda p: p["case"]["imageId"])


def score_json(image_id: str, pred: dict) -> dict:
    """The AI score in the shape of api/data.py score_json."""
    quality = pred.get("quality") or {}
    return {
        "imageId": image_id, "grade": pred["pred_grade"], "confidence": pred["confidence"],
        "modelVersion": pred["model_version"], "status": pred["status"],
        "pReferable": pred["p_referable"], "uncertain": pred["uncertain"],
        "probabilities": pred["probabilities"], "qualityTier": quality.get("tier"),
        "qualityReason": quality.get("reason"),
    }


def build_scores(photos: list[dict], model_dir: Path, device: str, out: Path) -> dict:
    import numpy as np

    from scripts.import_idrid_to_db import agreement
    from src.inference import Predictor, load_image_bytes

    predictor = Predictor.load(model_dir, device=device)
    print(f"Scoring {len(photos)} photos with {predictor.model_version} on {predictor.device}")
    scores, true, pred = {}, [], []
    for i, p in enumerate(photos, 1):
        image_id = p["case"]["imageId"]
        result = predictor.predict(load_image_bytes(p["model_input"]()))
        scores[image_id] = score_json(image_id, result)
        if p["reference"] and result["pred_grade"] is not None:
            true.append(p["reference"]["drGrade"])
            pred.append(result["pred_grade"])
        if i % 100 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)}")
    bundle = {
        "modelVersion": predictor.model_version,
        "generatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "IDRiD Disease Grading (Porwal et al. 2018, CC BY 4.0, Zenodo 17219542)",
        "cases": [p["case"] for p in photos],
        "aiScores": scores,
        "reference": {p["case"]["imageId"]: p["reference"] for p in photos if p["reference"]},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=1) + "\n")
    a = agreement(np.array(true), np.array(pred))
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KiB). AI vs IDRiD on {a['n']} photos: "
          f"accuracy {a['accuracy']:.3f}, QWK {a['qwk']:.3f}, referable sens "
          f"{a['referable_sensitivity']:.3f} spec {a['referable_specificity']:.3f}")
    return bundle


def write_site_data(photos: list[dict], demo_json: Path, out: Path) -> None:
    """Photos and demo.json into OUT/demo/, refusing photos demo.json was not scored on."""
    bundle = json.loads(demo_json.read_text())
    want = {c["imageId"]: c for c in bundle["cases"]}
    have = {p["case"]["imageId"]: p for p in photos}
    if set(want) != set(have):
        raise SystemExit(f"demo.json and the photos differ: only in demo.json {sorted(set(want) - set(have))[:5]}, "
                         f"only here {sorted(set(have) - set(want))[:5]}. Re-run with --score.")
    for image_id, case in want.items():
        if case["sourceSha256"] != have[image_id]["case"]["sourceSha256"]:
            raise SystemExit(f"{image_id}: the photo differs from the one demo.json was scored on.")
    site = out / "demo"
    shutil.rmtree(site, ignore_errors=True)
    for p in photos:
        dest = site / p["case"]["image"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p["jpeg"]())
    shutil.copyfile(demo_json, site / "demo.json")
    size = sum(f.stat().st_size for f in site.rglob("*") if f.is_file()) / 2**20
    print(f"Demo data in {site}: {len(photos)} photos and demo.json, {size:.0f} MiB")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--idrid-dir", type=Path, default=ROOT / "data/idrid")
    ap.add_argument("--metadata-csv", type=Path, default=METADATA_CSV)
    ap.add_argument("--demo-json", type=Path, default=DEMO_JSON)
    ap.add_argument("--score", action="store_true", help="recompute demo.json (needs the weights)")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/clean_v1_A_ce_512")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, help="site folder to put demo/ into (the built web UI)")
    args = ap.parse_args(argv)
    if not args.score and not args.out:
        ap.error("give --score, --out, or both")

    photos = demo_photos(args.idrid_dir, args.metadata_csv)
    if args.score:
        build_scores(photos, args.model_dir, args.device, args.demo_json)
    if args.out:
        write_site_data(photos, args.demo_json, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
