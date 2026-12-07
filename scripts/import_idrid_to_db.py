"""Load IDRiD into the workbench SQL database (no cloud service involved).

For each of the 510 unique IDRiD photos (6 byte-identical pairs are dropped, see
upload_idrid_to_supabase.drop_content_duplicates):
  1. writes a JPEG copy (longest side --max-side, default 1024) to IMAGE_DIR/idrid/<image_id>.jpg,
  2. upserts a `cases` row with the frozen metadata (data/splits/idrid/idrid_metadata_synthetic_v1.csv:
     patient_id and age SYNTHETIC, eye derived from the optic disc, flags carried over),
  3. upserts the IDRiD reference grade into `ground_truth` (admin-only in the app),
  4. with --score: runs the model on the ORIGINAL file (the validated pipeline), stores the AI score
     and prints agreement with IDRiD (should match eval_summary.json for this model).

Re-running is safe (upserts). Usage, from the repo root:
    export DATABASE_URL=postgresql+psycopg://dr:dr@localhost:5432/dr   # or leave unset for SQLite
    export IMAGE_DIR=data/images
    python scripts/import_idrid_to_db.py                      # images + metadata + labels
    python scripts/import_idrid_to_db.py --score              # ... and AI scores (needs the weights)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.data import image_dir, store_score
from api.db import Case, GroundTruth, get_session, init_engine
from scripts.check_ai_scores import agreement
from scripts.upload_idrid_to_supabase import (
    METADATA_CSV,
    drop_content_duplicates,
    file_sha256,
    load_catalog,
    resize_jpeg,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--idrid-dir", type=Path, default=ROOT / "data/idrid")
    ap.add_argument("--metadata-csv", type=Path, default=METADATA_CSV)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    ap.add_argument("--score", action="store_true", help="also store AI scores (needs model weights)")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/clean_v1_A_ce_512")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    records = load_catalog(args.idrid_dir, args.metadata_csv)
    for r in records:
        r["source_sha256"] = file_sha256(r["file_path"])
    records, dropped = drop_content_duplicates(records)
    print(f"{len(records)} unique IDRiD photos; {len(dropped)} byte-identical copies left out:")
    for keep, drop in dropped:
        print(f"  {drop['image_id']} = {keep['image_id']}")
    if args.limit:
        records = records[: args.limit]

    init_engine()
    db = next(get_session())
    out_dir = image_dir()
    predictor = None
    if args.score:
        from src.inference import Predictor, load_image_bytes

        predictor = Predictor.load(args.model_dir, device=args.device)
        print(f"Scoring with {predictor.model_version} on {predictor.device}")

    true, pred = [], []
    for i, r in enumerate(records, 1):
        rel = Path("idrid") / f"{r['image_id']}.jpg"
        data, _, _ = resize_jpeg(r["file_path"], args.max_side)
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_bytes(data)
        db.merge(Case(
            image_id=r["image_id"], dataset="IDRiD", split="external_test", storage_path=rel.as_posix(),
            patient_id=r["patient_id"], eye=r["eye"], age=r["age"], eye_method=r["eye_method"],
            patient_id_synthetic=r["patient_id_synthetic"], age_synthetic=r["age_synthetic"],
            source_folder=r["source_folder"], source_image=r["source_image"],
            source_sha256=r["source_sha256"], is_sample=False,
        ))
        db.merge(GroundTruth(image_id=r["image_id"], dr_grade=r["true_grade"], dme_risk=r["dme_grade"]))
        if predictor is not None:
            with open(r["file_path"], "rb") as f:
                p = predictor.predict(load_image_bytes(f.read()))
            store_score(db, r["image_id"], p)
            if p["pred_grade"] is not None:
                true.append(r["true_grade"])
                pred.append(p["pred_grade"])
        db.commit()
        if i % 50 == 0 or i == len(records):
            print(f"  {i}/{len(records)} imported")

    print(f"Images in {out_dir.resolve()}; database {db.get_bind().url.render_as_string(hide_password=True)}")
    if pred:
        a = agreement(np.array(true), np.array(pred))
        print(f"AI vs IDRiD on {a['n']} photos: accuracy {a['accuracy']:.3f}, QWK {a['qwk']:.3f}, "
              f"referable sens {a['referable_sensitivity']:.3f} spec {a['referable_specificity']:.3f} "
              "(offline eval on all 516: QWK 0.815, sens 0.898, spec 0.943)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
