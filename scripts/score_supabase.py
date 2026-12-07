"""Score every image in the Supabase table with the selected model and write predictions back.

Run it once after the upload so the image list in the UI already shows model grades; the live
API is then only needed for new uploads or a re-score.

    --source storage   download each image from the bucket (the 1024-px copies the UI shows)
    --source local     read the original IDRiD files from --idrid-dir (the exact pipeline that
                       produced the validated IDRiD numbers)

At the end it prints QWK and referable sensitivity/specificity against IDRiD's grades. With
--source local and all 516 images this should reproduce eval_summary.json (IDRiD QWK 0.815 for
clean_v1_A_ce_512); --source storage shows how much the 1024-px copies change it.

Usage (GPU machine or Mac):
    python scripts/score_supabase.py --model-dir models/clean_v1_A_ce_512 --source local
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.upload_idrid_to_supabase import METADATA_CSV, load_catalog
from src.inference import Predictor, load_image_bytes
from src.metrics import N_CLASSES, confusion_counts, kappa_from_confusion
from src.supabase_io import (
    DEFAULT_BUCKET,
    DEFAULT_TABLE,
    download_image,
    get_client,
    prediction_row,
)


def fetch_rows(client, table: str, only_missing: bool) -> list[dict]:
    rows: list[dict] = []
    page = 1000
    start = 0
    while True:
        q = client.table(table).select("image_id,image_path,true_grade,pred_grade,predicted_at")
        if only_missing:
            q = q.is_("predicted_at", "null")
        batch = q.order("image_id").range(start, start + page - 1).execute().data
        rows.extend(batch)
        if len(batch) < page:
            return rows
        start += page


def summarise(true: list[int], pred: list[int | None]) -> str:
    pairs = [(t, p) for t, p in zip(true, pred) if t is not None and p is not None]
    if not pairs:
        return "No graded rows with a reference grade."
    t = np.array([a for a, _ in pairs])
    p = np.array([b for _, b in pairs])
    cm = confusion_counts(t, p, N_CLASSES)
    ref_t, ref_p = t >= 2, p >= 2
    sens = (ref_t & ref_p).sum() / max(ref_t.sum(), 1)
    spec = (~ref_t & ~ref_p).sum() / max((~ref_t).sum(), 1)
    return (
        f"n={len(pairs)}  accuracy={np.trace(cm) / cm.sum():.3f}  "
        f"QWK={kappa_from_confusion(cm, weights='quadratic'):.3f}  "
        f"referable sens={sens:.3f} spec={spec:.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/clean_v1_A_ce_512")
    ap.add_argument("--source", choices=["storage", "local"], default="storage")
    ap.add_argument("--idrid-dir", type=Path, default=ROOT / "data/idrid")
    ap.add_argument("--metadata-csv", type=Path, default=METADATA_CSV)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--only-missing", action="store_true", help="skip rows already scored")
    ap.add_argument("--dry-run", action="store_true", help="score and print, do not write")
    args = ap.parse_args(argv)

    client = get_client()
    predictor = Predictor.load(args.model_dir, device=args.device)
    print(f"Model {predictor.model_version} on {predictor.device}, T={predictor.temperature:.3f}")

    rows = fetch_rows(client, args.table, args.only_missing)
    print(f"{len(rows)} rows to score from '{args.table}' (source: {args.source}).")
    local = {}
    if args.source == "local":
        local = {r["image_id"]: r["file_path"] for r in load_catalog(args.idrid_dir, args.metadata_csv)}

    true, pred = [], []
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        images = []
        for r in chunk:
            if args.source == "local":
                with open(local[r["image_id"]], "rb") as f:
                    images.append(load_image_bytes(f.read()))
            else:
                images.append(load_image_bytes(download_image(client, r["image_path"], args.bucket)))
        for r, p in zip(chunk, predictor.predict_batch(images)):
            true.append(r.get("true_grade"))
            pred.append(p["pred_grade"])
            if not args.dry_run:
                client.table(args.table).update(prediction_row(p)).eq(
                    "image_id", r["image_id"]
                ).execute()
        print(f"  {min(start + args.batch_size, len(rows))}/{len(rows)} scored")

    ungradable = sum(p is None for p in pred)
    print(f"Ungradable (quality gate): {ungradable}")
    print("Agreement with IDRiD reference grades: " + summarise(true, pred))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
