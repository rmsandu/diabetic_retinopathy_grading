"""Upload the IDRiD Disease Grading images + metadata to Supabase (Storage + Postgres), without duplicates.

What it does:
  1. joins IDRiD's grading CSVs (scripts/download_data.load_idrid_records, the evaluation's parser)
     with the frozen data/splits/idrid/idrid_metadata_synthetic_v1.csv: image_id, patient_id
     (SYNTHETIC), eye (DERIVED from the optic-disc side), age (SYNTHETIC), synthetic flags;
  2. drops content duplicates INSIDE IDRiD: 6 file pairs are byte-identical (e.g. a.IDRiD_118 and
     b.IDRiD_064), some with different grades. The first image_id is kept, the rest are listed;
  3. checks what is already in Supabase before writing anything (duplicate guard, see below);
  4. downsizes each photo (longest side --max-side, default 1024) and uploads it to
     <bucket>/idrid/<image_id>.jpg, then upserts its row. Images already uploaded with the same
     content are skipped unless --overwrite.

Duplicate guard (also runnable alone with --check):
  * table rows: two rows for the same IDRiD file (source_folder + source_image), the same content
    (source_sha256) or the same storage path, or a row for a dropped in-dataset duplicate;
  * storage objects outside the canonical idrid/<image_id>.jpg paths (e.g. uploaded by hand in the
    dashboard): each is downloaded and matched to the IDRiD originals by SHA-256 and by the vessel
    descriptor used for the EAM duplicate search (cosine >= 0.9, robust to resizing / JPEG
    re-encoding). Matches are duplicates; non-matching objects are listed and left alone.
  If a duplicate is found the upload stops. --remove-duplicates deletes the duplicate STORAGE
  objects (each path is printed); duplicate table rows are never deleted automatically, because
  deleting a row also deletes its reviews: the script prints the SQL instead.
  The database enforces the same rules with unique indexes (supabase/schema.sql).

Usage (run where data/idrid is, e.g. the 4090 or the Mac):
    export SUPABASE_URL=https://<ref>.supabase.co
    export SUPABASE_SERVICE_ROLE_KEY=...          # never commit this
    python scripts/upload_idrid_to_supabase.py --dry-run             # no network
    python scripts/upload_idrid_to_supabase.py --check               # report duplicates only
    python scripts/upload_idrid_to_supabase.py                       # upload (stops on duplicates)
    python scripts/upload_idrid_to_supabase.py --remove-duplicates   # delete duplicate objects, upload
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import load_idrid_records
from src.clean_split import vessel_descriptor
from src.supabase_io import DEFAULT_BUCKET, DEFAULT_TABLE, get_client

METADATA_CSV = ROOT / "data/splits/idrid/idrid_metadata_synthetic_v1.csv"
FOLDER_TO_SPLIT = {"a. Training Set": "train", "b. Testing Set": "test"}
FINGERPRINT_CACHE = ROOT / "data/cache/idrid_fingerprints.npz"  # optional, from build_clean_split
MATCH_SIMILARITY = 0.9
PAGE = 1000


def load_catalog(idrid_dir: Path, metadata_csv: Path = METADATA_CSV) -> list[dict]:
    """Join the frozen metadata table with the image files found by load_idrid_records.

    Each returned dict is one table row plus "file_path" (local original). Fails loudly if a
    metadata row has no image or the grades disagree, so a wrong join cannot reach the database.
    """
    meta = pd.read_csv(metadata_csv)
    files = {
        (r["split"], r["image_id"].split("_", 1)[1]): r for r in load_idrid_records(idrid_dir)
    }
    rows = []
    for m in meta.itertuples(index=False):
        key = (FOLDER_TO_SPLIT[m.source_folder], m.source_image)
        rec = files.get(key)
        if rec is None:
            raise FileNotFoundError(f"No image for {m.image_id} ({m.source_folder}/{m.source_image})")
        if int(rec["dr_grade"]) != int(m.dr_grade):
            raise ValueError(f"Grade mismatch for {m.image_id}: CSV {m.dr_grade}, IDRiD {rec['dr_grade']}")
        rows.append({
            "image_id": m.image_id,
            "patient_id": m.patient_id,
            "dataset": "IDRiD",
            "source_folder": m.source_folder,
            "source_image": m.source_image,
            "eye": m.eye,
            "eye_method": m.eye_method,
            "age": int(m.age),
            "patient_id_synthetic": bool(m.patient_id_synthetic),
            "age_synthetic": bool(m.age_synthetic),
            "true_grade": int(m.dr_grade),
            "dme_grade": int(m.dme_risk),
            "image_path": f"idrid/{m.image_id}.jpg",
            "file_path": rec["file_path"],
        })
    return rows


def resize_jpeg(path: str | Path, max_side: int, quality: int = 92) -> tuple[bytes, int, int]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # keeps aspect ratio
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), img.width, img.height


def ensure_bucket(client, bucket: str, public: bool) -> None:
    names = {b.name for b in client.storage.list_buckets()}
    if bucket not in names:
        client.storage.create_bucket(bucket, options={"public": public})
        print(f"Created {'public' if public else 'private'} bucket '{bucket}'.")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drop_content_duplicates(records: list[dict]) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """Keep the first record per source_sha256; return (kept, [(kept_record, dropped_record)])."""
    first: dict[str, dict] = {}
    kept, dropped = [], []
    for r in sorted(records, key=lambda r: r["image_id"]):
        if r["source_sha256"] in first:
            dropped.append((first[r["source_sha256"]], r))
        else:
            first[r["source_sha256"]] = r
            kept.append(r)
    return kept, dropped


def list_objects(bucket_api, prefix: str = "") -> list[str]:
    """All object paths in a bucket (folders are recursed; Supabase lists 100 by default)."""
    paths, offset = [], 0
    while True:
        entries = bucket_api.list(prefix, {"limit": PAGE, "offset": offset}) or []
        for e in entries:
            path = f"{prefix}/{e['name']}" if prefix else e["name"]
            if e.get("id") is None:  # a folder
                paths += list_objects(bucket_api, path)
            elif not e["name"].startswith(".emptyFolderPlaceholder"):
                paths.append(path)
        if len(entries) < PAGE:
            return paths
        offset += PAGE


def fetch_rows(client, table: str) -> list[dict]:
    cols = "image_id,source_folder,source_image,source_sha256,image_path"
    rows, start = [], 0
    while True:
        batch = client.table(table).select(cols).order("image_id").range(start, start + PAGE - 1).execute().data
        rows += batch
        if len(batch) < PAGE:
            return rows
        start += PAGE


def reference_descriptors(records: list[dict]) -> np.ndarray:
    """Vessel descriptors of the IDRiD originals (from the cache when it covers every file)."""
    if FINGERPRINT_CACHE.exists():
        z = np.load(FINGERPRINT_CACHE)
        by_path = {str(Path(p).resolve()): d for p, d in zip(z["paths"], z["desc"], strict=True)}
        keys = [str(Path(r["file_path"]).resolve()) for r in records]
        if all(k in by_path for k in keys):
            return np.stack([by_path[k] for k in keys]).astype(np.float32)
    out = []
    for r in records:
        with Image.open(r["file_path"]) as im:
            out.append(vessel_descriptor(im.convert("RGB")))
    return np.stack(out).astype(np.float32)


def audit(client, bucket: str, table: str, records: list[dict], dropped: list[tuple[dict, dict]]) -> dict:
    """Compare Supabase with the catalog. Returns problems (block the upload) and notes."""
    by_id = {r["image_id"]: r for r in records}
    by_source = {(r["source_folder"], r["source_image"]): r["image_id"] for r in records}
    by_sha = {r["source_sha256"]: r["image_id"] for r in records}
    dropped_ids = {d["image_id"]: k["image_id"] for k, d in dropped}
    report: dict = {"duplicate_rows": [], "duplicate_objects": [], "unrelated_objects": [],
                    "rows": {}, "objects": set()}

    rows = fetch_rows(client, table)
    report["rows"] = {r["image_id"]: r for r in rows}
    seen: dict[tuple, str] = {}
    for r in rows:
        iid = r["image_id"]
        if iid in dropped_ids:
            report["duplicate_rows"].append((iid, f"same photo as {dropped_ids[iid]} (identical IDRiD file)"))
            continue
        for key, ref, what in (
            (("src", r.get("source_folder"), r.get("source_image")), by_source.get((r.get("source_folder"), r.get("source_image"))), "IDRiD file"),
            (("sha", r.get("source_sha256")), by_sha.get(r.get("source_sha256")), "content"),
            (("path", r.get("image_path")), None, "storage path"),
        ):
            if None in key[1:]:
                continue
            if key in seen and seen[key] != iid:
                report["duplicate_rows"].append((iid, f"same {what} as {seen[key]}"))
            elif ref is not None and ref != iid:
                report["duplicate_rows"].append((iid, f"same {what} as {ref}"))
            seen.setdefault(key, iid)

    bucket_api = client.storage.from_(bucket)
    has_bucket = bucket in {b.name for b in client.storage.list_buckets()}
    objects = list_objects(bucket_api) if has_bucket else []
    report["objects"] = set(objects)
    canonical = {f"idrid/{i}.jpg" for i in by_id}
    extra = [o for o in objects if o not in canonical]
    if extra:
        ref_desc = reference_descriptors(records)
        ids = [r["image_id"] for r in records]
        for path in extra:
            data = bucket_api.download(path)
            sha = hashlib.sha256(data).hexdigest()
            if sha in by_sha:
                report["duplicate_objects"].append((path, by_sha[sha], 1.0))
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    d = vessel_descriptor(im.convert("RGB")).astype(np.float32)
            except Exception:  # noqa: BLE001 - not an image: not a duplicate of one either
                report["unrelated_objects"].append(path)
                continue
            sim = ref_desc @ d
            j = int(sim.argmax())
            if sim[j] >= MATCH_SIMILARITY:
                report["duplicate_objects"].append((path, ids[j], float(sim[j])))
            else:
                report["unrelated_objects"].append(path)
    return report


def print_report(report: dict, table: str) -> None:
    rows, objs = report["duplicate_rows"], report["duplicate_objects"]
    print(f"Supabase now: {len(report['rows'])} rows, {len(report['objects'])} storage objects.")
    if not rows and not objs:
        print("[OK] no duplicates in the table or the bucket.")
    for path, iid, sim in objs:
        print(f"[DUPLICATE] storage object {path!r} is {iid} (similarity {sim:.3f}); canonical path idrid/{iid}.jpg")
    for iid, why in rows:
        print(f"[DUPLICATE] row {iid}: {why}")
    if rows:
        ids = ", ".join(f"'{i}'" for i in dict.fromkeys(i for i, _ in rows))
        print("  Rows are not deleted automatically (their reviews would be deleted too). After checking, run:\n"
              f"  delete from public.{table} where image_id in ({ids});")
    for path in report["unrelated_objects"]:
        print(f"[INFO] storage object {path!r} matches no IDRiD image; left alone.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--idrid-dir", type=Path, default=ROOT / "data/idrid")
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--metadata-csv", type=Path, default=METADATA_CSV)
    ap.add_argument("--public-bucket", action="store_true",
                    help="create the bucket as public (fine for open IDRiD data, not for patients)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    ap.add_argument("--dry-run", action="store_true", help="join + resize only, no Supabase calls")
    ap.add_argument("--check", action="store_true", help="only report duplicates in Supabase (exit 1 if any)")
    ap.add_argument("--remove-duplicates", action="store_true",
                    help="delete storage objects that duplicate an IDRiD image (rows: SQL is printed)")
    ap.add_argument("--overwrite", action="store_true", help="re-upload images that are already there")
    ap.add_argument("--export-dir", type=Path, default=None,
                    help="also write the resized JPEGs (idrid/<image_id>.jpg) and idrid_cases.csv here; "
                         "with --dry-run this is the Lovable Cloud path (drag the folder into Storage, "
                         "give the CSV to the Lovable chat)")
    args = ap.parse_args(argv)

    records = load_catalog(args.idrid_dir, args.metadata_csv)
    for r in records:
        r["source_sha256"] = file_sha256(r["file_path"])
    records, dropped = drop_content_duplicates(records)
    print(f"{len(records) + len(dropped)} IDRiD images joined with {args.metadata_csv.name}; "
          f"{len(dropped)} are byte-identical copies of another IDRiD image and are not uploaded:")
    for keep, drop in dropped:
        same = "same grade" if keep["true_grade"] == drop["true_grade"] else "DIFFERENT grade"
        print(f"  {drop['image_id']} ({drop['source_folder'][:2]} {drop['source_image']}, grade {drop['true_grade']}) "
              f"= {keep['image_id']} ({keep['source_folder'][:2]} {keep['source_image']}, grade {keep['true_grade']}), {same}")
    client = None if args.dry_run else get_client()
    existing_rows, existing_objects = {}, set()
    if client is not None:
        if not args.check:  # --check never writes
            ensure_bucket(client, args.bucket, args.public_bucket)
        report = audit(client, args.bucket, args.table, records, dropped)
        print_report(report, args.table)
        existing_rows, existing_objects = report["rows"], report["objects"]
        problems = bool(report["duplicate_rows"] or report["duplicate_objects"])
        if args.check:
            return 1 if problems else 0
        if report["duplicate_objects"] and args.remove_duplicates:
            paths = [p for p, _, _ in report["duplicate_objects"]]
            client.storage.from_(args.bucket).remove(paths)
            print(f"Removed {len(paths)} duplicate storage objects: {paths}")
            existing_objects -= set(paths)
            report["duplicate_objects"] = []
        if report["duplicate_rows"] or report["duplicate_objects"]:
            print("[STOP] duplicates found; nothing uploaded. Use --remove-duplicates for storage objects "
                  "and the SQL above for rows, then re-run.")
            return 2
    elif args.check:
        print("--check needs Supabase credentials.")
        return 1

    if args.limit:
        records = records[: args.limit]
    rows: list[dict] = []
    skipped = 0
    for i, rec in enumerate(records, 1):
        row = {k: v for k, v in rec.items() if k != "file_path"}
        old = existing_rows.get(row["image_id"])
        if (not args.overwrite and old and old.get("source_sha256") == row["source_sha256"]
                and row["image_path"] in existing_objects):
            skipped += 1
            continue
        data, w, h = resize_jpeg(rec["file_path"], args.max_side)
        row |= {"width": w, "height": h}
        if args.export_dir is not None:
            out = args.export_dir / row["image_path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        if client is not None:
            client.storage.from_(args.bucket).upload(
                row["image_path"], data, {"content-type": "image/jpeg", "upsert": "true"}
            )
        rows.append(row)
        if i % 50 == 0 or i == len(records):
            print(f"  {i}/{len(records)} images processed")
    if skipped:
        print(f"Skipped {skipped} images already in Supabase with the same content (--overwrite to redo).")

    if client is not None:
        for start in range(0, len(rows), 100):
            client.table(args.table).upsert(rows[start : start + 100]).execute()
        print(f"Upserted {len(rows)} rows into '{args.table}'.")
    if args.export_dir is not None:
        csv_path = args.export_dir / "idrid_cases.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"Exported {len(rows)} images under {args.export_dir / 'idrid'} and {csv_path}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
