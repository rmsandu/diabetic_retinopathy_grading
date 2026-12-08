"""Build (or verify) the frozen ID registry and the clean, patient-grouped EAM split.

    uv run python -m scripts.build_clean_split            # first run: creates v1
    uv run python -m scripts.build_clean_split --verify   # later: recompute and compare

Outputs in ``data/splits/`` (committed to git; images stay ignored):
    eam_id_registry.csv.gz       frozen synthetic image/patient IDs (append-only)
    eam_clean_<version>.csv.gz   image_id -> split (immutable once written)
    eam_duplicates.csv           duplicate links between image IDs and IDRiD matches
    eam_clean_<version>_summary.json
    SHA256SUMS
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.download_data import load_idrid_records
from src.clean_split import (
    REGISTRY_COLUMNS,
    SPLIT_COLUMNS,
    apply_exclusions,
    build_registry,
    group_patients,
    image_fingerprint,
    read_csv_gz,
    scan_eam,
    select_canonical,
    sha256_file,
    similar_pairs,
    stratified_group_split,
    write_csv_gz,
)

REGISTRY_NAME = "eam_id_registry.csv.gz"
NEAR_SIMILARITY = 0.9


def fingerprint_all(paths: list[Path], cache: Path, workers: int) -> dict[str, np.ndarray]:
    """Pixel MD5 and vessel descriptor for every path, cached by path list."""
    key = [str(p) for p in paths]
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if "desc" in data and data["paths"].tolist() == key:
            return {"md5": data["md5"], "desc": data["desc"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(image_fingerprint, paths, chunksize=64))
    out = {"md5": np.array([r[0] for r in results]), "desc": np.stack([r[1] for r in results])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=np.array(key), **out)
    return out


def duplicate_kind(similarity: float, same_pixels: bool) -> str:
    if same_pixels:
        return "exact"
    return "near" if similarity >= NEAR_SIMILARITY else "probable"


def confirmed_pairs(
    fp_a: dict, fp_b: dict | None, min_sim: float
) -> list[tuple[int, int, float, str]]:
    """(i, j, similarity, kind) for identical pixels or vessel-pattern similarity >= min_sim."""
    other = fp_a if fp_b is None else fp_b
    pairs = {
        (i, j): (sim, duplicate_kind(sim, fp_a["md5"][i] == other["md5"][j]))
        for i, j, sim in similar_pairs(
            fp_a["desc"], None if fp_b is None else fp_b["desc"], min_sim
        )
    }
    if fp_b is None:  # identical pixels are always linked, whatever the descriptor says
        by_md5: dict[str, list[int]] = {}
        for idx, h in enumerate(fp_a["md5"].tolist()):
            by_md5.setdefault(h, []).append(idx)
        for idxs in by_md5.values():
            for x in range(len(idxs)):
                for y in range(x + 1, len(idxs)):
                    pairs.setdefault((idxs[x], idxs[y]), (1.0, "exact"))
    return sorted((i, j, sim, kind) for (i, j), (sim, kind) in pairs.items())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eam-root", type=Path, default=Path("data/eam/augmented_resized_V2"))
    parser.add_argument("--idrid-dir", type=Path, default=Path("data/idrid"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/eam_fingerprints.npz"))
    parser.add_argument("--version", default="v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-sim",
        type=float,
        default=0.7,
        help="Vessel-descriptor cosine similarity that links two EAM photos into one group. "
        "0.6 chains unrelated photos with shared camera artefacts into groups of hundreds.",
    )
    parser.add_argument(
        "--idrid-min-sim",
        type=float,
        default=NEAR_SIMILARITY,
        help="Similarity at which an EAM photo counts as a duplicate of an IDRiD image (excluded).",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--verify", action="store_true", help="Recompute and compare, write nothing."
    )
    args = parser.parse_args()

    out = args.out_dir
    registry_path = out / REGISTRY_NAME
    split_name = f"eam_clean_{args.version}.csv.gz"
    split_path = out / split_name
    if split_path.exists() and not args.verify:
        raise SystemExit(
            f"{split_path} exists and is frozen. Use --verify to check it, or --version v2 for a new split."
        )

    # Steps 1-2: parse names, choose canonical images.
    records = scan_eam(args.eam_root)
    photos = select_canonical(records)
    keys = sorted(k for k, p in photos.items() if p.canonical is not None)
    print(f"Files: {len(records)} | source photos: {len(photos)} | with an original: {len(keys)}")

    fp = fingerprint_all(
        [args.eam_root / photos[k].canonical.rel_path for k in keys], args.cache, args.workers
    )
    md5_by_key = dict(zip(keys, fp["md5"].tolist(), strict=True))

    # Step 3: frozen IDs (append-only on top of an existing registry).
    existing = read_csv_gz(registry_path) if registry_path.exists() else None
    rows = build_registry(photos, md5_by_key, existing, version=args.version)
    image_id_of = {r["source_key"]: r["image_id"] for r in rows}
    row_of = {r["image_id"]: r for r in rows}

    # Step 4: duplicates within EAM and against IDRiD.
    eam_pairs = confirmed_pairs(fp, None, args.min_sim)
    links = [(image_id_of[keys[i]], image_id_of[keys[j]]) for i, j, *_ in eam_pairs]
    idrid = load_idrid_records(args.idrid_dir)
    idrid_fp = fingerprint_all(
        [Path(r["file_path"]) for r in idrid],
        args.cache.with_name("idrid_fingerprints.npz"),
        args.workers,
    )
    idrid_pairs = confirmed_pairs(fp, idrid_fp, args.idrid_min_sim)
    idrid_best = max(
        (sim for *_, sim in similar_pairs(fp["desc"], idrid_fp["desc"], 0.4)), default=0.0
    )
    exclusions = {image_id_of[keys[i]]: "idrid_duplicate" for i, *_ in idrid_pairs}
    rows = apply_exclusions(rows, exclusions)
    if existing is not None:  # statuses of frozen rows may only stay or become excluded
        for old, new in zip(existing, rows, strict=False):
            if old["status"] != new["status"] and old["status"] != "active":
                raise SystemExit(f"Status of frozen row {old['image_id']} changed")

    report = [
        {
            "image_id_a": image_id_of[keys[i]],
            "image_id_b": image_id_of[keys[j]],
            "kind": kind,
            "similarity": f"{sim:.4f}",
            "grade_a": row_of[image_id_of[keys[i]]]["grade"],
            "grade_b": row_of[image_id_of[keys[j]]]["grade"],
            "decision": "same_group",
        }
        for i, j, sim, kind in eam_pairs
    ] + [
        {
            "image_id_a": image_id_of[keys[i]],
            "image_id_b": f"IDRiD:{idrid[j]['image_id']}",
            "kind": kind,
            "similarity": f"{sim:.4f}",
            "grade_a": row_of[image_id_of[keys[i]]]["grade"],
            "grade_b": str(idrid[j]["dr_grade"]),
            "decision": "exclude_eam_image",
        }
        for i, j, sim, kind in idrid_pairs
    ]

    # Step 5: group and split the active images.
    groups = group_patients(rows, links)
    active = [r for r in rows if r["status"] == "active"]
    grades = np.array([int(r["grade"]) for r in active])
    group_arr = np.array([groups[r["patient_id"]] for r in active])
    assigned = stratified_group_split(grades, group_arr, seed=args.seed)
    split_rows = [
        {
            "image_id": r["image_id"],
            "patient_id": r["patient_id"],
            "group_id": groups[r["patient_id"]],
            "grade": r["grade"],
            "split": s,
        }
        for r, s in zip(active, assigned.tolist(), strict=True)
    ]

    summary = {
        "version": args.version,
        "seed": args.seed,
        "files": len(records),
        "source_photos": len(photos),
        "image_ids": len(rows),
        "patient_ids": len({r["patient_id"] for r in rows}),
        "active_images": len(active),
        "excluded": {
            s: sum(r["status"] == s for r in rows)
            for s in sorted({r["status"] for r in rows})
            if s != "active"
        },
        "eam_duplicate_pairs": {
            kind: sum(p[3] == kind for p in eam_pairs) for kind in ("exact", "near", "probable")
        }
        | {
            "grade_mismatch": sum(r["grade_a"] != r["grade_b"] for r in report[: len(eam_pairs)]),
        },
        "idrid_matches": len(idrid_pairs),
        "idrid_best_similarity": round(idrid_best, 4),
        "groups": len(set(group_arr.tolist())),
        "largest_group_images": int(np.unique(group_arr, return_counts=True)[1].max()),
        "split_counts": {
            s: np.bincount(grades[assigned == s], minlength=5).tolist()
            for s in ("train", "val", "test")
        },
        "thresholds": {
            "link_similarity": args.min_sim,
            "near_similarity": NEAR_SIMILARITY,
            "idrid_similarity": args.idrid_min_sim,
        },
    }
    print(json.dumps(summary, indent=2))

    if args.verify:
        if read_csv_gz(registry_path) != rows:
            raise SystemExit("Registry differs from a fresh rebuild")
        if read_csv_gz(split_path) != split_rows:
            raise SystemExit(f"{split_name} differs from a fresh rebuild")
        print("Verified: registry and split match a fresh rebuild.")
        return

    out.mkdir(parents=True, exist_ok=True)
    write_csv_gz(registry_path, rows, REGISTRY_COLUMNS)
    write_csv_gz(split_path, split_rows, SPLIT_COLUMNS)
    dup_path = out / "eam_duplicates.csv"
    with dup_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(report[0]) if report else ["image_id_a"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(report)
    summary_path = out / f"eam_clean_{args.version}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    names = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(out / n)}  {n}\n" for n in names))
    print(f"Wrote {registry_path}, {split_path}, {dup_path}, {summary_path} and SHA256SUMS")


if __name__ == "__main__":
    main()
