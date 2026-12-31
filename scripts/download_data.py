"""Dataset download and discovery utilities for EAM (Kaggle) and IDRiD (Zenodo)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import requests
from PIL import Image

ZENODO_IDRID_API = "https://zenodo.org/api/records/17219542"
KAGGLE_EAM_DATASET = "ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Official IDRiD Disease Grading split sizes (Porwal et al., 2018).
EXPECTED_IDRID_COUNTS = {"train": 413, "test": 103}


def _stream_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\rDownloading {dest.name}: {pct:5.1f}% ({downloaded / 1e6:.1f} MB)", end="")
        print()


def get_idrid_zip_url(name_fragment: str = "disease grading") -> tuple[str, str, str | None]:
    """Query Zenodo for an IDRiD zip, by default 'B. Disease Grading.zip' (URL, file name, MD5)."""
    resp = requests.get(ZENODO_IDRID_API, timeout=30)
    resp.raise_for_status()
    files = resp.json().get("files", [])
    for entry in files:
        key = str(entry.get("key", ""))
        if name_fragment in key.lower() and key.lower().endswith(".zip"):
            checksum = str(entry.get("checksum", ""))
            md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
            return entry["links"]["self"], key, md5
    raise RuntimeError(
        f"Could not find a '{name_fragment}' zip in Zenodo record 17219542. Files: {[f.get('key') for f in files]}"
    )


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the hex MD5 digest of a file, read in chunks."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path: Path, expected_md5: str | None) -> None:
    """Raise if the file's MD5 does not match the checksum published by Zenodo."""
    if not expected_md5:
        raise RuntimeError(f"Zenodo did not publish an MD5 checksum for {path.name}; refusing to trust it.")
    actual = file_md5(path)
    if actual != expected_md5.lower():
        raise RuntimeError(
            f"MD5 mismatch for {path}: expected {expected_md5}, got {actual}. "
            "The download is corrupt or the Zenodo record changed; delete the file and re-run with --force."
        )


def validate_idrid_counts(records: list[dict]) -> None:
    """Raise unless the parsed records match the official 413 train / 103 test split."""
    counts = Counter(r["split"] for r in records)
    if dict(counts) != EXPECTED_IDRID_COUNTS:
        raise RuntimeError(
            f"Unexpected IDRiD image counts {dict(counts)}; expected {EXPECTED_IDRID_COUNTS}."
        )


def load_idrid_records(idrid_root: Path) -> list[dict]:
    """Parse IDRiD Disease Grading CSVs and match each row to its fundus image path."""
    if not idrid_root.exists():
        return []

    image_index: dict[tuple[str, str], Path] = {}
    fallback_index: dict[str, Path] = {}
    for path in idrid_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith("._"):
            # Split from the folders below idrid_root only: the absolute path can contain "test"
            # (e.g. a pytest tmp dir), which would put every image in the test split and let the
            # train/test images that share a file name overwrite each other.
            parent_lower = str(path.parent.relative_to(idrid_root)).lower()
            img_split = "test" if "test" in parent_lower else "train"
            image_index[(img_split, path.stem.lower())] = path
            fallback_index[path.stem.lower()] = path

    csv_files = sorted(
        p
        for p in idrid_root.rglob("*.csv")
        if "disease grading" in p.name.lower() or "labels" in p.name.lower()
    )
    if not csv_files:
        csv_files = sorted(idrid_root.rglob("*.csv"))

    records: list[dict] = []
    seen_ids: set[str] = set()
    for csv_path in csv_files:
        split = "test" if "test" in csv_path.name.lower() else "train"
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm_row = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
                raw_id = norm_row.get("image name") or norm_row.get("image_id") or norm_row.get("id")
                dr_raw = norm_row.get("retinopathy grade") or norm_row.get("dr_grade") or norm_row.get("grade")
                dme_raw = norm_row.get("risk of macular edema") or norm_row.get("dme_grade")
                if not raw_id or dr_raw in (None, ""):
                    continue
                img_path = image_index.get((split, raw_id.lower())) or fallback_index.get(raw_id.lower())
                if img_path is None:
                    continue
                unique_id = f"{split}_{raw_id}"
                if unique_id in seen_ids:
                    continue
                seen_ids.add(unique_id)
                records.append(
                    {
                        "image_id": unique_id,
                        "file_path": str(img_path.resolve()),
                        "split": split,
                        "dr_grade": int(float(dr_raw)),
                        "dme_grade": int(float(dme_raw)) if dme_raw not in (None, "") else None,
                    }
                )
    return records


def download_idrid(data_dir: Path, force: bool = False) -> list[dict]:
    """Download, checksum-verify and extract the IDRiD Disease Grading archive from Zenodo."""
    idrid_dir = data_dir / "idrid"
    existing = load_idrid_records(idrid_dir)
    if existing and not force:
        validate_idrid_counts(existing)
        print(f"IDRiD already present at {idrid_dir} ({len(existing)} images).")
        return existing

    url, filename, expected_md5 = get_idrid_zip_url()
    zip_path = idrid_dir / filename.replace(" ", "_")
    if force or not zip_path.exists():
        print(f"Fetching {filename} from Zenodo...")
        _stream_download(url, zip_path)
    verify_md5(zip_path, expected_md5)
    print(f"MD5 verified: {expected_md5}")

    print(f"Extracting {zip_path.name} into {idrid_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(idrid_dir)

    records = load_idrid_records(idrid_dir)
    validate_idrid_counts(records)
    print(f"Verified {len(records)} IDRiD disease grading images (413 train / 103 test).")
    return records


def download_idrid_segmentation(data_dir: Path, force: bool = False) -> Path:
    """Download IDRiD 'A. Segmentation.zip' (81 images with expert lesion masks) into data/idrid_seg.

    Used only to check saliency heatmaps against lesions (scripts/explain_heatmaps.py).
    """
    seg_dir = data_dir / "idrid_seg"
    if not force and any(seg_dir.rglob("*_MA.tif")):
        print(f"IDRiD segmentation already present at {seg_dir}.")
        return seg_dir
    url, filename, expected_md5 = get_idrid_zip_url("segmentation")
    zip_path = seg_dir / filename.replace(" ", "_")
    if force or not zip_path.exists():
        print(f"Fetching {filename} from Zenodo...")
        _stream_download(url, zip_path)
    verify_md5(zip_path, expected_md5)
    print(f"MD5 verified: {expected_md5}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(seg_dir)
    n_ma = sum(1 for _ in seg_dir.rglob("*_MA.tif"))
    print(f"Extracted into {seg_dir} ({n_ma} microaneurysm masks; expected 81).")
    return seg_dir


def discover_eam_splits(eam_root: Path) -> dict[str, Path]:
    """Locate train/val/test directories (each containing 0..4 class folders) under eam_root."""
    if not eam_root.exists():
        raise FileNotFoundError(f"EAM directory does not exist: {eam_root}")

    candidates = [eam_root] + [p for p in eam_root.rglob("*") if p.is_dir()]
    for candidate in candidates:
        splits = {}
        for split_name in ("train", "val", "test"):
            split_dir = candidate / split_name
            if split_dir.is_dir() and all((split_dir / str(c)).is_dir() for c in range(5)):
                splits[split_name] = split_dir
        if len(splits) == 3:
            return splits
    raise FileNotFoundError(
        f"Could not locate train/val/test directories with class subfolders 0..4 under {eam_root}"
    )


def check_grade_folders(class_to_idx: dict[str, int]) -> None:
    """Fail unless ImageFolder maps folder '0'..'4' to class index 0..4 exactly.

    QWK and the referable-DR threshold assume class index == ICDR grade; an extra or renamed
    folder would silently shift that mapping.
    """
    expected = {str(grade): grade for grade in range(5)}
    if class_to_idx != expected:
        raise ValueError(f"Expected grade folders {expected}, found {class_to_idx}")


def summarize_eam(splits: dict[str, Path], verify_images: bool = False) -> None:
    """Print per-split class counts and optionally verify image readability."""
    corrupt = 0
    for split_name, split_dir in splits.items():
        counts: Counter[int] = Counter()
        for label in range(5):
            class_dir = split_dir / str(label)
            files = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            counts[label] = len(files)
            if verify_images:
                for img_path in files:
                    try:
                        with Image.open(img_path) as img:
                            img.verify()
                    except (OSError, ValueError):
                        corrupt += 1
                        print(f"[WARN] Corrupt image: {img_path}")
        total = sum(counts.values())
        print(f"EAM {split_name:>5s}: {total:>6d} images | {dict(sorted(counts.items()))}")
    if verify_images:
        print(f"Image verification complete. Corrupt files found: {corrupt}")


def download_eam(data_dir: Path, force: bool = False, verify_images: bool = False) -> dict[str, Path]:
    """Download and extract the EAM unified DR dataset via Kaggle CLI."""
    eam_dir = data_dir / "eam"
    if eam_dir.exists() and not force:
        try:
            splits = discover_eam_splits(eam_dir)
            print(f"EAM dataset already present at {eam_dir}.")
            summarize_eam(splits, verify_images=verify_images)
            return splits
        except FileNotFoundError:
            pass

    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        raise RuntimeError(
            "Kaggle CLI not found. Install training extras with `uv sync --extra train` "
            "and place your API token at ~/.kaggle/kaggle.json (chmod 600)."
        )

    eam_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        KAGGLE_EAM_DATASET,
        "-p",
        str(eam_dir),
        "--unzip",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    splits = discover_eam_splits(eam_dir)
    summarize_eam(splits, verify_images=verify_images)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EAM and IDRiD retinal datasets.")
    parser.add_argument("--dataset", choices=["idrid", "idrid-seg", "eam", "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()

    if args.dataset in ("idrid", "all"):
        download_idrid(args.data_dir, force=args.force)
    if args.dataset == "idrid-seg":
        download_idrid_segmentation(args.data_dir, force=args.force)
    if args.dataset in ("eam", "all"):
        download_eam(args.data_dir, force=args.force, verify_images=args.verify_images)


if __name__ == "__main__":
    sys.exit(main())
