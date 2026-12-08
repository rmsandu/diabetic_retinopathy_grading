"""Clean, leakage-free EAM split with frozen synthetic image and patient IDs.

Pipeline (see docs/clean_split_plan.md):

1. Parse every EAM file name into source photo key, Gaussian-filter flag and augmentation code.
2. Keep one canonical un-augmented image per source photo.
3. Assign synthetic IDs once (``EAM-I-000001`` per photo, ``EAM-P-000001`` per patient; each APTOS
   photo is its own synthetic patient) and freeze them in an append-only registry.
4. Link exact and near-duplicate photos (pixel MD5, high-pass vessel-pattern similarity) and
   exclude EAM photos that duplicate an IDRiD image.
5. Group patients across duplicate links and split 80/10/10, stratified by grade, by group.

Everything here is pure Python / NumPy so it can be unit-tested without the dataset.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

EAM_SPLITS = ("train", "val", "test")
SOURCES = ("APTOS", "EyePACS")  # sort order used once, when IDs are first assigned
IMAGE_ID_PREFIX = "EAM-I-"
PATIENT_ID_PREFIX = "EAM-P-"
ID_DIGITS = 6
REGISTRY_VERSION = "v1"

REGISTRY_COLUMNS = (
    "image_id",
    "patient_id",
    "source",
    "source_key",
    "eye",
    "grade",
    "canonical_file",
    "pixel_md5",
    "status",
    "added_in",
)
SPLIT_COLUMNS = ("image_id", "patient_id", "group_id", "grade", "split")

FILENAME_RE = re.compile(
    r"^(?P<gf_prefix>GF-)?(?P<key>.+?)(?P<gf_suffix>-GF)?-600(?P<aug>(?:-[A-Za-z]+)*)\.jpg$"
)
EYEPACS_RE = re.compile(r"^(?P<patient>\d+)_(?P<eye>left|right)$")
APTOS_RE = re.compile(r"^[0-9a-f]{12}$")


# --------------------------------------------------------------------------------------------
# Step 1: file-name parsing
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedName:
    source_key: str
    source: str
    gf: bool
    aug: str  # "" for an un-augmented file, e.g. "-FA" or "-FS-HFA" otherwise
    eyepacs_patient: str | None
    eye: str  # "left" / "right" for EyePACS, "unknown" for APTOS

    @property
    def is_original(self) -> bool:
        return self.aug == ""


def parse_eam_filename(name: str) -> ParsedName:
    """Parse an EAM file name; raise ValueError for anything that does not fit the scheme."""
    m = FILENAME_RE.match(name)
    if m is None:
        raise ValueError(f"Unrecognised EAM file name: {name!r}")
    key = m["key"]
    gf = bool(m["gf_prefix"] or m["gf_suffix"])
    eyepacs = EYEPACS_RE.match(key)
    if eyepacs:
        return ParsedName(key, "EyePACS", gf, m["aug"], eyepacs["patient"], eyepacs["eye"])
    if APTOS_RE.match(key):
        return ParsedName(key, "APTOS", gf, m["aug"], None, "unknown")
    raise ValueError(f"Unknown source for EAM file name: {name!r}")


@dataclass(frozen=True)
class FileRecord:
    rel_path: str  # relative to the EAM root, e.g. "train/2/11182_left-600.jpg"
    folder_split: str
    grade: int
    parsed: ParsedName


def scan_eam(eam_root: Path) -> list[FileRecord]:
    """List every image under ``<root>/{train,val,test}/{0..4}`` with its parsed name."""
    records: list[FileRecord] = []
    for split in EAM_SPLITS:
        for grade in range(5):
            folder = eam_root / split / str(grade)
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing EAM folder: {folder}")
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    records.append(
                        FileRecord(
                            f"{split}/{grade}/{path.name}",
                            split,
                            grade,
                            parse_eam_filename(path.name),
                        )
                    )
    return records


# --------------------------------------------------------------------------------------------
# Step 2: one canonical image per source photo
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourcePhoto:
    source_key: str
    source: str
    eyepacs_patient: str | None
    eye: str
    grade: int
    canonical: FileRecord | None  # None when only augmented copies exist
    n_files: int


def select_canonical(records: list[FileRecord]) -> dict[str, SourcePhoto]:
    """Group files by source photo and pick the un-augmented, preferably non-GF, file.

    Raises if two versions of one photo carry different grades.
    """
    by_key: dict[str, list[FileRecord]] = defaultdict(list)
    for rec in records:
        by_key[rec.parsed.source_key].append(rec)

    photos: dict[str, SourcePhoto] = {}
    for key, recs in by_key.items():
        grades = {r.grade for r in recs}
        if len(grades) != 1:
            raise ValueError(f"Conflicting grades {sorted(grades)} for source photo {key!r}")
        originals = sorted(
            (r for r in recs if r.parsed.is_original),
            key=lambda r: (r.parsed.gf, r.rel_path),  # plain before GF, then stable
        )
        first = recs[0].parsed
        photos[key] = SourcePhoto(
            source_key=key,
            source=first.source,
            eyepacs_patient=first.eyepacs_patient,
            eye=first.eye,
            grade=grades.pop(),
            canonical=originals[0] if originals else None,
            n_files=len(recs),
        )
    return photos


# --------------------------------------------------------------------------------------------
# Step 3: frozen synthetic IDs
# --------------------------------------------------------------------------------------------


def format_id(prefix: str, number: int) -> str:
    return f"{prefix}{number:0{ID_DIGITS}d}"


def id_number(identifier: str) -> int:
    return int(identifier.rsplit("-", 1)[1])


def patient_key(photo: SourcePhoto) -> str:
    """Key that identifies a patient: EyePACS patient number, or the APTOS photo itself."""
    if photo.source == "EyePACS":
        return f"EyePACS:{photo.eyepacs_patient}"
    return f"{photo.source}:{photo.source_key}"


def photo_sort_key(photo: SourcePhoto) -> tuple:
    if photo.source == "EyePACS":
        return (SOURCES.index(photo.source), int(photo.eyepacs_patient), photo.eye)
    return (SOURCES.index(photo.source), 0, photo.source_key)


def build_registry(
    photos: dict[str, SourcePhoto],
    pixel_md5: dict[str, str],
    existing: list[dict] | None = None,
    version: str = REGISTRY_VERSION,
) -> list[dict]:
    """Return registry rows: existing rows unchanged, new photos appended with new IDs.

    ``pixel_md5`` maps source_key -> MD5 of the decoded canonical image ("" when no canonical).
    Fails if a known photo's grade or pixels changed, so IDs are never silently reassigned.
    Every known photo must still be present; a photo that disappears is an error too.
    """
    rows = [dict(r) for r in (existing or [])]
    by_key = {r["source_key"]: r for r in rows}
    patient_ids: dict[str, str] = {}
    for r in rows:
        pk = (
            f"EyePACS:{EYEPACS_RE.match(r['source_key'])['patient']}"
            if r["source"] == "EyePACS"
            else f"{r['source']}:{r['source_key']}"
        )
        if patient_ids.setdefault(pk, r["patient_id"]) != r["patient_id"]:
            raise ValueError(f"Registry gives patient {pk} two patient IDs")

    for key, row in by_key.items():
        photo = photos.get(key)
        if photo is None:
            raise ValueError(f"Registered photo {key} ({row['image_id']}) is missing from the data")
        if int(row["grade"]) != photo.grade:
            raise ValueError(
                f"Grade of {key} ({row['image_id']}) changed: {row['grade']} -> {photo.grade}"
            )
        if row["pixel_md5"] != pixel_md5.get(key, ""):
            raise ValueError(f"Pixels of {key} ({row['image_id']}) changed since {row['added_in']}")

    next_image = max((id_number(r["image_id"]) for r in rows), default=0) + 1
    next_patient = max((id_number(r["patient_id"]) for r in rows), default=0) + 1
    new_photos = sorted((p for k, p in photos.items() if k not in by_key), key=photo_sort_key)
    for photo in new_photos:
        pk = patient_key(photo)
        if pk not in patient_ids:
            patient_ids[pk] = format_id(PATIENT_ID_PREFIX, next_patient)
            next_patient += 1
        rows.append(
            {
                "image_id": format_id(IMAGE_ID_PREFIX, next_image),
                "patient_id": patient_ids[pk],
                "source": photo.source,
                "source_key": photo.source_key,
                "eye": photo.eye,
                "grade": str(photo.grade),
                "canonical_file": photo.canonical.rel_path if photo.canonical else "",
                "pixel_md5": pixel_md5.get(photo.source_key, ""),
                "status": "active" if photo.canonical else "excluded:augmented_only",
                "added_in": version,
            }
        )
        next_image += 1
    return rows


def apply_exclusions(rows: list[dict], exclusions: dict[str, str]) -> list[dict]:
    """Set ``status=excluded:<reason>`` for image_ids; IDs stay, already-excluded rows are kept."""
    out = []
    for r in rows:
        r = dict(r)
        reason = exclusions.get(r["image_id"])
        if reason and r["status"] == "active":
            r["status"] = f"excluded:{reason}"
        out.append(r)
    return out


# --------------------------------------------------------------------------------------------
# Step 4: hashing and duplicate detection
# --------------------------------------------------------------------------------------------

DESCRIPTOR_SIDE = 64


def crop_to_fundus(img: Image.Image, threshold: int = 15) -> Image.Image:
    """Crop to the bounding box of non-black pixels so EAM (pre-cropped) and IDRiD (black
    margins) images are framed the same way before fingerprinting."""
    gray = np.asarray(img.convert("L"))
    mask = gray > threshold
    if not mask.any():
        return img
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    return img.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def vessel_descriptor(rgb: Image.Image) -> np.ndarray:
    """Unit-norm 64x64 high-pass descriptor of the green channel inside the fundus disc.

    Global appearance (colour, brightness, the dark disc border) is nearly identical across fundus
    photos, so low-frequency hashes match unrelated images. The high-pass vessel and lesion
    pattern is specific to one eye. The disc rim is eroded away and extreme values are clipped so
    over-exposed borders do not dominate.
    """
    g = crop_to_fundus(rgb).getchannel("G").resize((128, 128), Image.Resampling.BOX)
    g = np.asarray(g, np.float32)
    mask = binary_erosion(g > 15, iterations=14)
    hp = np.clip(g - gaussian_filter(g, 3), -20, 20) * mask
    hp = hp.reshape(DESCRIPTOR_SIDE, 2, DESCRIPTOR_SIDE, 2).mean(axis=(1, 3)).ravel()
    hp -= hp.mean()
    norm = float(np.linalg.norm(hp))
    return (hp / norm if norm else hp).astype(np.float16)


def image_fingerprint(path: Path) -> tuple[str, np.ndarray]:
    """Return (MD5 of the decoded RGB pixels, vessel descriptor)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.md5(rgb.tobytes()).hexdigest(), vessel_descriptor(rgb)


def similar_pairs(
    desc_a: np.ndarray, desc_b: np.ndarray | None = None, threshold: float = 0.6, chunk: int = 4096
) -> list[tuple[int, int, float]]:
    """All index pairs (i, j, cosine similarity) with similarity >= threshold.

    Within one array (``desc_b`` None) only i < j pairs are returned. Uses CUDA when available.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    a = torch.as_tensor(np.asarray(desc_a), device=device, dtype=dtype)
    b = a if desc_b is None else torch.as_tensor(np.asarray(desc_b), device=device, dtype=dtype)
    out: list[tuple[int, int, float]] = []
    for start in range(0, a.shape[0], chunk):
        sim = (a[start : start + chunk] @ b.T).float()
        ii, jj = torch.nonzero(sim >= threshold, as_tuple=True)
        vals = sim[ii, jj]
        for i, j, v in zip(ii.tolist(), jj.tolist(), vals.tolist(), strict=True):
            gi = start + i
            if desc_b is None and j <= gi:
                continue
            out.append((gi, j, float(v)))
    return out


# --------------------------------------------------------------------------------------------
# Step 5: groups and split
# --------------------------------------------------------------------------------------------


def group_patients(rows: list[dict], links: list[tuple[str, str]]) -> dict[str, str]:
    """Union patients connected by duplicate links (pairs of image_ids).

    Returns patient_id -> group_id, where group_id is the smallest patient_id in the component
    (``EAM-G-`` prefix), so group IDs are derived deterministically from the frozen patient IDs.
    """
    parent: dict[str, str] = {r["patient_id"]: r["patient_id"] for r in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    patient_of = {r["image_id"]: r["patient_id"] for r in rows}
    for a, b in links:
        ra, rb = find(patient_of[a]), find(patient_of[b])
        if ra != rb:
            lo, hi = sorted((ra, rb), key=id_number)
            parent[hi] = lo
    return {p: "EAM-G-" + find(p).rsplit("-", 1)[1] for p in parent}


def stratified_group_split(
    grades: np.ndarray, groups: np.ndarray, seed: int = 42, n_folds: int = 10
) -> np.ndarray:
    """80/10/10 split: fold 0 -> test, fold 1 -> val, the rest -> train."""
    from sklearn.model_selection import StratifiedGroupKFold

    folds = np.empty(len(grades), dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, idx) in enumerate(sgkf.split(np.zeros(len(grades)), grades, groups)):
        folds[idx] = fold
    return np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))


# --------------------------------------------------------------------------------------------
# Deterministic CSV.GZ I/O and loading for training / evaluation
# --------------------------------------------------------------------------------------------


def write_csv_gz(path: Path, rows: list[dict], columns: tuple[str, ...]) -> str:
    """Write rows as gzip CSV byte-identically for identical input; return the SHA-256."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    data = raw.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_csv_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksums(splits_dir: Path, names: tuple[str, ...]) -> None:
    """Compare files against ``SHA256SUMS`` in splits_dir; raise on any mismatch."""
    sums_path = splits_dir / "SHA256SUMS"
    expected = {}
    for line in sums_path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    for name in names:
        actual = sha256_file(splits_dir / name)
        if expected.get(name) != actual:
            raise ValueError(
                f"{name} does not match SHA256SUMS: frozen split files must not change"
            )


def load_clean_split(
    split_file: Path, registry_file: Path, eam_root: Path
) -> dict[str, list[dict]]:
    """Join a frozen split file with the ID registry into per-split record lists.

    Each record has ``file_path``, ``dr_grade``, ``image_id``, ``patient_id``, ``group_id``.
    Checksums are verified against SHA256SUMS next to the split file when it exists.
    """
    splits_dir = split_file.parent
    if (splits_dir / "SHA256SUMS").exists():
        verify_checksums(splits_dir, (split_file.name, registry_file.name))
    registry = {r["image_id"]: r for r in read_csv_gz(registry_file)}
    out: dict[str, list[dict]] = {s: [] for s in EAM_SPLITS}
    for row in read_csv_gz(split_file):
        reg = registry[row["image_id"]]
        if reg["status"] != "active" or reg["grade"] != row["grade"]:
            raise ValueError(f"Split row {row['image_id']} disagrees with the registry")
        out[row["split"]].append(
            {
                "file_path": str(eam_root / reg["canonical_file"]),
                "dr_grade": int(row["grade"]),
                "image_id": row["image_id"],
                "patient_id": row["patient_id"],
                "group_id": row["group_id"],
            }
        )
    return out
