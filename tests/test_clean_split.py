"""Tests for the clean EAM split: name parsing, canonical images, frozen IDs, groups, split, I/O."""

from __future__ import annotations

import gzip
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.clean_split import (
    REGISTRY_COLUMNS,
    SPLIT_COLUMNS,
    FileRecord,
    apply_exclusions,
    build_registry,
    group_patients,
    load_clean_split,
    parse_eam_filename,
    read_csv_gz,
    scan_eam,
    select_canonical,
    sha256_file,
    similar_pairs,
    stratified_group_split,
    vessel_descriptor,
    write_csv_gz,
)


@pytest.mark.parametrize(
    ("name", "key", "source", "gf", "aug", "eye"),
    [
        ("11182_left-600.jpg", "11182_left", "EyePACS", False, "", "left"),
        ("6965_right-600-FA.jpg", "6965_right", "EyePACS", False, "-FA", "right"),
        ("32339_left-600-S-t.jpg", "32339_left", "EyePACS", False, "-S-t", "left"),
        ("14466_right-600-FS-HFA.jpg", "14466_right", "EyePACS", False, "-FS-HFA", "right"),
        ("d6e26fe51dce-600.jpg", "d6e26fe51dce", "APTOS", False, "", "unknown"),
        ("0cb14014117d-GF-600-FA.jpg", "0cb14014117d", "APTOS", True, "-FA", "unknown"),
        ("GF-252305189b3a-600.jpg", "252305189b3a", "APTOS", True, "", "unknown"),
        ("c5ba9e455d5e-GF-600-t.jpg", "c5ba9e455d5e", "APTOS", True, "-t", "unknown"),
        ("7ef5ff774a48-600-HB.jpg", "7ef5ff774a48", "APTOS", False, "-HB", "unknown"),
    ],
)
def test_parse_eam_filename(name: str, key: str, source: str, gf: bool, aug: str, eye: str) -> None:
    parsed = parse_eam_filename(name)
    assert (parsed.source_key, parsed.source, parsed.gf, parsed.aug, parsed.eye) == (
        key,
        source,
        gf,
        aug,
        eye,
    )
    assert parsed.is_original == (aug == "")
    if source == "EyePACS":
        assert parsed.eyepacs_patient == key.split("_")[0]


@pytest.mark.parametrize(
    "name", ["readme.txt", "image-599.jpg", "IM0001-600.jpg", "123_up-600.jpg"]
)
def test_parse_eam_filename_rejects_unknown_names(name: str) -> None:
    with pytest.raises(ValueError):
        parse_eam_filename(name)


def _rec(name: str, grade: int, split: str = "train") -> FileRecord:
    return FileRecord(f"{split}/{grade}/{name}", split, grade, parse_eam_filename(name))


def test_select_canonical_prefers_plain_original_then_gf() -> None:
    photos = select_canonical(
        [
            _rec("abcdefabcdef-GF-600.jpg", 2),
            _rec("abcdefabcdef-600.jpg", 2, "test"),
            _rec("abcdefabcdef-600-FA.jpg", 2),
            _rec("123456123456-GF-600.jpg", 1),
            _rec("123456123456-GF-600-HB.jpg", 1),
            _rec("10_left-600-HB.jpg", 3),
            _rec("10_left-600-FS.jpg", 3),
        ]
    )
    assert photos["abcdefabcdef"].canonical.rel_path == "test/2/abcdefabcdef-600.jpg"
    assert photos["abcdefabcdef"].n_files == 3
    assert photos["123456123456"].canonical.parsed.gf is True
    assert photos["10_left"].canonical is None  # only augmented copies


def test_select_canonical_rejects_conflicting_grades() -> None:
    with pytest.raises(ValueError, match="Conflicting grades"):
        select_canonical([_rec("10_left-600.jpg", 0), _rec("10_left-600-FA.jpg", 1)])


def _photos() -> dict:
    return select_canonical(
        [
            _rec("20_right-600.jpg", 0),
            _rec("20_left-600.jpg", 2),
            _rec("3_left-600.jpg", 1),
            _rec("ffffffffffff-600.jpg", 4),
            _rec("aaaaaaaaaaaa-600.jpg", 3),
            _rec("7_right-600-FA.jpg", 1),  # augmented only
        ]
    )


def _md5(photos: dict) -> dict:
    return {k: f"md5-{k}" for k, p in photos.items() if p.canonical is not None}


def test_build_registry_assigns_frozen_synthetic_ids() -> None:
    photos = _photos()
    rows = build_registry(photos, _md5(photos))
    by_key = {r["source_key"]: r for r in rows}

    assert [r["source_key"] for r in rows] == [
        "aaaaaaaaaaaa",
        "ffffffffffff",
        "3_left",
        "7_right",
        "20_left",
        "20_right",
    ]
    assert [r["image_id"] for r in rows] == [f"EAM-I-{n:06d}" for n in range(1, 7)]
    assert all(re.fullmatch(r"EAM-P-\d{6}", r["patient_id"]) for r in rows)
    # Both eyes of EyePACS patient 20 share one patient ID; each APTOS photo is its own patient.
    assert by_key["20_left"]["patient_id"] == by_key["20_right"]["patient_id"]
    assert by_key["aaaaaaaaaaaa"]["patient_id"] != by_key["ffffffffffff"]["patient_id"]
    assert len({r["patient_id"] for r in rows}) == 5
    assert by_key["aaaaaaaaaaaa"]["eye"] == "unknown" and by_key["20_left"]["eye"] == "left"
    # The augmented-only photo keeps an ID but is excluded.
    assert by_key["7_right"]["status"] == "excluded:augmented_only"
    assert by_key["7_right"]["canonical_file"] == "" and by_key["7_right"]["pixel_md5"] == ""
    assert {r["added_in"] for r in rows} == {"v1"}
    assert build_registry(photos, _md5(photos)) == rows  # deterministic


def test_build_registry_is_append_only() -> None:
    photos = _photos()
    rows = build_registry(photos, _md5(photos))
    more = {
        **photos,
        **select_canonical(
            [_rec("0_left-600.jpg", 0), _rec("20_left-600.jpg", 2), _rec("bbbbbbbbbbbb-600.jpg", 1)]
        ),
    }
    more["20_left"] = photos["20_left"]
    grown = build_registry(more, _md5(more), existing=rows, version="v2")

    assert grown[: len(rows)] == rows  # nothing renumbered
    new = grown[len(rows) :]
    assert [r["source_key"] for r in new] == ["bbbbbbbbbbbb", "0_left"]
    assert [r["image_id"] for r in new] == ["EAM-I-000007", "EAM-I-000008"]
    assert [r["patient_id"] for r in new] == ["EAM-P-000006", "EAM-P-000007"]
    assert {r["added_in"] for r in new} == {"v2"}
    # A new eye of an already registered patient reuses the frozen patient ID.
    third = build_registry(
        {**more, **select_canonical([_rec("3_right-600.jpg", 0)])},
        {**_md5(more), "3_right": "md5-3_right"},
        existing=grown,
    )
    by_key = {r["source_key"]: r for r in third}
    assert by_key["3_right"]["patient_id"] == by_key["3_left"]["patient_id"]


@pytest.mark.parametrize("change", ["grade", "pixels", "missing"])
def test_build_registry_refuses_to_change_frozen_rows(change: str) -> None:
    photos = _photos()
    rows = build_registry(photos, _md5(photos))
    md5 = _md5(photos)
    if change == "grade":
        photos = {**photos, **select_canonical([_rec("3_left-600.jpg", 4)])}
    elif change == "pixels":
        md5["3_left"] = "different"
    else:
        photos = {k: v for k, v in photos.items() if k != "3_left"}
    with pytest.raises(ValueError, match="changed|missing"):
        build_registry(photos, md5, existing=rows)


def test_apply_exclusions_keeps_ids() -> None:
    photos = _photos()
    rows = build_registry(photos, _md5(photos))
    out = apply_exclusions(
        rows, {"EAM-I-000001": "idrid_duplicate", "EAM-I-000004": "idrid_duplicate"}
    )
    assert [r["image_id"] for r in out] == [r["image_id"] for r in rows]
    assert out[0]["status"] == "excluded:idrid_duplicate"
    assert out[3]["status"] == "excluded:augmented_only"  # first reason wins
    assert rows[0]["status"] == "active"  # input untouched


def test_group_patients_merges_duplicate_links() -> None:
    rows = [
        {"image_id": "EAM-I-000001", "patient_id": "EAM-P-000001"},
        {"image_id": "EAM-I-000002", "patient_id": "EAM-P-000002"},
        {"image_id": "EAM-I-000003", "patient_id": "EAM-P-000002"},
        {"image_id": "EAM-I-000004", "patient_id": "EAM-P-000003"},
        {"image_id": "EAM-I-000005", "patient_id": "EAM-P-000004"},
    ]
    groups = group_patients(
        rows, [("EAM-I-000005", "EAM-I-000003"), ("EAM-I-000002", "EAM-I-000002")]
    )
    assert groups == {
        "EAM-P-000001": "EAM-G-000001",
        "EAM-P-000002": "EAM-G-000002",
        "EAM-P-000003": "EAM-G-000003",
        "EAM-P-000004": "EAM-G-000002",
    }


def test_stratified_group_split_keeps_groups_together_and_balances_grades() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(3000), 2)  # two eyes per patient
    grades = rng.choice(5, size=len(groups), p=[0.75, 0.05, 0.15, 0.02, 0.03])
    split = stratified_group_split(grades, groups, seed=42)

    for g in range(3000):
        assert len(set(split[groups == g])) == 1
    sizes = Counter(split.tolist())
    assert (
        abs(sizes["test"] / len(split) - 0.1) < 0.01 and abs(sizes["val"] / len(split) - 0.1) < 0.01
    )
    total = np.bincount(grades, minlength=5) / len(grades)
    for name in ("train", "val", "test"):
        share = np.bincount(grades[split == name], minlength=5) / sizes[name]
        assert np.abs(share - total).max() < 0.02
    assert (stratified_group_split(grades, groups, seed=42) == split).all()


def test_write_csv_gz_is_byte_identical_and_round_trips(tmp_path: Path) -> None:
    rows = [
        {
            "image_id": "EAM-I-000001",
            "patient_id": "EAM-P-000001",
            "group_id": "EAM-G-000001",
            "grade": "2",
            "split": "val",
        }
    ]
    h1 = write_csv_gz(tmp_path / "a.csv.gz", rows, SPLIT_COLUMNS)
    h2 = write_csv_gz(tmp_path / "b.csv.gz", rows, SPLIT_COLUMNS)
    assert h1 == h2 == sha256_file(tmp_path / "a.csv.gz")
    assert read_csv_gz(tmp_path / "a.csv.gz") == rows
    with gzip.open(tmp_path / "a.csv.gz", "rt") as f:
        assert f.readline().strip() == ",".join(SPLIT_COLUMNS)


def _fundus(seed: int, size: int = 300) -> Image.Image:
    """Synthetic fundus: orange disc on black with random dark 'vessels'."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)
    draw.ellipse((5, 5, size - 5, size - 5), fill=(190, 90, 40))
    for _ in range(25):
        pts = [tuple(rng.integers(40, size - 40, 2).tolist()) for _ in range(3)]
        draw.line(pts, fill=(120, 30, 20), width=int(rng.integers(2, 5)))
    return img


def test_vessel_descriptor_separates_photos_and_matches_rescaled_copies() -> None:
    a, b = _fundus(1), _fundus(2)
    da, db = vessel_descriptor(a), vessel_descriptor(b)
    da_small = vessel_descriptor(a.resize((240, 240)))
    assert np.linalg.norm(da.astype(np.float32)) == pytest.approx(1.0, abs=1e-2)
    assert float(da.astype(np.float32) @ da_small.astype(np.float32)) > 0.9
    assert float(da.astype(np.float32) @ db.astype(np.float32)) < 0.5

    pairs = similar_pairs(np.stack([da, db, da_small]), threshold=0.9)
    assert [(i, j) for i, j, _ in pairs] == [(0, 2)]
    cross = similar_pairs(np.stack([da, db]), np.stack([da_small]), threshold=0.9)
    assert [(i, j) for i, j, _ in cross] == [(0, 0)]


def _write_eam(root: Path) -> None:
    for split, grade, name, seed in [
        ("train", 0, "20_left-600.jpg", 1),
        ("train", 0, "20_right-600.jpg", 2),
        ("val", 2, "aaaaaaaaaaaa-600.jpg", 3),
        ("val", 2, "aaaaaaaaaaaa-600-FA.jpg", 3),
        ("test", 4, "5_left-600.jpg", 4),
    ]:
        folder = root / split / str(grade)
        folder.mkdir(parents=True, exist_ok=True)
        _fundus(seed).save(folder / name)
    for split in ("train", "val", "test"):
        for grade in range(5):
            (root / split / str(grade)).mkdir(parents=True, exist_ok=True)


def test_scan_and_load_clean_split_end_to_end(tmp_path: Path) -> None:
    root = tmp_path / "eam"
    _write_eam(root)
    records = scan_eam(root)
    assert len(records) == 5
    photos = select_canonical(records)
    rows = build_registry(photos, _md5(photos))
    splits_dir = tmp_path / "splits"
    write_csv_gz(splits_dir / "registry.csv.gz", rows, REGISTRY_COLUMNS)
    split_rows = [
        {
            "image_id": r["image_id"],
            "patient_id": r["patient_id"],
            "group_id": "EAM-G-" + r["patient_id"][-6:],
            "grade": r["grade"],
            "split": s,
        }
        for r, s in zip(rows, ["test", "val", "train", "train"], strict=True)
    ]
    write_csv_gz(splits_dir / "split.csv.gz", split_rows, SPLIT_COLUMNS)
    names = ("registry.csv.gz", "split.csv.gz")
    (splits_dir / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(splits_dir / n)}  {n}\n" for n in names)
    )

    loaded = load_clean_split(splits_dir / "split.csv.gz", splits_dir / "registry.csv.gz", root)
    assert {k: len(v) for k, v in loaded.items()} == {"train": 2, "val": 1, "test": 1}
    rec = loaded["test"][0]
    assert Path(rec["file_path"]).exists() and rec["dr_grade"] == int(rows[0]["grade"])

    # A frozen file that changes on disk is rejected.
    write_csv_gz(splits_dir / "split.csv.gz", split_rows[:-1], SPLIT_COLUMNS)
    with pytest.raises(ValueError, match="SHA256SUMS"):
        load_clean_split(splits_dir / "split.csv.gz", splits_dir / "registry.csv.gz", root)


SPLITS_DIR = Path(__file__).resolve().parent.parent / "data" / "splits"


@pytest.mark.skipif(
    not (SPLITS_DIR / "SHA256SUMS").exists(), reason="frozen split files not present"
)
def test_committed_split_files_are_frozen_and_leak_free() -> None:
    from src.clean_split import verify_checksums

    names = tuple(
        line.split(maxsplit=1)[1] for line in (SPLITS_DIR / "SHA256SUMS").read_text().splitlines()
    )
    verify_checksums(SPLITS_DIR, names)  # any edit to a frozen file fails here

    registry = read_csv_gz(SPLITS_DIR / "eam_id_registry.csv.gz")
    split = read_csv_gz(SPLITS_DIR / "eam_clean_v1.csv.gz")
    assert len({r["image_id"] for r in registry}) == len(registry)
    assert [r["image_id"] for r in registry] == [
        f"EAM-I-{n:06d}" for n in range(1, len(registry) + 1)
    ]
    reg = {r["image_id"]: r for r in registry}
    assert all(reg[r["image_id"]]["status"] == "active" for r in split)
    assert len(split) == sum(r["status"] == "active" for r in registry)
    for key in ("patient_id", "group_id"):
        spans = Counter()
        seen: dict[str, str] = {}
        for r in split:
            if seen.setdefault(r[key], r["split"]) != r["split"]:
                spans[r[key]] += 1
        assert not spans, f"{key} spans splits"
