"""Tests for the paper sanity checks: dataset version, paper recipe, shortcut test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.paper_check import (
    EAM_V2_COUNTS,
    PAPER_RECIPE,
    EamCounts,
    augmentation_code,
    best_epoch,
    check_dataset_version,
    count_eam,
    is_original_file,
    paper_match_summary,
    patience_exhausted,
    recipe_deviations,
    shortcut_lines,
    shortcut_report,
    should_stop_early,
    subset_metrics,
)

# ---------------------------------------------------------------- check 1: same data


def test_is_original_file_uses_eam_suffix_scheme() -> None:
    assert is_original_file("11182_left-600.jpg") is True
    assert is_original_file("train/2/11182_left-600.jpg") is True
    assert is_original_file("GF-0a1b2c3d4e5f-600.jpg") is True
    assert is_original_file("11182_left-600-FA.jpg") is False
    assert is_original_file("0a1b2c3d4e5f-600-FS-HFA.jpg") is False
    assert is_original_file("random_name.png") is None
    assert augmentation_code("11182_left-600-HBF.jpg") == "-HBF"
    assert augmentation_code("11182_left-600.jpg") == "original"
    assert augmentation_code("x.jpg") == "?"


def _v2_counts() -> EamCounts:
    return EamCounts(
        all={k: list(v) for k, v in EAM_V2_COUNTS["all"].items()},
        original={k: list(v) for k, v in EAM_V2_COUNTS["original"].items()},
        unparsed={"train": 0, "val": 0, "test": 0},
    )


def test_known_v2_counts_pass_every_check() -> None:
    counts = _v2_counts()
    assert counts.total == 143_669
    checks = check_dataset_version(counts)
    assert all(c.ok for c in checks), [c.line() for c in checks if not c.ok]
    pdr = next(c for c in checks if "8.22%" in c.name)
    assert pdr.observed == "8.22%"
    assert "Severe NPDR share here: 6.89%" in pdr.note


def test_changed_counts_fail_the_right_checks() -> None:
    counts = _v2_counts()
    counts.all["val"][3] -= 10  # 10 Severe NPDR files missing in val
    counts.unparsed["test"] = 2
    failed = {c.name for c in check_dataset_version(counts) if not c.ok}
    assert "total files (paper: 143,669)" in failed
    assert "val per-grade counts, all files (EAM v2)" in failed
    assert "every file name fits the EAM -600[-AUG] scheme" in failed
    assert "train per-grade counts, all files (EAM v2)" not in failed


def _make_tree(root: Path, files: dict[str, list[str]]) -> dict[str, Path]:
    for split in ("train", "val", "test"):
        for g in range(5):
            (root / split / str(g)).mkdir(parents=True, exist_ok=True)
    for rel, names in files.items():
        for name in names:
            (root / rel / name).write_bytes(b"")
    return {s: root / s for s in ("train", "val", "test")}


def test_count_eam_counts_originals_augmented_and_unknown(tmp_path: Path) -> None:
    splits = _make_tree(
        tmp_path,
        {
            "train/0": ["1_left-600.jpg", "1_right-600.jpg"],
            "train/3": ["2_left-600.jpg", "2_left-600-FA.jpg", "2_left-600-HBF.jpg"],
            "val/1": ["3_left-600-FS.jpg", "notes.txt", "weird.jpg"],
        },
    )
    counts = count_eam(splits)
    assert counts.all["train"] == [2, 0, 0, 3, 0]
    assert counts.original["train"] == [2, 0, 0, 1, 0]
    assert counts.all["val"] == [0, 2, 0, 0, 0]  # weird.jpg counted, notes.txt ignored
    assert counts.original["val"] == [0, 0, 0, 0, 0]
    assert counts.unparsed == {"train": 0, "val": 1, "test": 0}
    assert counts.unparsed_examples == ["val/1/weird.jpg"]


def test_check_eam_version_script_exit_code(tmp_path: Path) -> None:
    from scripts import check_eam_version

    _make_tree(tmp_path / "eam", {"train/0": ["1_left-600.jpg"]})
    out = tmp_path / "check.json"
    rc = check_eam_version.main(["--eam-dir", str(tmp_path / "eam"), "--out", str(out)])
    assert rc == 1
    saved = json.loads(out.read_text())
    assert saved["all_passed"] is False
    assert saved["counts"]["total"] == 1


# ---------------------------------------------------------------- check 2: same recipe


def test_paper_recipe_values_match_the_paper() -> None:
    assert PAPER_RECIPE["epochs"] == 100
    assert PAPER_RECIPE["lr"] == 4e-4
    assert PAPER_RECIPE["batch_size"] * PAPER_RECIPE["grad_accum"] == 256
    assert PAPER_RECIPE["max_train_samples"] == 0
    assert PAPER_RECIPE["split_manifest"] is None
    assert PAPER_RECIPE["patience"] == 0


def test_recipe_deviations() -> None:
    assert recipe_deviations(dict(PAPER_RECIPE)) == {}
    cfg = {**PAPER_RECIPE, "max_train_samples": 30000, "epochs": 15, "lr": 0.0004}
    assert recipe_deviations(cfg) == {"max_train_samples": (0, 30000), "epochs": (100, 15)}
    cfg = {**PAPER_RECIPE, "split_manifest": Path("data/splits/eam_clean_v1.csv.gz")}
    assert recipe_deviations(cfg) == {"split_manifest": (None, "data/splits/eam_clean_v1.csv.gz")}


def test_stop_after_epochs_and_patience() -> None:
    assert not should_stop_early(14, 15)
    assert should_stop_early(15, 15)
    assert not any(should_stop_early(e, 0) for e in range(1, 101))
    assert not patience_exhausted(50, 0)  # paper: no early stopping
    assert patience_exhausted(5, 5)
    assert not patience_exhausted(4, 5)


def _history() -> list[dict]:
    return [
        {"epoch": 1, "val_acc": 0.70, "val_balanced_acc": 0.55, "val_qwk": 0.80},
        {"epoch": 2, "val_acc": 0.79, "val_balanced_acc": 0.66, "val_qwk": 0.84},
        {
            "epoch": 3,
            "val_acc": 0.78,
            "val_balanced_acc": 0.689,
            "val_qwk": 0.85,
            "val_orig_balanced_acc": 0.52,
        },
        {"epoch": 4, "val_acc": 0.79, "val_balanced_acc": 0.60, "val_qwk": 0.83},
    ]


def test_best_epoch_breaks_ties_on_first_epoch() -> None:
    assert best_epoch(_history(), "val_acc")["epoch"] == 2
    assert best_epoch(_history(), "val_balanced_acc")["epoch"] == 3
    with pytest.raises(ValueError):
        best_epoch([], "val_acc")


def test_paper_match_summary_reports_both_selection_rules() -> None:
    s = paper_match_summary(_history(), 100, {"epochs": (100, 15)})
    bal = s["selection"]["best_val_balanced_acc"]
    acc = s["selection"]["best_val_acc"]
    assert bal["epoch"] == 3 and bal["within_tolerance"]
    assert bal["gap_to_paper_pp"] == pytest.approx(-0.71)
    assert bal["val_orig_balanced_acc"] == 0.52
    assert acc["epoch"] == 2 and not acc["within_tolerance"]  # 66% is 3.6 pp below
    assert s["recipe_deviations"] == {"epochs": [100, 15]}
    assert s["epochs_run"] == 4 and s["planned_epochs"] == 100


# ---------------------------------------------------------------- check 3: shortcut test


def _shortcut_data():
    """Grade 0: originals only, all correct. Grades 1-4: copies always right, originals mostly wrong."""
    names, y, p = [], [], []
    for i in range(10):
        names.append(f"{i}_left-600.jpg")
        y.append(0)
        p.append(0)
    for g in range(1, 5):
        for i in range(4):
            names.append(f"{g}{i}_right-600-FA.jpg")
            y.append(g)
            p.append(g)
        for i in range(4):
            names.append(f"{g}{i}_right-600.jpg")
            y.append(g)
            p.append(g if i == 0 else 0)
    return np.array(y), np.array(p), names


def test_shortcut_report_separates_originals_and_copies() -> None:
    y, p, names = _shortcut_data()
    rep = shortcut_report(y, p, names)
    assert rep["original"]["n"] == 26 and rep["augmented"]["n"] == 16 and rep["n_unparsed"] == 0
    assert rep["augmented"]["recall_per_grade"] == [None, 1.0, 1.0, 1.0, 1.0]
    assert rep["original"]["recall_per_grade"] == [1.0, 0.25, 0.25, 0.25, 0.25]
    assert rep["original"]["balanced_accuracy"] == pytest.approx(0.4)
    assert rep["all"]["balanced_accuracy"] == pytest.approx((1 + 4 * 5 / 8) / 5)
    assert rep["drop_all_to_original_pp"]["balanced_accuracy"] == pytest.approx(30.0)
    assert rep["per_aug_code"]["-FA"]["3"] == {
        "n": 4,
        "recall": 1.0,
        "predicted_grade_counts": [0, 0, 0, 4, 0],
    }
    text = "\n".join(shortcut_lines(rep, "toy"))
    assert "balanced accuracy -30.0 pp" in text


def test_subset_metrics_empty_and_perfect() -> None:
    assert subset_metrics(np.array([], dtype=int), np.array([], dtype=int)) == {"n": 0}
    m = subset_metrics(np.arange(5), np.arange(5))
    assert m["balanced_accuracy"] == 1.0 and m["qwk"] == pytest.approx(1.0)
    assert m["referable_sensitivity"] == 1.0 and m["referable_specificity"] == 1.0


def test_shortcut_script_from_cache(tmp_path: Path) -> None:
    from scripts import shortcut_test

    y, p, names = _shortcut_data()
    logits = np.eye(5)[p] * 5.0
    np.savez_compressed(
        tmp_path / shortcut_test.CACHE_NAME,
        val_logits=logits,
        val_labels=y,
        val_names=np.array(names),
    )
    rc = shortcut_test.main(["--model-dir", str(tmp_path), "--splits", "val", "--from-cache"])
    assert rc == 0
    saved = json.loads((tmp_path / "shortcut_test.json").read_text())
    assert saved["reports"]["val"]["original"]["balanced_accuracy"] == pytest.approx(0.4)
    assert (tmp_path / "shortcut_test.png").stat().st_size > 10_000


# ---------------------------------------------------------------- train_swin flags (need torch)


def test_train_swin_paper_recipe_defaults_and_overrides() -> None:
    pytest.importorskip("torch")
    from scripts.train_swin import parse_args

    args = parse_args(["--recipe", "paper", "--stop-after-epochs", "15"])
    assert args.epochs == 100 and args.stop_after_epochs == 15
    assert args.max_train_samples == 0 and args.patience == 0
    assert args.select_metric == "balanced_acc" and args.split_manifest is None
    assert recipe_deviations(vars(args)) == {}

    args = parse_args(["--recipe", "paper", "--max-train-samples", "30000"])
    assert recipe_deviations(vars(args)) == {"max_train_samples": (0, 30000)}

    args = parse_args([])  # custom recipe keeps the old defaults
    assert args.epochs == 20 and args.select_metric == "qwk" and args.patience == 5

    with pytest.raises(SystemExit):
        parse_args(["--epochs", "10", "--stop-after-epochs", "15"])
