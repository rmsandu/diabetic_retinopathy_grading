"""CPU-only unit tests for calibration, uncertainty, dataset discovery, and stratified subsampling."""

from __future__ import annotations

import csv
import hashlib
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import download_data
from scripts.download_data import (
    discover_eam_splits,
    load_idrid_records,
    validate_idrid_counts,
    verify_md5,
)
from scripts.train_swin import stratified_subsample_indices
from src.calibration import assess_uncertainty, compute_ece, fit_temperature, softmax_np


def test_fit_temperature_reduces_nll_and_ece() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 4.0, size=(300, 5))
    # Overconfident wrong logits
    labels = np.argmax(logits, axis=1)
    flip = rng.random(300) < 0.35
    labels[flip] = (labels[flip] + 1) % 5

    res = fit_temperature(logits, labels)
    assert res["temperature"] > 1.0
    assert res["nll_after"] <= res["nll_before"]
    assert res["ece_after"] <= res["ece_before"]


def test_assess_uncertainty_flags_low_conf_and_narrow_margin() -> None:
    unc_low, reason_low = assess_uncertainty(np.array([0.45, 0.20, 0.15, 0.10, 0.10]))
    assert unc_low is True
    assert reason_low is not None

    unc_margin, _ = assess_uncertainty(np.array([0.52, 0.44, 0.02, 0.01, 0.01]))
    assert unc_margin is True

    unc_ok, reason_ok = assess_uncertainty(np.array([0.88, 0.06, 0.03, 0.02, 0.01]))
    assert unc_ok is False
    assert reason_ok is None


def test_compute_ece_and_softmax() -> None:
    probs = softmax_np(np.array([[2.0, 0.0, 0.0, 0.0, 0.0]]), temperature=1.0)
    assert np.isclose(probs.sum(), 1.0)
    ece = compute_ece(np.array([[0.9, 0.1, 0.0, 0.0, 0.0]]), np.array([0]))
    assert np.isclose(ece, 0.1, atol=1e-6)


def test_stratified_subsample_preserves_proportions_and_seed() -> None:
    targets = [0] * 500 + [1] * 100 + [2] * 200 + [3] * 100 + [4] * 100
    idx1 = stratified_subsample_indices(targets, max_samples=200, seed=42)
    idx2 = stratified_subsample_indices(targets, max_samples=200, seed=42)
    assert idx1 == idx2
    assert len(idx1) == 200
    counts = Counter(targets[i] for i in idx1)
    assert counts[0] == 100
    assert counts[2] == 40


def test_discover_eam_splits_finds_nested_folders(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "eam_root"
    for split in ("train", "val", "test"):
        for c in range(5):
            (root / split / str(c)).mkdir(parents=True, exist_ok=True)
    found = discover_eam_splits(tmp_path)
    assert set(found.keys()) == {"train", "val", "test"}
    assert found["train"] == root / "train"


def test_load_idrid_records_parses_csv_and_images(tmp_path: Path) -> None:
    train_dir = tmp_path / "B. Disease Grading" / "1. Original Images" / "a. Training Set"
    test_dir = tmp_path / "B. Disease Grading" / "1. Original Images" / "b. Testing Set"
    lbl_dir = tmp_path / "B. Disease Grading" / "2. Groundtruths"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    Image.new("RGB", (32, 32), color=(200, 100, 50)).save(train_dir / "IDRiD_001.jpg")
    Image.new("RGB", (32, 32), color=(180, 90, 40)).save(train_dir / "IDRiD_002.jpg")
    Image.new("RGB", (32, 32), color=(160, 80, 30)).save(test_dir / "IDRiD_001.jpg")

    train_csv = lbl_dir / "a. IDRiD_Disease Grading_Training Labels.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image name", "Retinopathy grade", "Risk of macular edema"])
        writer.writerow(["IDRiD_001", "2", "1"])
        writer.writerow(["IDRiD_002", "0", "0"])

    test_csv = lbl_dir / "b. IDRiD_Disease Grading_Testing Labels.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image name", "Retinopathy grade", "Risk of macular edema"])
        writer.writerow(["IDRiD_001", "4", "2"])

    records = load_idrid_records(tmp_path)
    assert len(records) == 3
    by_id = {r["image_id"]: r for r in records}
    assert by_id["train_IDRiD_001"]["dr_grade"] == 2
    assert by_id["train_IDRiD_001"]["dme_grade"] == 1
    assert by_id["test_IDRiD_001"]["dr_grade"] == 4
    assert by_id["test_IDRiD_001"]["split"] == "test"


def test_verify_md5_accepts_match_and_rejects_mismatch(tmp_path: Path) -> None:
    f = tmp_path / "archive.zip"
    f.write_bytes(b"idrid payload")
    good = hashlib.md5(b"idrid payload").hexdigest()
    verify_md5(f, good)
    verify_md5(f, good.upper())
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        verify_md5(f, "0" * 32)
    with pytest.raises(RuntimeError, match="checksum"):
        verify_md5(f, None)


def test_validate_idrid_counts_requires_official_split() -> None:
    ok = [{"split": "train"}] * 413 + [{"split": "test"}] * 103
    validate_idrid_counts(ok)
    with pytest.raises(RuntimeError, match="Unexpected IDRiD image counts"):
        validate_idrid_counts(ok[:-1])
    with pytest.raises(RuntimeError, match="Unexpected IDRiD image counts"):
        validate_idrid_counts([{"split": "train"}] * 516)


def test_download_idrid_rejects_corrupt_archive_before_extracting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download(url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("B. Disease Grading/marker.txt", "x")

    monkeypatch.setattr(
        download_data,
        "get_idrid_zip_url",
        lambda: ("https://example.invalid/zip", "B. Disease Grading.zip", "0" * 32),
    )
    monkeypatch.setattr(download_data, "_stream_download", fake_download)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        download_data.download_idrid(tmp_path)
    assert not (tmp_path / "idrid" / "B. Disease Grading").exists()


def test_check_grade_folders_rejects_shifted_mapping() -> None:
    download_data.check_grade_folders({str(g): g for g in range(5)})
    with pytest.raises(ValueError, match="grade folders"):
        download_data.check_grade_folders({".cache": 0, "0": 1, "1": 2, "2": 3, "3": 4, "4": 5})


def test_loss_tracker_matches_torch_losses_across_uneven_batches() -> None:
    import torch
    from torch import nn

    from scripts.train_swin import LossTracker

    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(37, 5, generator=gen)
    labels = torch.randint(0, 5, (37,), generator=gen)
    weights = torch.tensor([0.5, 0.9, 0.8, 1.4, 1.3])

    tracker = LossTracker(weights)
    for chunk in (slice(0, 16), slice(16, 32), slice(32, 37)):  # last batch is short
        tracker.update(logits[chunk], labels[chunk])

    assert tracker.ce == pytest.approx(float(nn.CrossEntropyLoss()(logits, labels)), rel=1e-6)
    expected_obj = float(nn.CrossEntropyLoss(weight=weights)(logits, labels))
    assert tracker.objective == pytest.approx(expected_obj, rel=1e-6)

    unweighted = LossTracker()
    unweighted.update(logits, labels)
    assert unweighted.objective == unweighted.ce

    tracker.reset()
    assert tracker.n == 0 and tracker.ce == 0.0


def test_evaluate_split_reports_unweighted_val_loss_and_pinned_qwk() -> None:
    from types import SimpleNamespace

    import torch
    from sklearn.metrics import cohen_kappa_score
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from scripts.train_swin import evaluate_split

    class LogitsPassthrough(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=pixel_values)

    # Grade 1 never occurs in labels or predictions: QWK must still use 0..4 spacing.
    labels = torch.tensor([0, 0, 2, 2, 3, 4, 4, 0])
    preds = torch.tensor([0, 2, 2, 3, 3, 4, 2, 0])
    logits = torch.full((8, 5), -2.0)
    logits[torch.arange(8), preds] = 2.0
    loader = DataLoader(TensorDataset(logits, labels), batch_size=3)
    weights = torch.tensor([0.5, 0.9, 0.8, 1.4, 1.3])

    metrics, *_ = evaluate_split(LogitsPassthrough(), loader, torch.device("cpu"), None, weights)

    assert metrics["val_loss"] == pytest.approx(float(nn.CrossEntropyLoss()(logits, labels)))
    assert metrics["val_train_objective"] == pytest.approx(
        float(nn.CrossEntropyLoss(weight=weights)(logits, labels))
    )
    pinned = cohen_kappa_score(labels, preds, weights="quadratic", labels=list(range(5)))
    unpinned = cohen_kappa_score(labels, preds, weights="quadratic")
    assert pinned != pytest.approx(unpinned)  # the case the labels= argument guards against
    assert metrics["val_qwk"] == pytest.approx(pinned)

    unweighted, *_ = evaluate_split(LogitsPassthrough(), loader, torch.device("cpu"), None)
    assert "val_train_objective" not in unweighted
    assert unweighted["val_loss"] == pytest.approx(metrics["val_loss"])

    from sklearn.metrics import balanced_accuracy_score

    assert unweighted["val_balanced_acc"] == pytest.approx(balanced_accuracy_score(labels, preds))
    assert unweighted["val_kappa"] == pytest.approx(
        cohen_kappa_score(labels, preds, labels=list(range(5)))
    )
    focal, *_ = evaluate_split(LogitsPassthrough(), loader, torch.device("cpu"), None, None, 2.0)
    assert focal["val_train_objective"] < focal["val_loss"]


def test_record_dataset_feeds_hf_transform_dataset(tmp_path: Path) -> None:
    from scripts.train_swin import HFTransformDataset, RecordDataset

    class FakeProcessor:
        def __call__(self, images, return_tensors):
            import torch

            return {"pixel_values": torch.zeros(1, 3, 8, 8) + images.size[0]}

    path = tmp_path / "img.jpg"
    Image.new("RGB", (40, 40), (200, 90, 40)).save(path)
    records = [{"file_path": str(path), "dr_grade": 3}]
    ds = HFTransformDataset(RecordDataset(records), FakeProcessor(), augment="light")
    pixels, label = ds[0]
    assert label == 3 and pixels.shape == (3, 8, 8)
    assert RecordDataset(records).targets == [3]


def test_configure_image_size_sets_processor_and_validates() -> None:
    from types import SimpleNamespace

    from scripts.train_swin import configure_image_size

    proc = SimpleNamespace(size={"height": 256, "width": 256})
    assert configure_image_size(proc, 0) == 256 and proc.size["height"] == 256
    assert configure_image_size(proc, 512) == 512 and proc.size == {"height": 512, "width": 512}
    with pytest.raises(ValueError, match="multiple of 32"):
        configure_image_size(proc, 500)
