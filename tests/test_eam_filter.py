"""Tests for the original-only EAM filter, focal loss, and class-weight undo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.eam_filter import (
    NoAugmentedImagesFound,
    check_filter_matched,
    compile_pattern,
    filter_samples,
    is_augmented,
)

ORIGINAL_NAMES = [
    "10_left.jpeg",
    "10_right.jpeg",
    "IDx_003.png",
    "20051019_38557_0100_PP.tif",
    "cropped_123.jpg",
]
AUGMENTED_NAMES = [
    "10_left_aug_1.jpeg",
    "aug_10_right.jpeg",
    "10_left_flip.jpeg",
    "10_left_rot90.jpeg",
    "IDx_003_rotated.png",
    "IDx_003-augmented-2.png",
    "10_left_mirror.jpeg",
]


@pytest.mark.parametrize("name", ORIGINAL_NAMES)
def test_default_pattern_keeps_original_names(name: str) -> None:
    assert not is_augmented(Path("/eam/train/0") / name, Path("/eam/train"), compile_pattern(None))


@pytest.mark.parametrize("name", AUGMENTED_NAMES)
def test_default_pattern_drops_augmented_names(name: str) -> None:
    assert is_augmented(Path("/eam/train/3") / name, Path("/eam/train"), compile_pattern(None))


def test_augmented_subfolder_is_dropped_but_split_root_is_ignored() -> None:
    regex = compile_pattern(None)
    assert is_augmented(Path("/data/aug/train/2/augmented/5.jpeg"), Path("/data/aug/train"), regex)
    # "aug" in a folder ABOVE the split root must not trigger the filter.
    assert not is_augmented(Path("/data/aug/train/2/5.jpeg"), Path("/data/aug/train"), regex)


def test_filter_samples_counts_per_class_and_mode_all_keeps_everything() -> None:
    samples = [
        ("/e/train/0/1.jpeg", 0),
        ("/e/train/0/1_aug.jpeg", 0),
        ("/e/train/3/7_flip.jpeg", 3),
        ("/e/train/3/7.jpeg", 3),
    ]
    kept, rep = filter_samples(samples, "/e/train", mode="original")
    assert [p for p, _ in kept] == ["/e/train/0/1.jpeg", "/e/train/3/7.jpeg"]
    assert rep.as_dict()["dropped_per_class"] == [1, 0, 0, 1, 0]
    assert rep.as_dict()["kept_per_class"] == [1, 0, 0, 1, 0]
    kept_all, rep_all = filter_samples(samples, "/e/train", mode="all")
    assert kept_all == samples and rep_all.n_dropped == 0


def test_custom_pattern_for_numbered_copies() -> None:
    samples = [("/e/train/1/10_left.jpeg", 1), ("/e/train/1/10_left_3.jpeg", 1)]
    kept, _ = filter_samples(samples, "/e/train", mode="original", pattern=r"_(left|right)_\d+$")
    assert kept == [("/e/train/1/10_left.jpeg", 1)]


def test_filter_that_matches_nothing_fails_loudly() -> None:
    _, rep = filter_samples([("/e/train/0/1.jpeg", 0)], "/e/train", mode="original")
    with pytest.raises(NoAugmentedImagesFound):
        check_filter_matched(rep, "train")
    check_filter_matched(rep, "train", allow_empty=True)


def _make_eam(root: Path) -> None:
    for split in ("train", "val", "test"):
        for c in range(5):
            d = root / split / str(c)
            d.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(d / f"{c}_orig.png")
            Image.new("RGB", (8, 8)).save(d / f"{c}_orig_aug_1.png")


def test_load_eam_split_filters_imagefolder(tmp_path: Path) -> None:
    pytest.importorskip("torchvision")
    from src.eam_data import load_eam_split

    _make_eam(tmp_path)
    folder, rep = load_eam_split(tmp_path / "train", "train", mode="original")
    assert len(folder) == 5 and rep.n_dropped == 5
    assert folder.targets == [0, 1, 2, 3, 4]
    assert all("aug" not in Path(p).name for p, _ in folder.samples)
    assert folder[0][1] == 0  # __getitem__ uses the filtered samples
    folder_all, _ = load_eam_split(tmp_path / "train", "train", mode="all")
    assert len(folder_all) == 10


def test_audit_script_reports_shapes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.audit_eam_files import audit_split

    _make_eam(tmp_path)
    out = audit_split("train", tmp_path / "train", None, top=5)
    assert out["n_files"] == 10
    assert out["filter"]["n_dropped"] == 5
    assert {s["shape"] for s in out["top_shapes"]} == {"#_orig.png", "#_orig_aug_#.png"}


def test_focal_loss_reduces_to_weighted_ce_at_gamma_zero() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.train_swin import FocalLoss

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(32, 5, generator=g)
    target = torch.randint(0, 5, (32,), generator=g)
    w = torch.tensor([0.3, 0.8, 0.6, 2.0, 1.3])
    ce = torch.nn.CrossEntropyLoss(weight=w)(logits, target)
    assert torch.allclose(FocalLoss(gamma=0.0, weight=w)(logits, target), ce, atol=1e-6)
    assert torch.allclose(
        FocalLoss(gamma=0.0)(logits, target),
        torch.nn.functional.cross_entropy(logits, target),
        atol=1e-6,
    )
    # gamma > 0 down-weights easy examples, so the loss can only shrink.
    assert FocalLoss(gamma=2.0, weight=w)(logits, target) < ce


def test_class_weight_logit_bias_recovers_unweighted_posterior() -> None:
    pytest.importorskip("transformers")
    from scripts.evaluate_model import class_weight_logit_bias
    from src.calibration import softmax_np

    assert class_weight_logit_bias({"class_weights_values": None}) is None
    assert class_weight_logit_bias({}) is None
    w = np.array([0.4, 0.9, 0.7, 1.8, 1.2])
    p_true = np.array([0.6, 0.15, 0.15, 0.04, 0.06])
    # A weighted-CE optimum outputs p_w ∝ w * p.
    weighted_logits = np.log(w * p_true)
    bias = class_weight_logit_bias({"class_weights_values": w.tolist()})
    assert np.allclose(softmax_np(weighted_logits + bias), p_true)
