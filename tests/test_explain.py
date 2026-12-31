"""Tests for src/explain.py on a tiny randomly initialised SwinV2 (no download needed)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src import explain

transformers = pytest.importorskip("transformers")

SIDE = 64


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = transformers.Swinv2Config(
        image_size=SIDE, patch_size=4, embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2],
        window_size=4, num_labels=5,
    )
    model = transformers.Swinv2ForImageClassification(cfg).eval()
    processor = transformers.ViTImageProcessor(
        size={"height": SIDE, "width": SIDE}, image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    return model, processor


def fake_fundus(w: int = 120, h: int = 90) -> Image.Image:
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (0.45 * h) ** 2
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[disc] = (180, 80, 40)
    rgb[h // 2 - 3 : h // 2 + 3, w // 2 - 3 : w // 2 + 3] = (240, 230, 120)  # an "exudate"
    return Image.fromarray(rgb)


def test_tokens_to_grid_is_row_major():
    t = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(1, 8, 3)[:, :4]  # (1, 4, 3)
    g = explain.tokens_to_grid(t)
    assert g.shape == (1, 3, 2, 2)
    assert torch.equal(g[0, :, 0, 1], t[0, 1])  # token 1 = row 0, col 1
    assert torch.equal(g[0, :, 1, 0], t[0, 2])


def test_target_score_referable_is_log_odds():
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0]])
    p = torch.softmax(logits, 1)[0]
    expected = torch.log(p[2:].sum()) - torch.log(p[:2].sum())
    assert torch.allclose(explain.target_score(logits, "referable"), expected[None], atol=1e-6)
    assert explain.target_score(logits, "pred").item() == 2.0
    assert explain.target_score(logits, 3).item() == 0.0


@pytest.mark.parametrize("stage,grid", [(4, 2), (3, 4), (2, 8)])
def test_grad_cam_shape_range_and_no_side_effects(tiny, stage, grid):
    model, processor = tiny
    pv = explain.preprocess(processor, fake_fundus(), torch.device("cpu"))
    n_hooks = len(explain.stage_module(model, stage)._forward_hooks)
    cam, logits = explain.grad_cam(model, pv, "referable", stage)
    assert cam.shape == (grid, grid)
    assert cam.min() >= 0 and cam.max() <= 1
    assert logits.shape == (1, 5)
    assert len(explain.stage_module(model, stage)._forward_hooks) == n_hooks  # hook removed
    assert all(p.grad is None for p in model.parameters())  # no parameter grads accumulated


def test_occlusion_map(tiny):
    model, processor = tiny
    pv = explain.preprocess(processor, fake_fundus(), torch.device("cpu"))
    heat, base = explain.occlusion_map(model, pv, 2, patch=16, stride=8, batch_size=4)
    assert heat.shape == (SIDE, SIDE)
    assert 0 <= base <= 1
    assert heat.min() >= 0 and heat.max() <= 1
    with pytest.raises(ValueError):
        explain.occlusion_map(model, pv, "pred")


def test_explain_image_end_to_end(tiny):
    model, processor = tiny
    ex = explain.explain_image(model, processor, fake_fundus(), torch.device("cpu"),
                               temperature=1.2, stages=(4, 3), occlusion_patch=16,
                               occlusion_stride=16)
    assert set(ex.maps) == {"gradcam_s4", "gradcam_s3", "occlusion"}
    assert isinstance(ex.target, int)  # "pred" resolved to a class
    assert np.isclose(ex.probs.sum(), 1.0)
    rgb, heat = ex.display_map("gradcam_s4", long_side=60)
    assert rgb.shape[:2] == heat.shape == (45, 60)  # original 4:3 aspect kept for display
    over = explain.overlay(rgb, heat)
    assert over.shape == rgb.shape and over.dtype == np.uint8


def test_fundus_mask_and_rim_stats():
    img = np.asarray(fake_fundus(200, 200))
    mask = explain.fundus_mask(img)
    assert 0.5 < mask.mean() < 0.75  # disc radius 0.45 -> area ~0.64
    # A map that is hot only on the rim must be enriched there; a centre map must not.
    dist = __import__("scipy").ndimage.distance_transform_edt(mask)
    rim_map = ((dist > 0) & (dist < 5)).astype(np.float32)
    centre_map = (dist > 0.6 * dist.max()).astype(np.float32)
    assert explain.rim_stats(rim_map, mask)["rim_enrichment"] > 3
    assert explain.rim_stats(centre_map, mask)["rim_enrichment"] == 0


def test_lesion_stats():
    heat = np.zeros((50, 50), np.float32)
    heat[10:14, 10:14] = 1.0
    lesion = np.zeros((50, 50), bool)
    lesion[11:13, 11:13] = True
    s = explain.lesion_stats(heat, lesion)
    assert s["pointing_hit"] is True
    assert s["enrichment"] > 50
    far = np.zeros_like(lesion)
    far[40:42, 40:42] = True
    assert explain.lesion_stats(heat, far, tolerance_px=2)["pointing_hit"] is False
    assert np.isnan(explain.lesion_stats(heat, np.zeros_like(lesion))["enrichment"])


def test_randomised_copy_changes_top_only(tiny):
    model, _ = tiny
    clone = explain.randomised_copy(model, stages=(4,))
    assert not torch.equal(clone.classifier.weight, model.classifier.weight)
    first = model.swinv2.encoder.layers[0].blocks[0].attention.output.dense.weight
    first_c = clone.swinv2.encoder.layers[0].blocks[0].attention.output.dense.weight
    assert torch.equal(first, first_c)


def test_explain_image_occlusion_only(tiny):
    model, processor = tiny
    ex = explain.explain_image(model, processor, fake_fundus(), torch.device("cpu"), stages=(),
                               occlusion_patch=16, occlusion_stride=16)
    assert set(ex.maps) == {"occlusion"}


def test_cli_end_to_end(tmp_path, monkeypatch):
    """scripts/explain_heatmaps.py on two image files with the tiny serving-layout model."""
    import json
    import sys

    from scripts import explain_heatmaps
    from tests.tiny_model import make_tiny_model

    model_dir = make_tiny_model(tmp_path / "model")
    images = []
    for i in range(2):
        path = tmp_path / f"eye{i}.png"
        fake_fundus().save(path)
        images.append(str(path))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "explain_heatmaps", "--model-dir", str(model_dir), "--images", *images,
        "--target", "referable", "--occlusion-patch", "16", "--occlusion-stride", "16",
        "--randomisation-check", "--device", "cpu", "--out-dir", str(out),
    ])
    explain_heatmaps.main()
    summary = json.loads((out / "heatmap_summary.json").read_text())
    assert summary["n_images"] == 2
    assert "occlusion.rim_enrichment" in summary["means"]
    assert "occlusion.randomised_rank_corr" in summary["means"]
    assert "gradcam_s4.randomised_rank_corr" in summary["means"]
    assert "gradcam_s3.rim_enrichment" in summary["means"]
    assert (out / "contact_sheet.png").exists()
    assert sorted(p.name for p in (out / "panels").iterdir()) == ["eye0.png", "eye1.png"]
