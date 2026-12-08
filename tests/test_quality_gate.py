"""The lenient quality gate (src/quality_gate.py): only black and noise-buried frames are refused.

Measured noise of the synthetic fundus after JPEG: sigma 5 -> ~2.2, 10 -> ~3.8, 20 -> ~6.4, 150 -> >25.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFilter

pytest.importorskip("cv2")
from src import quality_gate as qg


def fundus(seed: int = 0, size=(800, 600), color=(190, 90, 40)) -> Image.Image:
    """Orange disc with dark vessels and mild noise on a black background."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    d.ellipse([w * 0.1, h * 0.05, w * 0.9, h * 0.95], fill=color)
    for _ in range(40):
        x, y = rng.integers(w * 0.2, w * 0.8), rng.integers(h * 0.2, h * 0.8)
        d.line([x, y, x + rng.integers(-150, 150), y + rng.integers(-150, 150)],
               fill=tuple(int(c * 0.55) for c in color), width=4)
    a = np.asarray(img).astype(np.int16)
    a = a + (rng.integers(-6, 6, a.shape) * (a.sum(axis=2, keepdims=True) > 0))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def add_noise(img: Image.Image, sigma: float, seed: int = 0) -> bytes:
    a = np.asarray(img, np.float32) + np.random.default_rng(seed).normal(0, sigma, (img.height, img.width, 3))
    return jpeg(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))


@pytest.mark.parametrize("source", [
    lambda: fundus(),
    lambda: jpeg(fundus(1)),
    lambda: fundus(2, (2000, 1400)),  # large photo: downscaled before measuring
    lambda: add_noise(fundus(3), 5),  # a little sensor noise is fine (below 3)
])
def test_normal_photos_are_graded(source):
    out = qg.assess(source())
    assert out["tier"] == "ok", out
    assert out["reason"] is None


@pytest.mark.parametrize("img, flag", [
    (lambda: fundus(color=(30, 15, 8)), "very_dark"),
    (lambda: fundus(color=(255, 255, 255)), "washed_out"),
    (lambda: fundus().filter(ImageFilter.GaussianBlur(6)), "blurry"),
    (lambda: add_noise(fundus(3), 10), "noisy_warning"),
    (lambda: add_noise(fundus(3), 20), "noisy_warning"),
])
def test_poor_photos_are_still_graded(img, flag):
    out = qg.assess(img())
    assert out["tier"] == "poor" and flag in out["flags"]
    assert out["reason"].startswith("Reduced image quality") and "A grade is given" in out["reason"]


def test_noise_warning_says_the_model_under_grades():
    out = qg.classify({"mean_lum": 90, "green_std": 20, "sat_frac": 0.0, "sharpness": 200,
                       "noise_sigma": qg.NOISY_WARNING_SIGMA})
    assert out["tier"] == "poor" and out["flags"] == ["noisy_warning"]
    assert "towards No DR" in out["reason"]
    just_below = qg.classify({**out["measures"], "noise_sigma": qg.NOISY_WARNING_SIGMA - 0.01})
    assert just_below["tier"] == "ok" and just_below["reason"] is None


@pytest.mark.parametrize("source, flag", [
    (lambda: Image.new("RGB", (640, 480)), "black"),
    (lambda: jpeg(Image.new("RGB", (600, 600), (2, 2, 2))), "black"),
    (lambda: add_noise(fundus(4, (1024, 680)), 150), "noisy"),
    (lambda: Image.fromarray(np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)), "noisy"),
])
def test_black_and_noisy_frames_are_refused(source, flag):
    out = qg.assess(source())
    assert out["tier"] == "unusable" and flag in out["flags"]
    assert "no grade is given" in out["reason"]


def test_one_rule_set_for_app_and_report():
    """flag_frame (data overview) and classify (app) give the same tiers on the same measures."""
    imgs = [fundus(), Image.new("RGB", (300, 300)), fundus(color=(255, 255, 255)),
            fundus().filter(ImageFilter.GaussianBlur(6))]
    measures = [qg.measure(qg.load_rgb(im)) for im in imgs] + [
        {"fov_frac": 0.8, "max_lum": 250, "mean_lum": 90, "green_std": 20, "sat_frac": 0.0,
         "sharpness": 200, "noise_sigma": sigma} for sigma in (qg.NOISY_SIGMA, qg.NOISY_WARNING_SIGMA)
    ]
    frame = qg.flag_frame(pd.DataFrame(measures))
    app = [qg.classify(m) for m in measures]
    assert frame.tier.tolist() == [a["tier"] for a in app] == ["ok", "unusable", "poor", "poor", "unusable", "poor"]
    assert frame.flag.tolist() == [(a["flags"] or [""])[0] for a in app]
    assert [r.name for r in qg.RULES if r.tier == "unusable"] == ["black", "noisy"]
