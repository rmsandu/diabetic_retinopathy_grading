"""Image-quality gate: the one place the quality measures and rules live.

Used before the model by the API and the batch scorer (src/inference.py), and on the whole dataset
by scripts/image_quality_scan.py + scripts/data_overview.py, so the numbers in the data overview
are the rules the app applies.

The gate is deliberately lenient. Only two kinds of image are refused (tier "unusable", no grade):
  black   mean fundus brightness < 18 or green-channel std < 1.5: no retina visible
  noisy   pixel-noise estimate >= 8 at the 512 px the model sees: the photo is buried in noise
Everything else is graded; these flags only add a warning (tier "poor"):
  noisy_warning  pixel-noise estimate 3-8: grainy; the model already under-grades such photos
  washed_out   >= 60% of the fundus disc saturated
  very_dark    mean fundus brightness 18-22
  overexposed  25-60% of the disc saturated
  blurry       Laplacian variance of the green channel < 16

Why refuse black and noisy frames: the model does not say "I cannot see". It calls black frames
No DR (docs/data_overview.md), and on IDRiD photos with added Gaussian noise it drifts to No DR as
the noise grows: at noise >= ~14 every image, PDR included, is called No DR at 96-98% confidence.
Real photos stay far below the threshold: the noisiest of all 88,710 EAM and 516 IDRiD images
scores 2.8 (median 0.4 / 0.9). Between noise 3 and 8 the model is measurably worse (referable
sensitivity 0.90 -> 0.74, more diseased photos called No DR) and its own uncertainty flag does not
notice, so those photos are graded with the "noisy_warning" flag. Blur shows the same drift
(docs/noise_failure_mode.md section 10), so the blurry and very_dark warnings say so too.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIDE = 512  # measures are taken on the fundus crop resized to the model's input size
BG_THRESHOLD = 15  # gray level separating the black camera background from the fundus
LOAD_MAX_SIDE = 1100

BLACK_MEAN_LUM = 18.0
BLACK_GREEN_STD = 1.5
NOISY_SIGMA = 8.0
NOISY_WARNING_SIGMA = 3.0
WASHED_OUT_SAT = 0.60
DARK_MEAN_LUM = 22.0
OVEREXPOSED_SAT = 0.25
BLURRY_SHARPNESS = 16.0

ImageSource = str | Path | bytes | Image.Image


@dataclass(frozen=True)
class Rule:
    name: str
    tier: str  # "unusable" (no grade) or "poor" (graded, with a warning)
    description: str
    applies: Callable  # measures (dict or DataFrame) -> bool or boolean Series


# Order matters only for the data overview, where each image is counted under its first flag.
RULES: tuple[Rule, ...] = (
    Rule("black", "unusable", "Black / near-black frame",
         lambda q: (q["mean_lum"] < BLACK_MEAN_LUM) | (q["green_std"] < BLACK_GREEN_STD)),
    Rule("noisy", "unusable", "Unreadable noise (noise >= 8)",
         lambda q: q["noise_sigma"] >= NOISY_SIGMA),
    Rule("noisy_warning", "poor", "Grainy (noise 3-8)",
         lambda q: (q["noise_sigma"] >= NOISY_WARNING_SIGMA) & (q["noise_sigma"] < NOISY_SIGMA)),
    Rule("washed_out", "poor", "Washed out (>=60% saturated)",
         lambda q: q["sat_frac"] >= WASHED_OUT_SAT),
    Rule("very_dark", "poor", "Very dark (retina barely visible)",
         lambda q: (q["mean_lum"] >= BLACK_MEAN_LUM) & (q["mean_lum"] < DARK_MEAN_LUM)),
    Rule("overexposed", "poor", "Partly over-exposed (25-60%)",
         lambda q: (q["sat_frac"] >= OVEREXPOSED_SAT) & (q["sat_frac"] < WASHED_OUT_SAT)),
    Rule("blurry", "poor", "Blurry / hazy",
         lambda q: q["sharpness"] < BLURRY_SHARPNESS),
)
MEASURE_KEYS = ("mean_lum", "green_std", "sat_frac", "sharpness", "noise_sigma")
REASONS = {
    "black": "the image is black, no retina is visible",
    "noisy": "the image is buried in noise, no retinal detail is readable",
}
WARNINGS = {
    "noisy_warning": "the photo is grainy; on grainy photos the model tends to grade too low (towards "
                     "No DR) without flagging itself as uncertain",
    "washed_out": "most of the retina is over-exposed",
    "very_dark": "the photo is very dark; on very dark photos the model tends to grade too low",
    "overexposed": "part of the retina is over-exposed",
    "blurry": "the photo is blurry; on blurry photos the model tends to grade too low (towards No DR)",
}


def load_rgb(source: ImageSource, max_side: int = LOAD_MAX_SIDE) -> np.ndarray:
    """RGB array of at most ~max_side px. Files and bytes use the fast JPEG draft decoder."""
    if isinstance(source, Image.Image):
        img = source.convert("RGB")
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side))
        return np.asarray(img)
    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as img:
        img.draft("RGB", (max_side, max_side))  # fast downscale for the 4288x2848 IDRiD photos
        return np.asarray(img.convert("RGB"))


def measure(rgb: np.ndarray) -> dict:
    """Quality measures of one photo (computed after cropping to the fundus and resizing to 512 px).

    fov_frac     share of pixels brighter than the black background in the full frame
    max_lum      99.9th percentile of gray in the full frame (all-black frames stay < ~20)
    mean_lum     mean gray inside the fundus disc
    green_std    contrast: std of the green channel inside the (eroded) disc
    sat_frac     share of disc pixels with gray >= 245 (over-exposure / flare)
    sharpness    variance of the Laplacian of the green channel inside the disc (blur)
    noise_sigma  pixel-noise estimate (Immerkaer 1996) of the green channel inside the disc
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask_full = gray > BG_THRESHOLD
    out = {
        "fov_frac": float(mask_full.mean()),
        "max_lum": float(np.percentile(gray, 99.9)),
    }
    if mask_full.sum() < 100:
        return out | {"mean_lum": float(gray.mean()), "green_std": 0.0, "sat_frac": 0.0,
                      "sharpness": 0.0, "noise_sigma": 0.0}
    rows = np.where(mask_full.any(axis=1))[0]
    cols = np.where(mask_full.any(axis=0))[0]
    crop = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    crop = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    g = crop[..., 1]
    gr = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    disc = gr > BG_THRESHOLD
    inner = cv2.erode(disc.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if inner.sum() < 100:
        inner = disc
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3)
    # Immerkaer (1996) fast noise estimate: a 3x3 kernel that cancels smooth structure.
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    resid = np.abs(cv2.filter2D(g.astype(np.float32), cv2.CV_32F, k))
    return out | {
        "mean_lum": float(gr[disc].mean()),
        "green_std": float(g[inner].std()),
        "sat_frac": float((gr[disc] >= 245).mean()),
        "sharpness": float(lap[inner].var()),
        "noise_sigma": float(np.sqrt(np.pi / 2) / 6 * resid[inner].mean()),
    }


def classify(measures: dict) -> dict:
    """Tier, flags and a human-readable reason for one image's measures."""
    flags = [r.name for r in RULES if bool(r.applies(measures))]
    tiers = {r.name: r.tier for r in RULES}
    refused = [f for f in flags if tiers[f] == "unusable"]
    if refused:  # a black frame is also "blurry"; only the reason for refusing it matters
        flags = refused
    tier = "unusable" if refused else "poor" if flags else "ok"
    reason = None
    if refused:
        reason = ("Image quality insufficient: " + "; ".join(REASONS[f] for f in refused)
                  + ". The model is not reliable on such images, so no grade is given. "
                  "Retake the photo or grade it manually.")
    elif flags:
        reason = ("Reduced image quality: " + "; ".join(WARNINGS[f] for f in flags)
                  + ". A grade is given, but check it by eye and retake the photo if you can.")
    return {
        "tier": tier,
        "flags": flags,
        "reason": reason,
        "measures": {k: round(float(measures[k]), 4) for k in MEASURE_KEYS},
    }


def assess(source: ImageSource) -> dict:
    """Measure and classify one image (path, bytes or PIL image)."""
    return classify(measure(load_rgb(source)))


def flag_frame(q):
    """Vectorised classify() for a DataFrame of measures: adds `flag` (first matching rule) and `tier`."""
    q = q.copy()
    q["flag"] = ""
    for rule in reversed(RULES):  # first rule in RULES wins
        q.loc[rule.applies(q), "flag"] = rule.name
    q["tier"] = q.flag.map({r.name: r.tier for r in RULES}).fillna("ok")
    return q
