"""Single-image inference for the selected DR grader, shared by the API and the batch scorer.

Pipeline (same as scripts/evaluate_model.py, so served numbers match the validated ones):

    image -> RGB -> AutoImageProcessor (resize to 512x512 bicubic, ImageNet normalise)
          -> Swinv2ForImageClassification -> logits
          -> softmax(logits / T)   T = temperature from calibration.json (fitted on clean val)
          -> grade = argmax, P(referable) = P(grade >= 2), uncertainty flag

Before the model runs, a heuristic quality gate (scripts/image_quality_scan.py thresholds) marks
black or washed-out frames as ungradable: the model gives these a confident "No DR"
(docs/data_overview.md), so no grade is returned for them.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.calibration import assess_uncertainty, softmax_np
from src.constants import (
    CALIBRATION_FILENAME,
    DEFAULT_UNCERTAINTY_MARGIN,
    DEFAULT_UNCERTAINTY_MAX_PROB,
    ICDR_LABELS,
    REFERABLE_DR_THRESHOLD,
)

DEFAULT_SERVING_MODEL_DIR = "models/clean_v1_A_ce_512"
# Pillow's default decompression-bomb guard is ~89 MP; IDRiD photos are 12 MP.
Image.MAX_IMAGE_PIXELS = 50_000_000


def quality_check(img: Image.Image) -> dict:
    """Heuristic gradability flags, thresholds as in scripts/data_overview.py.

    unusable: black (mean fundus brightness < 18 or green std < 1.5) or washed out (>= 60% saturated)
    poor:     very dark (18-22), partly over-exposed (25-60%), blurry (Laplacian var < 16)
    """
    from scripts.image_quality_scan import measure  # needs opencv; imported lazily

    small = img.convert("RGB")
    small.thumbnail((1100, 1100))  # measure() works at 512 px; avoid encoding a 12 MP PNG
    buf = io.BytesIO()
    small.save(buf, format="PNG")
    buf.seek(0)
    q = measure(buf)
    flags = []
    if q["mean_lum"] < 18 or q["green_std"] < 1.5:
        flags.append("black")
    if q["sat_frac"] >= 0.60:
        flags.append("washed_out")
    if 18 <= q["mean_lum"] < 22:
        flags.append("very_dark")
    if 0.25 <= q["sat_frac"] < 0.60:
        flags.append("overexposed")
    if q["sharpness"] < 16:
        flags.append("blurry")
    if {"black", "washed_out"} & set(flags):
        tier = "unusable"
    elif flags:
        tier = "poor"
    else:
        tier = "ok"
    measures = {k: round(float(q[k]), 4) for k in ("mean_lum", "green_std", "sat_frac", "sharpness")}
    return {"tier": tier, "flags": flags, "measures": measures}


def _short_sha256(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Predictor:
    model_dir: Path
    device: torch.device
    model: torch.nn.Module
    processor: AutoImageProcessor
    temperature: float
    max_prob_threshold: float
    margin_threshold: float
    model_version: str
    quality_gate: bool = True

    @classmethod
    def load(
        cls,
        model_dir: str | Path | None = None,
        device: str = "auto",
        quality_gate: bool = True,
    ) -> Predictor:
        model_dir = Path(model_dir or os.environ.get("MODEL_DIR", DEFAULT_SERVING_MODEL_DIR))
        weights = model_dir / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found. Copy the trained run folder (with model.safetensors) here."
            )
        dev = pick_device(device)
        processor = AutoImageProcessor.from_pretrained(model_dir)
        model = AutoModelForImageClassification.from_pretrained(model_dir).to(dev).eval()

        cal_path = model_dir / CALIBRATION_FILENAME
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        version = os.environ.get("MODEL_VERSION") or f"{model_dir.name}@{_short_sha256(weights)}"
        return cls(
            model_dir=model_dir,
            device=dev,
            model=model,
            processor=processor,
            temperature=float(cal.get("temperature", 1.0)),
            max_prob_threshold=float(cal.get("uncertainty_max_prob", DEFAULT_UNCERTAINTY_MAX_PROB)),
            margin_threshold=float(cal.get("uncertainty_margin", DEFAULT_UNCERTAINTY_MARGIN)),
            model_version=version,
            quality_gate=quality_gate,
        )

    @torch.inference_mode()
    def logits(self, images: list[Image.Image]) -> np.ndarray:
        rgb = [im.convert("RGB") for im in images]
        pv = self.processor(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
        return self.model(pixel_values=pv).logits.float().cpu().numpy()

    def predict(self, image: Image.Image) -> dict:
        return self.predict_batch([image])[0]

    def predict_batch(self, images: list[Image.Image]) -> list[dict]:
        all_logits = self.logits(images)
        return [self._format(img, lg) for img, lg in zip(images, all_logits)]

    def _format(self, image: Image.Image, logits: np.ndarray) -> dict:
        probs = softmax_np(logits[None, :], self.temperature)[0]
        grade = int(np.argmax(probs))
        p_ref = float(probs[REFERABLE_DR_THRESHOLD:].sum())
        uncertain, reason = assess_uncertainty(
            probs, self.max_prob_threshold, self.margin_threshold
        )
        quality = quality_check(image) if self.quality_gate else None
        gradable = quality is None or quality["tier"] != "unusable"
        out = {
            "status": "graded" if gradable else "ungradable",
            "pred_grade": grade if gradable else None,
            "pred_label": ICDR_LABELS[grade] if gradable else None,
            "confidence": float(probs[grade]),
            "probabilities": {ICDR_LABELS[k]: float(p) for k, p in enumerate(probs)},
            "p_referable": p_ref,
            # Same rule as the validated referable sens/spec (argmax grade >= 2).
            "referable": (grade >= REFERABLE_DR_THRESHOLD) if gradable else None,
            "uncertain": bool(uncertain),
            "uncertainty_reason": reason,
            "quality": quality,
            "temperature": self.temperature,
            "model_version": self.model_version,
        }
        if not gradable:
            out["uncertainty_reason"] = (
                "Image quality insufficient (" + ", ".join(quality["flags"]) + "); "
                "the model is not reliable on such images. Retake or grade manually."
            )
        return out


def load_image_bytes(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGB")
