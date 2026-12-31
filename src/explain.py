"""Saliency heatmaps for the SwinV2 DR grader: Grad-CAM, occlusion, and checks on the maps.

Status: future work. Tested on a randomly initialised SwinV2 only; not yet run on the published
weights, and not shown in the workbench. See docs/explainability.md.

Why these two methods
---------------------
* Grad-CAM works on any layer that keeps a spatial token grid. SwinV2 has no CLS token: the
  classifier averages the final 16x16 token grid (at 512 px input), so the last block of a stage
  is a natural Grad-CAM layer once its (B, H*W, C) tokens are reshaped to (B, C, H, W).
  Stage 4 gives a 16x16 map (one cell = 32x32 input pixels), stage 3 a 32x32 map (16x16 px).
* Occlusion is model-agnostic: grey out a patch, see how much the target probability drops.
  It is slower but does not depend on gradients, so it is a useful cross-check of Grad-CAM.
* Attention rollout is not used: Swin attends inside shifted local windows and has no CLS
  token, so ViT-style rollout has no single query to roll out from.

Coordinates: every map is computed in model-input space (the processor squashes each image to
a square, e.g. 512x512). Masks used for checks are squashed the same way, and maps are resized
back to the original aspect ratio only for display.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from src.constants import CALIBRATION_FILENAME, ICDR_LABELS, REFERABLE_DR_THRESHOLD

Target = int | str  # class index, "pred" (arg-max class) or "referable" (grades >= 2 vs < 2)


# --------------------------------------------------------------------------------------------
# Model loading and targets
# --------------------------------------------------------------------------------------------


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_classifier(model_dir: Path | str, device: torch.device | None = None):
    """Load a fine-tuned checkpoint (save_pretrained folder) plus its fitted temperature."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    model_dir = Path(model_dir)
    device = device or pick_device()
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).to(device).eval()
    temperature = 1.0
    calib = model_dir / CALIBRATION_FILENAME
    if calib.exists():
        temperature = float(json.loads(calib.read_text()).get("temperature", 1.0))
    return model, processor, temperature


def preprocess(processor, image: Image.Image, device: torch.device) -> torch.Tensor:
    """Same path as training/evaluation: RGB PIL image -> HF processor -> (1, 3, S, S)."""
    pv = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
    return pv.to(device)


def target_score(logits: torch.Tensor, target: Target) -> torch.Tensor:
    """Scalar score per image whose gradient defines the Grad-CAM map.

    "referable" uses the log-odds log P(grade >= 2) - log P(grade < 2), so the map answers
    "what pushes this eye towards referral", which is meaningful even when the prediction is No DR.
    """
    if target == "referable":
        k = REFERABLE_DR_THRESHOLD
        return torch.logsumexp(logits[:, k:], dim=1) - torch.logsumexp(logits[:, :k], dim=1)
    if target == "pred":
        idx = logits.argmax(dim=1)
    else:
        idx = torch.full((logits.shape[0],), int(target), device=logits.device, dtype=torch.long)
    return logits.gather(1, idx[:, None]).squeeze(1)


def target_probability(
    logits: torch.Tensor, target: Target, temperature: float = 1.0
) -> torch.Tensor:
    """Calibrated probability of the target: one grade, or P(grade >= 2) for "referable"."""
    probs = torch.softmax(logits / temperature, dim=1)
    if target == "referable":
        return probs[:, REFERABLE_DR_THRESHOLD:].sum(dim=1)
    if target == "pred":
        raise ValueError("resolve 'pred' to a class index before calling target_probability")
    return probs[:, int(target)]


def resolve_target(logits: torch.Tensor, target: Target) -> int | str:
    """Turn "pred" into the concrete class index so every map explains the same thing."""
    if target == "pred":
        return int(logits.argmax(dim=1)[0].item())
    return target if target == "referable" else int(target)


def target_label(target: int | str) -> str:
    return "referable DR (grade >= 2)" if target == "referable" else ICDR_LABELS[int(target)]


def upsample(heat: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a 2-D map to (height, width)."""
    t = torch.from_numpy(np.ascontiguousarray(heat, dtype=np.float32))[None, None]
    out = F.interpolate(t, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
    return _normalise(out)


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    m = m - m.min()
    peak = m.max()
    return m / peak if peak > 0 else m


# --------------------------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------------------------


def stage_module(model, stage: int) -> torch.nn.Module:
    """Last transformer block of a SwinV2 stage (1-4). Its output is (B, H*W, C) tokens."""
    backbone = getattr(model, "swinv2", None) or getattr(model, "swin", None)
    if backbone is None:
        raise ValueError(f"Expected a Swin/SwinV2 classifier, got {type(model).__name__}")
    layers = backbone.encoder.layers
    if not 1 <= stage <= len(layers):
        raise ValueError(f"stage must be in 1..{len(layers)}, got {stage}")
    return layers[stage - 1].blocks[-1]


def tokens_to_grid(tokens: torch.Tensor) -> torch.Tensor:
    """(B, H*W, C) row-major tokens -> (B, C, H, W). Assumes a square grid (square input)."""
    b, n, c = tokens.shape
    side = isqrt(n)
    if side * side != n:
        raise ValueError(f"token count {n} is not a square grid")
    return tokens.reshape(b, side, side, c).permute(0, 3, 1, 2)


@contextmanager
def _capture_output(module: torch.nn.Module) -> Iterator[dict]:
    store: dict = {}

    def hook(_mod, _inp, out):
        store["act"] = out[0] if isinstance(out, tuple) else out

    handle = module.register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()


def grad_cam(
    model, pixel_values: torch.Tensor, target: Target = "pred", stage: int = 4
) -> tuple[np.ndarray, torch.Tensor]:
    """Grad-CAM at one SwinV2 stage. Returns (map in [0, 1] at token resolution, logits).

    Uses torch.autograd.grad on the captured activation, so no parameter .grad is touched.
    """
    model.eval()
    with torch.enable_grad(), _capture_output(stage_module(model, stage)) as store:
        logits = model(pixel_values=pixel_values).logits
        score = target_score(logits, target).sum()
        act = store["act"]
        (grads,) = torch.autograd.grad(score, act)
    a = tokens_to_grid(act.detach())  # (1, C, h, w)
    g = tokens_to_grid(grads.detach())
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * a).sum(dim=1))[0]
    return _normalise(cam.float().cpu().numpy()), logits.detach()


# --------------------------------------------------------------------------------------------
# Occlusion
# --------------------------------------------------------------------------------------------


@torch.no_grad()
def occlusion_map(
    model,
    pixel_values: torch.Tensor,
    target: int | str,
    temperature: float = 1.0,
    patch: int = 64,
    stride: int = 32,
    batch_size: int = 16,
) -> tuple[np.ndarray, float]:
    """Drop in target probability when each patch is replaced by the dataset mean colour.

    pixel_values are already normalised, so 0 == ImageNet mean colour. Returns (map in [0, 1]
    at input resolution, baseline probability). Negative drops (occluding helps) are clipped.
    """
    if target == "pred":
        raise ValueError("resolve 'pred' with resolve_target() first")
    _, _, h, w = pixel_values.shape
    logits = model(pixel_values=pixel_values).logits
    base = float(target_probability(logits, target, temperature)[0])
    ys = list(range(0, max(h - patch, 0) + 1, stride))
    xs = list(range(0, max(w - patch, 0) + 1, stride))
    boxes = [(y, x) for y in ys for x in xs]
    heat = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for i in range(0, len(boxes), batch_size):
        chunk = boxes[i : i + batch_size]
        batch = pixel_values.repeat(len(chunk), 1, 1, 1)
        for j, (y, x) in enumerate(chunk):
            batch[j, :, y : y + patch, x : x + patch] = 0.0
        probs = target_probability(model(pixel_values=batch).logits, target, temperature)
        drops = (base - probs).clamp(min=0).float().cpu().numpy()
        for (y, x), d in zip(chunk, drops, strict=True):
            heat[y : y + patch, x : x + patch] += d
            count[y : y + patch, x : x + patch] += 1
    heat = np.divide(heat, count, out=np.zeros_like(heat), where=count > 0)
    return _normalise(heat), base


# --------------------------------------------------------------------------------------------
# Checks on the maps
# --------------------------------------------------------------------------------------------


def fundus_mask(rgb: np.ndarray, threshold: int = 15) -> np.ndarray:
    """Boolean mask of the circular fundus (largest bright component, holes filled)."""
    grey = np.asarray(rgb, dtype=np.float32)
    if grey.ndim == 3:
        grey = grey[..., :3].max(axis=2)  # red channel usually carries the disc edge
    mask = grey > threshold
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    mask = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(mask)


def rim_stats(heat: np.ndarray, fundus: np.ndarray, rim_fraction: float = 0.1) -> dict:
    """How much heatmap mass sits on the bright outer rim of the fundus disc.

    The rim is the band within rim_fraction x (disc radius) of the disc edge. Enrichment > 1
    means the map prefers the rim over the interior (Zhang et al. 2025 saw this for mild DR).
    """
    fundus = fundus.astype(bool)
    if fundus.sum() == 0:
        nan = float("nan")
        return {"rim_area_frac": nan, "rim_mass_frac": nan, "rim_enrichment": nan}
    dist = ndimage.distance_transform_edt(fundus)
    rim = fundus & (dist <= rim_fraction * dist.max())
    mass = heat * fundus
    total = float(mass.sum())
    area_frac = float(rim.sum() / fundus.sum())
    mass_frac = float(mass[rim].sum() / total) if total > 0 else float("nan")
    outside = float((heat * ~fundus).sum() / heat.sum()) if heat.sum() > 0 else float("nan")
    return {
        "rim_area_frac": area_frac,
        "rim_mass_frac": mass_frac,
        "rim_enrichment": mass_frac / area_frac if area_frac > 0 else float("nan"),
        "outside_fundus_mass_frac": outside,
    }


def lesion_stats(
    heat: np.ndarray, lesions: np.ndarray, fundus: np.ndarray | None = None, tolerance_px: int = 8
) -> dict:
    """Compare a heatmap with an expert lesion mask (same resolution).

    * mass_frac: share of heatmap mass (inside the fundus) that falls on lesion pixels.
    * enrichment: mass_frac / lesion area fraction (1 = no better than spreading evenly).
    * pointing_hit: the map's peak lands on a lesion, after dilating lesions by tolerance_px
      (maps are coarse: one stage-4 cell is 32 px and one occlusion patch 64 px at 512 input).
    """
    lesions = lesions.astype(bool)
    region = fundus.astype(bool) if fundus is not None else np.ones_like(lesions)
    if lesions.sum() == 0:
        return {
            "lesion_area_frac": 0.0,
            "mass_frac": float("nan"),
            "enrichment": float("nan"),
            "pointing_hit": None,
        }
    mass = heat * region
    total = float(mass.sum())
    area_frac = float((lesions & region).sum() / max(region.sum(), 1))
    mass_frac = float(mass[lesions].sum() / total) if total > 0 else float("nan")
    tol = ndimage.binary_dilation(lesions, iterations=tolerance_px) if tolerance_px > 0 else lesions
    peak = np.unravel_index(int(np.argmax(mass)), mass.shape)
    return {
        "lesion_area_frac": area_frac,
        "mass_frac": mass_frac,
        "enrichment": mass_frac / area_frac if area_frac > 0 else float("nan"),
        "pointing_hit": bool(tol[peak]),
    }


def randomised_copy(model, stages: tuple[int, ...] = (4,), seed: int = 0):
    """Copy of the model with the classifier and the given stages re-initialised.

    Cascading-randomisation sanity check (Adebayo et al. 2018): if heatmaps barely change when
    the learned top layers are destroyed, they show image structure, not what the model learned.
    """
    torch.manual_seed(seed)
    clone = copy.deepcopy(model)
    backbone = getattr(clone, "swinv2", None) or clone.swin
    targets = [clone.classifier] + [backbone.encoder.layers[s - 1] for s in stages]
    for root in targets:
        for mod in root.modules():
            if isinstance(mod, torch.nn.Linear):
                torch.nn.init.trunc_normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    torch.nn.init.zeros_(mod.bias)
    return clone.eval()


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a.ravel(), b.ravel()).statistic)


# --------------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------------


def overlay(
    rgb: np.ndarray,
    heat: np.ndarray,
    alpha: float = 0.45,
    cmap: str = "jet",
    fundus: np.ndarray | None = None,
) -> np.ndarray:
    """Blend a [0, 1] heatmap (same H, W as rgb) onto an RGB uint8 image."""
    import matplotlib

    colours = matplotlib.colormaps[cmap](heat)[..., :3]
    weight = alpha * np.clip(heat, 0, 1)[..., None] ** 0.5  # faint where the map is cold
    if fundus is not None:
        weight = weight * fundus[..., None]
    base = np.asarray(rgb, dtype=np.float32)[..., :3] / 255.0
    out = (1 - weight) * base + weight * colours
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


@dataclass
class Explanation:
    """Everything one image needs for display: input-space maps plus probabilities."""

    image: Image.Image  # original image (RGB)
    square_rgb: np.ndarray  # image squashed to model input size (what the model saw)
    probs: np.ndarray  # calibrated class probabilities
    target: int | str
    maps: dict[str, np.ndarray]  # method name -> [0, 1] map at model input size
    fundus: np.ndarray  # fundus mask at model input size

    def display_map(self, name: str, long_side: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """(rgb, heat) at the original aspect ratio, long side resized for display."""
        w, h = self.image.size
        scale = long_side / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = np.asarray(self.image.convert("RGB").resize(size, Image.BILINEAR))
        heat = upsample(self.maps[name], (size[1], size[0]))
        return rgb, heat


def explain_image(
    model,
    processor,
    image: Image.Image,
    device: torch.device,
    temperature: float = 1.0,
    target: Target = "pred",
    stages: tuple[int, ...] = (4, 3),
    occlusion: bool = True,
    occlusion_patch: int = 64,
    occlusion_stride: int = 32,
) -> Explanation:
    """Grad-CAM at each stage in `stages` (key gradcam_s<stage>) and, if asked, occlusion."""
    image = image.convert("RGB")
    pv = preprocess(processor, image, device)
    side = pv.shape[-1]
    with torch.no_grad():
        logits = model(pixel_values=pv).logits
    resolved = resolve_target(logits, target)  # every map explains the same class
    maps: dict[str, np.ndarray] = {}
    for stage in stages:
        cam, _ = grad_cam(model, pv, resolved, stage)
        maps[f"gradcam_s{stage}"] = upsample(cam, (side, side))
    if occlusion:
        maps["occlusion"], _ = occlusion_map(
            model, pv, resolved, temperature, patch=occlusion_patch, stride=occlusion_stride
        )
    probs = torch.softmax(logits.float() / temperature, dim=1)[0].cpu().numpy()
    square = np.asarray(image.resize((side, side), Image.BICUBIC))
    return Explanation(image, square, probs, resolved, maps, fundus_mask(square))
