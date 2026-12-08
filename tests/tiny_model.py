"""A tiny random-weights SwinV2 with the serving model's folder layout (no trained weights needed).

Used by the tests, and by CI to build the Docker image without the real 105 MB checkpoint:
    python tests/tiny_model.py models/clean_v1_A_ce_512
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import Swinv2Config, Swinv2ForImageClassification

REPO = Path(__file__).resolve().parents[1]
LABELS = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


def make_tiny_model(out: Path) -> Path:
    """Write config.json, model.safetensors, preprocessor_config.json and calibration.json to out."""
    pre = json.loads((REPO / "models/clean_v1_A_ce_512/preprocessor_config.json").read_text())
    cfg = Swinv2Config(
        image_size=64, patch_size=4, embed_dim=24, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2],
        window_size=4, num_labels=5,
        id2label=dict(enumerate(LABELS)), label2id={v: k for k, v in enumerate(LABELS)},
    )
    torch.manual_seed(0)
    out.mkdir(parents=True, exist_ok=True)
    Swinv2ForImageClassification(cfg).save_pretrained(out)
    pre["size"] = {"height": 64, "width": 64}
    (out / "preprocessor_config.json").write_text(json.dumps(pre))
    (out / "calibration.json").write_text(
        json.dumps({"temperature": 1.5, "uncertainty_max_prob": 0.65, "uncertainty_margin": 0.15})
    )
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(f"Tiny model written to {make_tiny_model(Path(sys.argv[1]))}")
