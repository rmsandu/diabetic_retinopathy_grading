"""Streamlit heatmap viewer for the DR grader.

Standalone:
    streamlit run app/heatmap_viewer.py -- --model-dir models/clean_v1_A_ce_512

Inside the clinical review app:
    from app.heatmap_viewer import render_heatmap_panel
    render_heatmap_panel(model, processor, temperature, pil_image, device)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import ICDR_COLORS, ICDR_LABELS
from src.explain import (
    explain_image,
    load_classifier,
    overlay,
    pick_device,
    rim_stats,
    target_label,
)

METHODS = {
    "Grad-CAM, stage 4 (coarse, 16x16)": "gradcam_s4",
    "Grad-CAM, stage 3 (finer, 32x32)": "gradcam_s3",
    "Occlusion (slow, model-agnostic)": "occlusion",
}
TARGETS = {
    "Predicted grade": "pred",
    "Referable DR (grade 2 or more)": "referable",
    **{f"Grade {g}: {name}": g for g, name in ICDR_LABELS.items()},
}
CAVEAT = (
    "The heatmap shows which image regions changed the model's score most. It is not a lesion "
    "segmentation, and a plausible-looking map does not mean the grade is right. One stage-4 cell "
    "covers about 1/16 of the image width, far larger than a microaneurysm."
)


@st.cache_resource(show_spinner="Loading model...")
def _load(model_dir: str):
    device = pick_device()
    model, processor, temperature = load_classifier(model_dir, device)
    return model, processor, temperature, device


@st.cache_data(show_spinner="Computing heatmap...", max_entries=32)
def _explain_cached(_model, _processor, temperature, _device, image_bytes: bytes, target,
                    occlusion: bool, cache_key: str):
    import io

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return explain_image(_model, _processor, img, _device, temperature, target,
                         stages=(4, 3), occlusion=occlusion)


def render_heatmap_panel(model, processor, temperature: float, image: Image.Image, device,
                         key: str = "hm", model_id: str = "") -> None:
    """Heatmap controls + overlay for one image. Safe to call inside an existing Streamlit page."""
    import io

    c1, c2, c3 = st.columns([2, 2, 1])
    method_label = c1.selectbox("Heatmap method", list(METHODS), key=f"{key}_method")
    target_label_ui = c2.selectbox("Explain", list(TARGETS), key=f"{key}_target")
    alpha = c3.slider("Opacity", 0.0, 1.0, 0.45, 0.05, key=f"{key}_alpha")
    method = METHODS[method_label]
    occlusion = method == "occlusion"

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    data = buf.getvalue()
    ex = _explain_cached(model, processor, temperature, device, data, TARGETS[target_label_ui],
                         occlusion, f"{model_id}:{hash(data)}")

    rgb, heat = ex.display_map(method, long_side=900)
    left, right = st.columns(2)
    left.image(rgb, caption="Input", width="stretch")
    right.image(overlay(rgb, heat, alpha=alpha), width="stretch",
                caption=f"{method_label}: regions that raise '{target_label(ex.target)}'")

    pred = int(np.argmax(ex.probs))
    st.markdown(
        f"**Model grade:** <span style='color:{ICDR_COLORS[pred]}'>{pred} {ICDR_LABELS[pred]}</span> "
        f"({ex.probs[pred]:.0%}); P(referable) {ex.probs[2:].sum():.0%}",
        unsafe_allow_html=True,
    )
    rim = rim_stats(ex.maps[method], ex.fundus)
    if rim["rim_enrichment"] > 1.5:
        st.warning(
            f"Heatmap mass on the outer rim of the fundus is {rim['rim_enrichment']:.1f}x what an "
            "even spread would give. Rim focus is a known shortcut; read this case with care."
        )
    if rim.get("outside_fundus_mass_frac", 0) > 0.25:
        st.warning(f"{rim['outside_fundus_mass_frac']:.0%} of the heatmap lies outside the fundus.")
    st.caption(CAVEAT)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/clean_v1_A_ce_512")
    p.add_argument("--image-dir", default="data/idrid")
    args, _ = p.parse_known_args()

    st.set_page_config(page_title="DR heatmap viewer", layout="wide")
    st.title("Where is the model looking?")
    st.caption("Research prototype. Not for clinical use.")
    model_dir = st.sidebar.text_input("Model folder", args.model_dir)
    if not Path(model_dir).exists():
        st.error(f"Model folder not found: {model_dir}")
        st.stop()
    model, processor, temperature, device = _load(model_dir)
    st.sidebar.write(f"Device: `{device}`, temperature {temperature:.2f}")

    upload = st.sidebar.file_uploader("Fundus image", type=["jpg", "jpeg", "png", "tif", "tiff"])
    image = None
    if upload is not None:
        image = Image.open(upload)
    else:
        files = sorted(p for p in Path(args.image_dir).rglob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}
                       and "segmentation groundtruth" not in str(p).lower()
                       and not p.name.startswith("._"))
        if files:
            names = [str(f.relative_to(args.image_dir)) for f in files]
            choice = st.sidebar.selectbox("...or pick from " + args.image_dir, names)
            image = Image.open(Path(args.image_dir) / choice)
    if image is None:
        st.info("Upload a fundus image in the sidebar.")
        st.stop()
    render_heatmap_panel(model, processor, temperature, image, device, model_id=model_dir)


if __name__ == "__main__":
    main()
