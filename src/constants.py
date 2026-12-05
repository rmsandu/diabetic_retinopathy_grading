"""Shared constants, clinical labels, and artifact contracts across training and serving."""

from __future__ import annotations

ICDR_LABELS: dict[int, str] = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

ICDR_DESCRIPTIONS: dict[int, str] = {
    0: "No apparent diabetic retinopathy.",
    1: "Microaneurysms only.",
    2: "More than just microaneurysms, but less than severe NPDR.",
    3: "Extensive intraretinal hemorrhages, venous beading, or IRMA (4-2-1 rule).",
    4: "Neovascularization and/or vitreous/preretinal hemorrhage.",
}

ICDR_COLORS: dict[int, str] = {
    0: "#2E8B57",  # SeaGreen
    1: "#3B82F6",  # Blue
    2: "#F59E0B",  # Amber
    3: "#EA580C",  # Deep Orange
    4: "#DC2626",  # Red
}

REFERABLE_DR_THRESHOLD = 2

DEFAULT_BACKBONE = "microsoft/swinv2-tiny-patch4-window8-256"
DEFAULT_MODEL_DIR = "models/swinv2_dr"
CALIBRATION_FILENAME = "calibration.json"
EVAL_SUMMARY_FILENAME = "eval_summary.json"

DEFAULT_UNCERTAINTY_MAX_PROB = 0.65
DEFAULT_UNCERTAINTY_MARGIN = 0.15

PAPER_CITATION = (
    "Isztl D, Spitznagel T, Somfai GM, Santos R (2026). "
    "Compact vision models match domain-specific foundation models for several retinal imaging "
    "classification tasks: A systematic benchmark. PLoS One 21(8): e0356202."
)
IDRID_CITATION = (
    "Porwal P, Pachade S, Kamble R, et al. (2018). "
    "Indian Diabetic Retinopathy Image Dataset (IDRiD). Data 3(3): 25. "
    "Zenodo record 17219542."
)
EAM_CITATION = (
    "Canipek AS, Çakan M, Aktuğ A (2023). "
    "EyePACS, APTOS, Messidor diabetic retinopathy unified dataset (EAM). Kaggle."
)
