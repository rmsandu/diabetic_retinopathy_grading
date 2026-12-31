"""Grad-CAM and occlusion heatmaps for a fine-tuned SwinV2 DR grader, with checks on the maps.

Future work: not yet run on the published weights (see docs/explainability.md).

Examples (run from the repo root):

  # 12 IDRiD example cases: Grad-CAM at stages 4 and 3, and occlusion
  python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
      --idrid-dir data/idrid --out-dir reports/heatmaps/A512_cases

  # Compare heatmaps with IDRiD expert lesion masks (81 segmentation images)
  python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
      --idrid-seg-dir data/idrid_seg --target referable --randomisation-check \
      --out-dir reports/heatmaps/A512_lesions

  # Any image files
  python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 --images a.jpg b.png
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.constants import ICDR_LABELS
from src.explain import (
    explain_image,
    grad_cam,
    lesion_stats,
    load_classifier,
    occlusion_map,
    overlay,
    pick_device,
    preprocess,
    randomised_copy,
    rank_correlation,
    rim_stats,
    target_label,
    upsample,
)

# IDRiD example cases picked for A-512 on 6 Dec (dr-results/example_cases_A512_idrid.json).
DEFAULT_CASES = [
    "train/IDRiD_147", "train/IDRiD_302", "train/IDRiD_323", "train/IDRiD_208",
    "train/IDRiD_265", "train/IDRiD_039", "train/IDRiD_111", "train/IDRiD_266",
    "test/IDRiD_033", "test/IDRiD_005", "test/IDRiD_063", "test/IDRiD_060",
]

# IDRiD "A. Segmentation" ground-truth suffixes.
LESION_CODES = {"MA": "microaneurysms", "HE": "haemorrhages", "EX": "hard exudates",
                "SE": "soft exudates"}
OPTIC_DISC_CODE = "OD"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

METHOD_TITLES = {
    "gradcam_s4": "Grad-CAM, stage 4 (16x16)",
    "gradcam_s3": "Grad-CAM, stage 3 (32x32)",
    "occlusion": "Occlusion",
}


def _case_items_from_idrid(idrid_dir: Path, cases: list[str]) -> list[dict]:
    from scripts.download_data import load_idrid_records

    records = {r["image_id"].lower(): r for r in load_idrid_records(idrid_dir)}
    if not records:
        raise SystemExit(f"No IDRiD grading images found under {idrid_dir}")
    items = []
    for case in cases:
        key = case.replace("/", "_").lower()
        rec = records.get(key)
        if rec is None:
            print(f"  ! {case} not found under {idrid_dir}, skipped")
            continue
        items.append({"name": case.replace("/", "_"), "path": Path(rec["file_path"]),
                      "true_grade": rec["dr_grade"]})
    return items


def _seg_items(seg_dir: Path) -> list[dict]:
    """Original images of IDRiD 'A. Segmentation' and the masks that belong to each."""
    files = [p for p in seg_dir.rglob("*") if p.is_file() and not p.name.startswith("._")]
    masks: dict[str, dict[str, Path]] = {}
    images: dict[str, Path] = {}
    for p in files:
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        parts = p.stem.split("_")
        if len(parts) == 3 and parts[2].upper() in {*LESION_CODES, OPTIC_DISC_CODE}:
            masks.setdefault(f"{parts[0]}_{parts[1]}".lower(), {})[parts[2].upper()] = p
        elif len(parts) == 2 and parts[0].lower() == "idrid":
            images[p.stem.lower()] = p
    items = []
    for stem, path in sorted(images.items()):
        split = "test" if "test" in str(path.parent).lower() else "train"
        items.append({"name": f"seg_{split}_{path.stem}", "path": path, "true_grade": None,
                      "masks": masks.get(stem, {})})
    if not items:
        raise SystemExit(f"No IDRiD segmentation images found under {seg_dir}")
    return items


def _load_mask(path: Path, side: int) -> np.ndarray:
    """Binary mask resized to side x side; BOX resampling keeps tiny lesions (microaneurysms)."""
    m = Image.open(path).convert("L").point(lambda v: 255 if v > 0 else 0)
    return np.asarray(m.resize((side, side), Image.BOX)) > 0


def _panel(item: dict, ex, methods: list[str], lesions: np.ndarray | None, out: Path) -> None:
    ncols = 1 + len(methods)
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.6), dpi=150)
    rgb0, _ = ex.display_map(methods[0])
    axes[0].imshow(rgb0)
    axes[0].set_title("Input", fontsize=11)
    if lesions is not None:
        les = np.asarray(Image.fromarray(lesions.astype(np.uint8) * 255).resize(
            (rgb0.shape[1], rgb0.shape[0]), Image.NEAREST)) > 0
        axes[0].contour(les, levels=[0.5], colors="cyan", linewidths=0.6)
        axes[0].set_title("Input + expert lesions (cyan)", fontsize=11)
    for ax, name in zip(axes[1:], methods):
        rgb, heat = ex.display_map(name)
        fundus = np.asarray(Image.fromarray(ex.fundus.astype(np.uint8) * 255).resize(
            (rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 0
        ax.imshow(overlay(rgb, heat, fundus=fundus))
        ax.set_title(METHOD_TITLES.get(name, name), fontsize=11)
    for ax in axes:
        ax.axis("off")
    pred = int(np.argmax(ex.probs))
    true = item.get("true_grade")
    head = f"{item['name']}   predicted {pred} {ICDR_LABELS[pred]} ({ex.probs[pred]:.0%})"
    if true is not None:
        head += f"   reference {true} {ICDR_LABELS[true]}"
    fig.suptitle(head + f"\nmap explains: {target_label(ex.target)}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _contact_sheet(rows: list[tuple[dict, object]], methods: list[str], out: Path) -> None:
    n = len(rows)
    ncols = 1 + len(methods)
    fig, axes = plt.subplots(n, ncols, figsize=(3.0 * ncols, 3.1 * n), dpi=120, squeeze=False)
    for r, (item, ex) in enumerate(rows):
        rgb, _ = ex.display_map(methods[0], long_side=512)
        axes[r, 0].imshow(rgb)
        pred = int(np.argmax(ex.probs))
        true = item.get("true_grade")
        label = f"{item['name']}\npred {pred} ({ex.probs[pred]:.0%})"
        if true is not None:
            label += f", ref {true}"
        axes[r, 0].set_title(label, fontsize=9)
        for c, name in enumerate(methods, start=1):
            rgb, heat = ex.display_map(name, long_side=512)
            axes[r, c].imshow(overlay(rgb, heat))
            if r == 0:
                axes[r, c].set_title(METHOD_TITLES.get(name, name), fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    src = p.add_argument_group("inputs (pick one; default = the 12 IDRiD example cases)")
    src.add_argument("--images", type=Path, nargs="*", default=None)
    src.add_argument("--idrid-dir", type=Path, default=Path("data/idrid"))
    src.add_argument("--cases", nargs="*", default=DEFAULT_CASES,
                     help="IDRiD grading ids like train/IDRiD_147 or test/IDRiD_033")
    src.add_argument("--idrid-seg-dir", type=Path, default=None,
                     help="Extracted IDRiD 'A. Segmentation' folder: compare maps with lesion masks")
    p.add_argument("--target", default="pred",
                   help="'pred' (predicted grade), 'referable' (grade >= 2 vs < 2) or a grade 0-4")
    p.add_argument("--stages", type=int, nargs="*", default=[4, 3],
                   help="SwinV2 stages for Grad-CAM; pass --stages alone for none")
    p.add_argument("--no-occlusion", action="store_true", help="Grad-CAM only (much faster)")
    p.add_argument("--occlusion-patch", type=int, default=64)
    p.add_argument("--occlusion-stride", type=int, default=32)
    p.add_argument("--randomisation-check", action="store_true",
                   help="re-run every map with stage 4 + classifier re-initialised; "
                   "report rank corr.")
    p.add_argument("--rim-fraction", type=float, default=0.1)
    p.add_argument("--lesion-tolerance", type=int, default=8,
                   help="pixels (at model input size) a map peak may miss a lesion by")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", type=Path, default=Path("reports/heatmaps"))
    p.add_argument("--no-panels", action="store_true", help="skip per-image PNGs (metrics only)")
    args = p.parse_args()
    if not args.stages and args.no_occlusion:
        p.error("nothing to compute: give Grad-CAM --stages or drop --no-occlusion")

    target = args.target if args.target in ("pred", "referable") else int(args.target)
    device = pick_device(args.device)
    model, processor, temperature = load_classifier(args.model_dir, device)
    print(f"Model {args.model_dir} on {device}, temperature {temperature:.3f}")

    if args.images:
        items = [{"name": path.stem, "path": path, "true_grade": None} for path in args.images]
    elif args.idrid_seg_dir:
        items = _seg_items(args.idrid_seg_dir)
    else:
        items = _case_items_from_idrid(args.idrid_dir, args.cases)
    print(f"{len(items)} images")

    rand_model = randomised_copy(model) if args.randomisation_check else None
    panels = args.out_dir / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    rows, sheet = [], []
    t0 = time.time()
    for i, item in enumerate(items, 1):
        img = Image.open(item["path"]).convert("RGB")
        ex = explain_image(model, processor, img, device, temperature, target,
                           stages=tuple(args.stages), occlusion=not args.no_occlusion,
                           occlusion_patch=args.occlusion_patch,
                           occlusion_stride=args.occlusion_stride)
        side = ex.square_rgb.shape[0]
        pred = int(np.argmax(ex.probs))
        row = {"name": item["name"], "path": str(item["path"]), "true_grade": item["true_grade"],
               "pred_grade": pred, "confidence": float(ex.probs[pred]),
               "p_referable": float(ex.probs[2:].sum()), "explains": str(ex.target)}
        for name, heat in ex.maps.items():
            for k, v in rim_stats(heat, ex.fundus, args.rim_fraction).items():
                row[f"{name}.{k}"] = v

        lesions = None
        if item.get("masks"):
            per = {c: _load_mask(item["masks"][c], side) for c in LESION_CODES if c in item["masks"]}
            if per:
                lesions = np.logical_or.reduce(list(per.values()))
            for name, heat in ex.maps.items():
                if lesions is not None:
                    for k, v in lesion_stats(heat, lesions, ex.fundus, args.lesion_tolerance).items():
                        row[f"{name}.any_lesion.{k}"] = v
                for code, m in per.items():
                    row[f"{name}.{code}.enrichment"] = lesion_stats(heat, m, ex.fundus, 0)["enrichment"]
                if OPTIC_DISC_CODE in item["masks"]:
                    od = _load_mask(item["masks"][OPTIC_DISC_CODE], side)
                    row[f"{name}.optic_disc.mass_frac"] = lesion_stats(heat, od, ex.fundus, 0)["mass_frac"]

        if rand_model is not None:
            pv = preprocess(processor, img, device)
            for stage in args.stages:
                cam_r, _ = grad_cam(rand_model, pv, ex.target, stage)
                row[f"gradcam_s{stage}.randomised_rank_corr"] = rank_correlation(
                    ex.maps[f"gradcam_s{stage}"], upsample(cam_r, (side, side)))
            if "occlusion" in ex.maps:
                heat_r, _ = occlusion_map(rand_model, pv, ex.target, temperature,
                                          patch=args.occlusion_patch,
                                          stride=args.occlusion_stride)
                row["occlusion.randomised_rank_corr"] = rank_correlation(
                    ex.maps["occlusion"], heat_r)

        methods = list(ex.maps)
        if not args.no_panels:
            _panel(item, ex, methods, lesions, panels / f"{item['name']}.png")
        if len(sheet) < 16:
            sheet.append((item, ex))
        rows.append(row)
        print(f"  [{i}/{len(items)}] {item['name']}: pred {pred} ({ex.probs[pred]:.0%}), "
              f"rim enrichment {row.get(f'{next(iter(ex.maps))}.rim_enrichment', float('nan')):.2f}"
              f"  ({time.time() - t0:.0f}s)")

    if sheet and not args.no_panels:
        _contact_sheet(sheet, list(sheet[0][1].maps), args.out_dir / "contact_sheet.png")

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.count("."), k))
    with (args.out_dir / "heatmap_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    numeric = {k for k in keys if all(isinstance(r.get(k), (int, float, bool, type(None))) for r in rows)}
    summary = {"model_dir": str(args.model_dir), "device": str(device), "target": str(target),
               "n_images": len(rows), "rim_fraction": args.rim_fraction, "means": {}}
    for k in sorted(numeric - {"true_grade", "pred_grade"}):
        vals = np.array([float(r[k]) for r in rows if r.get(k) is not None], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            summary["means"][k] = {"mean": float(vals.mean()), "median": float(np.median(vals)),
                                   "n": int(vals.size)}
    (args.out_dir / "heatmap_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {args.out_dir}/heatmap_metrics.csv, heatmap_summary.json"
          + ("" if args.no_panels else ", panels/, contact_sheet.png"))
    keys_to_print = [f"{m}.{k}" for m in METHOD_TITLES for k in (
        "rim_enrichment", "any_lesion.enrichment", "any_lesion.pointing_hit",
        "randomised_rank_corr")]
    for k in keys_to_print:
        if k in summary["means"]:
            print(f"  {k}: mean {summary['means'][k]['mean']:.3f} (n={summary['means'][k]['n']})")


if __name__ == "__main__":
    main()
