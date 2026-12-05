"""Calibrate, externally validate, sanity-check, and benchmark a fine-tuned DR model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

from scripts.download_data import discover_eam_splits, load_idrid_records
from src import tracking
from src.calibration import (
    assess_uncertainty,
    compute_ece,
    fit_temperature,
    normalized_entropy,
    softmax_np,
)
from src.constants import (
    CALIBRATION_FILENAME,
    DEFAULT_UNCERTAINTY_MARGIN,
    DEFAULT_UNCERTAINTY_MAX_PROB,
    EVAL_SUMMARY_FILENAME,
    ICDR_LABELS,
)
from src.eam_data import add_eam_filter_args, load_eam_split
from src.metrics import (
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CI_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    bootstrap_ci,
    scalar_metrics,
)


class PathLabelDataset(Dataset):
    def __init__(self, records: list[dict], processor: AutoImageProcessor):
        self.records = records
        self.processor = processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        with Image.open(rec["file_path"]) as img:
            img = img.convert("RGB")
            pv = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pv, int(rec["dr_grade"]), rec["file_path"]


class FolderWithPaths(Dataset):
    def __init__(self, folder: ImageFolder, processor: AutoImageProcessor):
        self.folder = folder
        self.processor = processor

    def __len__(self) -> int:
        return len(self.folder.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        path, label = self.folder.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            pv = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pv, int(label), path


@torch.no_grad()
def collect_logits(
    model: AutoModelForImageClassification,
    loader: DataLoader,
    device: torch.device,
    desc: str,
    logit_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[int] = []
    paths: list[str] = []

    for pixel_values, labels, batch_paths in tqdm(loader, desc=desc, leave=False):
        pixel_values = pixel_values.to(device, non_blocking=True)
        out = model(pixel_values=pixel_values).logits
        logits_list.append(out.cpu().numpy())
        labels_list.extend(labels.tolist())
        paths.extend(batch_paths)

    logits = np.concatenate(logits_list, axis=0)
    if logit_bias is not None:
        logits = logits + logit_bias[None, :]
    return logits, np.asarray(labels_list, dtype=np.int64), paths


def class_weight_logit_bias(train_config: dict | None) -> np.ndarray | None:
    """-log(w) per class, which undoes the prior shift a class-weighted loss puts on the logits.

    Weighted CE learns p_w(k|x) proportional to w_k * p(k|x), so subtracting log(w_k) from the
    logits recovers the unweighted posterior. That has to happen before temperature scaling,
    otherwise T tries to fix a class-prior error it cannot fix. For focal loss this removes the
    alpha part only (approximate).
    """
    weights = (train_config or {}).get("class_weights_values")
    if not weights:
        return None
    return -np.log(np.asarray(weights, dtype=np.float64))


# Metrics that get a bootstrap CI (everything computed from the calibrated probabilities).
CI_METRIC_KEYS = (
    "accuracy",
    "macro_f1",
    "macro_auroc",
    "cohen_kappa",
    "qwk",
    "referable_dr_sensitivity",
    "referable_dr_specificity",
    "referable_dr_auroc",
    "ece_after",
)


def compute_cohort_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    paths: list[str],
    temperature: float,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    logit_bias: np.ndarray | None = None,
) -> dict:
    probs_raw = softmax_np(logits, temperature=1.0)
    probs_cal = softmax_np(logits, temperature=temperature)
    preds = np.argmax(probs_cal, axis=1)
    point = scalar_metrics(labels, probs_cal)

    cm = confusion_matrix(labels, preds, labels=list(range(5)))
    report = classification_report(
        labels,
        preds,
        labels=list(range(5)),
        target_names=[ICDR_LABELS[i] for i in range(5)],
        output_dict=True,
        zero_division=0,
    )

    # Top-10 high-confidence misclassifications
    wrong_idx = np.where(preds != labels)[0]
    confidences = np.max(probs_cal, axis=1)
    top_wrong = sorted(wrong_idx.tolist(), key=lambda i: float(confidences[i]), reverse=True)[:10]
    failure_modes = [
        {
            "image": Path(paths[i]).name,
            "true_grade": int(labels[i]),
            "pred_grade": int(preds[i]),
            "confidence": float(confidences[i]),
        }
        for i in top_wrong
    ]

    metrics = {
        "n_samples": len(labels),
        **{key: value for key, value in point.items() if key != "ece"},
        "ece_before": compute_ece(probs_raw, labels),
        "ece_after": point["ece"],
        "confusion_matrix": cm.tolist(),
        "per_class": report,
        "top_failure_modes": failure_modes,
    }

    if logit_bias is not None:
        # The same model scored with its class-weighted logits, i.e. before the bias was undone.
        # This is the view where weighting shifts decisions towards rare grades; the headline
        # numbers above are the calibrated, re-balanced view.
        as_trained = logits - logit_bias[None, :]
        tr_preds = np.argmax(as_trained, axis=1)
        tr_cm = confusion_matrix(labels, tr_preds, labels=list(range(5)))
        tr_point = scalar_metrics(labels, softmax_np(as_trained, 1.0))
        metrics["as_trained"] = {
            **{k: tr_point[k] for k in ("accuracy", "macro_f1", "qwk", "referable_dr_sensitivity", "referable_dr_specificity")},
            "recall_per_grade": [
                float(tr_cm[c, c] / tr_cm[c].sum()) if tr_cm[c].sum() else float("nan") for c in range(5)
            ],
            "confusion_matrix": tr_cm.tolist(),
        }

    if n_bootstrap > 0:
        ci = bootstrap_ci(labels, probs_cal, n_bootstrap, ci_level, bootstrap_seed)
        # Calibrated probabilities are bootstrapped, so the generic "ece" is the post-scaling ECE.
        ci["metrics"]["ece_after"] = ci["metrics"].pop("ece")
        metrics["confidence_intervals"] = ci
    return metrics


def format_with_ci(metrics: dict, key: str) -> str:
    """Render ``0.812 [0.790, 0.833]`` (or just the point estimate when no CI was computed)."""
    value = f"{metrics[key]:.4f}"
    ci = metrics.get("confidence_intervals", {}).get("metrics", {}).get(key)
    if ci is None:
        return value
    return f"{value} [{ci['low']:.4f}, {ci['high']:.4f}]"


def print_cohort_summary(cohort: str, metrics: dict) -> None:
    ci = metrics.get("confidence_intervals")
    level = f" ({ci['ci_level']:.0%} CI, {ci['n_bootstrap']} bootstrap resamples)" if ci else ""
    print(f"{cohort} n={metrics['n_samples']}{level}")
    for key in CI_METRIC_KEYS:
        print(f"  {key:<26} {format_with_ci(metrics, key)}")
    recalls = [metrics["per_class"].get(ICDR_LABELS[c], {}).get("recall", float("nan")) for c in range(5)]
    print("  recall per grade 0-4      " + "  ".join(f"{r:.3f}" for r in recalls))
    tr = metrics.get("as_trained")
    if tr:
        print(
            f"  as trained (weights kept): qwk {tr['qwk']:.4f} | referable sens "
            f"{tr['referable_dr_sensitivity']:.4f} spec {tr['referable_dr_specificity']:.4f} | recall "
            + "  ".join(f"{r:.3f}" for r in tr["recall_per_grade"])
        )


COHORT_SCALAR_KEYS = (
    "n_samples",
    "accuracy",
    "macro_f1",
    "macro_auroc",
    "cohen_kappa",
    "qwk",
    "referable_dr_sensitivity",
    "referable_dr_specificity",
    "referable_dr_auroc",
    "ece_before",
    "ece_after",
)


def log_cohort_to_wandb(run, cohort: str, metrics: dict, plots: dict[str, Path]) -> None:
    """Push one cohort's scalars (summary), per-class + failure tables, and plots to W&B."""
    if run is None or tracking.wandb is None:
        return
    wandb = tracking.wandb
    for key in COHORT_SCALAR_KEYS:
        run.summary[f"eval/{cohort}/{key}"] = metrics[key]
    ci = metrics.get("confidence_intervals")
    if ci is not None:
        run.summary[f"eval/{cohort}/ci_level"] = ci["ci_level"]
        run.summary[f"eval/{cohort}/n_bootstrap"] = ci["n_bootstrap"]
        for key, bounds in ci["metrics"].items():
            run.summary[f"eval/{cohort}/{key}_ci_low"] = bounds["low"]
            run.summary[f"eval/{cohort}/{key}_ci_high"] = bounds["high"]
    run.summary[f"eval/{cohort}/per_class"] = {
        name: metrics["per_class"].get(name, {}) for name in tracking.CLASS_NAMES
    }

    cm_table = wandb.Table(columns=["true \\ pred", *tracking.CLASS_NAMES])
    for i, row in enumerate(metrics["confusion_matrix"]):
        cm_table.add_data(tracking.CLASS_NAMES[i], *row)

    failure_table = wandb.Table(columns=["image", "true_grade", "pred_grade", "confidence"])
    for fm in metrics["top_failure_modes"]:
        failure_table.add_data(fm["image"], fm["true_grade"], fm["pred_grade"], fm["confidence"])

    payload = {
        f"eval/{cohort}/per_class_table": tracking.per_class_table(metrics["per_class"]),
        f"eval/{cohort}/confusion_matrix_table": cm_table,
        f"eval/{cohort}/top_failure_modes": failure_table,
    }
    for name, path in plots.items():
        if path.exists():
            payload[f"eval/{cohort}/{name}"] = wandb.Image(str(path))
    run.log(payload)


def save_confusion_matrix_plot(cm: list[list[int]], title: str, out_path: Path) -> None:
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    labels = [f"{i}: {ICDR_LABELS[i]}" for i in range(5)]
    ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("True Grade")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_reliability_diagram(
    probs_raw: np.ndarray, probs_cal: np.ndarray, labels: np.ndarray, out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    bins = np.linspace(0.0, 1.0, 11)
    centers = (bins[:-1] + bins[1:]) / 2.0

    for name, probs, style in [
        ("Uncalibrated (T=1.0)", probs_raw, "--o"),
        ("Temperature Scaled", probs_cal, "-s"),
    ]:
        confs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        accs = (preds == labels).astype(float)
        bin_accs = []
        for i in range(10):
            mask = (confs >= bins[i]) & (confs <= bins[i + 1] if i == 0 else confs <= bins[i + 1])
            if i > 0:
                mask = (confs > bins[i]) & (confs <= bins[i + 1])
            bin_accs.append(float(np.mean(accs[mask])) if np.any(mask) else np.nan)
        ax.plot(centers, bin_accs, style, label=name)

    ax.plot([0, 1], [0, 1], "k:", label="Perfect Calibration")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def run_sanity_checks(
    model: AutoModelForImageClassification,
    processor: AutoImageProcessor,
    device: torch.device,
    temperature: float,
    logit_bias: np.ndarray | None = None,
) -> dict[str, dict]:
    rng = np.random.default_rng(42)
    inputs = {
        "blank_black": Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8)),
        "gaussian_noise": Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)),
    }
    results = {}
    for name, img in inputs.items():
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
        logits = model(pixel_values=pv).logits.cpu().numpy()[0]
        if logit_bias is not None:
            logits = logits + logit_bias
        probs = softmax_np(logits, temperature=temperature)
        pred = int(np.argmax(probs))
        is_unc, reason = assess_uncertainty(probs)
        results[name] = {
            "pred_grade": pred,
            "max_prob": float(np.max(probs)),
            "normalized_entropy": normalized_entropy(probs),
            "is_uncertain": is_unc,
            "reason": reason,
        }
    return results


@torch.no_grad()
def profile_hardware(
    model: AutoModelForImageClassification,
    processor: AutoImageProcessor,
    device: torch.device,
    n_runs: int = 50,
) -> dict:
    dummy = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
    pv = processor(images=dummy, return_tensors="pt")["pixel_values"].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(10):
        _ = model(pixel_values=pv)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(pixel_values=pv)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else None
    )
    param_count = int(sum(p.numel() for p in model.parameters()))
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "param_count": param_count,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "mean_ms": float(np.mean(latencies)),
        "peak_vram_mb": peak_mem_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and validate fine-tuned DR model.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/swinv2_dr"))
    parser.add_argument("--eam-dir", type=Path, default=Path("data/eam"))
    parser.add_argument("--idrid-dir", type=Path, default=Path("data/idrid"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-eam", action="store_true")
    parser.add_argument("--skip-idrid", action="store_true")
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help="Bootstrap resamples for per-cohort confidence intervals (0 disables them).",
    )
    parser.add_argument("--ci-level", type=float, default=DEFAULT_CI_LEVEL)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--undo-class-weights",
        choices=["auto", "off"],
        default="auto",
        help="auto: if the model was trained with class weights, subtract log(w) from the logits "
        "before temperature scaling (stored as logit_bias in calibration.json).",
    )
    add_eam_filter_args(parser, default_mode=None)
    tracking.add_wandb_args(parser)
    args = parser.parse_args()
    if args.n_bootstrap < 0:
        parser.error("--n-bootstrap must be >= 0")
    if not 0.0 < args.ci_level < 1.0:
        parser.error("--ci-level must be in (0, 1)")
    ci_args = (args.n_bootstrap, args.ci_level, args.bootstrap_seed)


    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    model = AutoModelForImageClassification.from_pretrained(args.model_dir).to(device)
    model.eval()

    # Link to the training run recorded next to the checkpoint (same project + group).
    train_ref = tracking.load_run_reference(args.model_dir) or {}
    eval_config = {
        "model_dir": str(args.model_dir),
        "device": str(device),
        "batch_size": args.batch_size,
        "train_run_id": train_ref.get("id"),
        "train_run_url": train_ref.get("url"),
        "uncertainty_max_prob": DEFAULT_UNCERTAINTY_MAX_PROB,
        "uncertainty_margin": DEFAULT_UNCERTAINTY_MARGIN,
        "n_bootstrap": args.n_bootstrap,
        "ci_level": args.ci_level,
        "bootstrap_seed": args.bootstrap_seed,
    }
    train_cfg_path = args.model_dir / "training_config.json"
    train_cfg: dict = {}
    if train_cfg_path.exists():
        with train_cfg_path.open("r", encoding="utf-8") as f:
            train_cfg = json.load(f)
        eval_config["train_config"] = train_cfg
    # Score EAM val/test on the same kind of images the model was trained on unless overridden.
    if args.eam_images is None:
        args.eam_images = train_cfg.get("eam_images", "all")
    if args.augmented_pattern is None:
        args.augmented_pattern = train_cfg.get("augmented_pattern")
    logit_bias = class_weight_logit_bias(train_cfg) if args.undo_class_weights == "auto" else None
    eval_config["eam_images"] = args.eam_images
    eval_config["logit_bias"] = logit_bias.tolist() if logit_bias is not None else None
    if logit_bias is not None:
        print(f"Undoing class weights before calibration: logit bias {np.round(logit_bias, 3).tolist()}")
    run = tracking.init_run(
        args,
        job_type="evaluate",
        config=eval_config,
        group=train_ref.get("group") or args.model_dir.name,
        name=f"{train_ref['name']}-eval" if train_ref.get("name") else None,
        project=train_ref.get("project"),
    )
    if run is not None and train_ref.get("model_artifact"):
        try:
            run.use_artifact(train_ref["model_artifact"])
        except Exception as exc:  # lineage is nice-to-have; never block evaluation on it
            print(f"[WARN] Could not link model artifact {train_ref['model_artifact']}: {exc}")

    temperature = 1.0
    cal_summary: dict | None = None
    summary: dict = {
        "model_dir": str(args.model_dir),
        "eam_images": args.eam_images,
        "logit_bias": logit_bias.tolist() if logit_bias is not None else None,
        "train_setup": {
            k: train_cfg.get(k)
            for k in ("loss", "focal_gamma", "class_weights", "augment", "eam_images", "max_train_samples")
        },
        "eam_filter": {},
        "cohorts": {},
    }
    filter_kw = {
        "mode": args.eam_images, "pattern": args.augmented_pattern, "allow_empty": args.allow_empty_filter
    }

    if not args.skip_eam:
        splits = discover_eam_splits(args.eam_dir)
        val_folder, val_filter = load_eam_split(splits["val"], "val", **filter_kw)
        summary["eam_filter"]["val"] = val_filter.as_dict()
        val_ds = FolderWithPaths(val_folder, processor)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers)
        val_logits, val_labels, _ = collect_logits(
            model, val_loader, device, "EAM Val (Calibration)", logit_bias
        )
        cal_summary = fit_temperature(val_logits, val_labels)
        temperature = cal_summary["temperature"]
        cal_payload = {
            **cal_summary,
            # Add to the raw logits BEFORE dividing by temperature (None = nothing to add).
            "logit_bias": logit_bias.tolist() if logit_bias is not None else None,
            "uncertainty_max_prob": DEFAULT_UNCERTAINTY_MAX_PROB,
            "uncertainty_margin": DEFAULT_UNCERTAINTY_MARGIN,
        }
        with (args.model_dir / CALIBRATION_FILENAME).open("w", encoding="utf-8") as f:
            json.dump(cal_payload, f, indent=2)
        print(f"Fitted temperature T={temperature:.4f} (ECE {cal_summary['ece_before']:.4f} -> {cal_summary['ece_after']:.4f})")
        if run is not None:
            for key, value in cal_summary.items():
                run.summary[f"eval/calibration/{key}"] = value

        test_folder, test_filter = load_eam_split(splits["test"], "test", **filter_kw)
        summary["eam_filter"]["test"] = test_filter.as_dict()
        test_ds = FolderWithPaths(test_folder, processor)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.num_workers)
        test_logits, test_labels, test_paths = collect_logits(
            model, test_loader, device, "EAM Test", logit_bias
        )
        eam_metrics = compute_cohort_metrics(
            test_logits, test_labels, test_paths, temperature, *ci_args, logit_bias
        )
        print_cohort_summary("EAM test", eam_metrics)
        summary["cohorts"]["eam_test"] = eam_metrics
        save_confusion_matrix_plot(
            eam_metrics["confusion_matrix"],
            "EAM Internal Test Confusion Matrix",
            args.model_dir / "confusion_matrix_eam.png",
        )
        save_reliability_diagram(
            softmax_np(test_logits, 1.0),
            softmax_np(test_logits, temperature),
            test_labels,
            args.model_dir / "reliability_diagram.png",
        )
        log_cohort_to_wandb(
            run,
            "eam_test",
            eam_metrics,
            {
                "confusion_matrix": args.model_dir / "confusion_matrix_eam.png",
                "reliability_diagram": args.model_dir / "reliability_diagram.png",
            },
        )

    if not args.skip_idrid:
        records = load_idrid_records(args.idrid_dir)
        if not records:
            print(f"[WARN] No IDRiD records found in {args.idrid_dir}; skipping external validation.")
        else:
            idrid_ds = PathLabelDataset(records, processor)
            idrid_loader = DataLoader(idrid_ds, batch_size=args.batch_size, num_workers=args.num_workers)
            id_logits, id_labels, id_paths = collect_logits(
                model, idrid_loader, device, "IDRiD External", logit_bias
            )
            id_metrics = compute_cohort_metrics(
                id_logits, id_labels, id_paths, temperature, *ci_args, logit_bias
            )
            print_cohort_summary("IDRiD external", id_metrics)
            summary["cohorts"]["idrid_external"] = id_metrics
            save_confusion_matrix_plot(
                id_metrics["confusion_matrix"],
                "IDRiD External Validation Confusion Matrix",
                args.model_dir / "confusion_matrix_idrid.png",
            )
            save_reliability_diagram(
                softmax_np(id_logits, 1.0),
                softmax_np(id_logits, temperature),
                id_labels,
                args.model_dir / "reliability_diagram_idrid.png",
            )
            log_cohort_to_wandb(
                run,
                "idrid_external",
                id_metrics,
                {
                    "confusion_matrix": args.model_dir / "confusion_matrix_idrid.png",
                    "reliability_diagram": args.model_dir / "reliability_diagram_idrid.png",
                },
            )

    summary["calibration"] = cal_summary
    summary["sanity_checks"] = run_sanity_checks(
        model, processor, device, temperature, logit_bias
    )
    summary["hardware_profile"] = profile_hardware(model, processor, device)

    with (args.model_dir / EVAL_SUMMARY_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation summary to {args.model_dir / EVAL_SUMMARY_FILENAME}")

    if run is not None:
        run.summary["eval/temperature"] = temperature
        for name, res in summary["sanity_checks"].items():
            for key in ("pred_grade", "max_prob", "normalized_entropy", "is_uncertain"):
                run.summary[f"eval/sanity/{name}/{key}"] = res[key]
        for key, value in summary["hardware_profile"].items():
            run.summary[f"eval/hardware/{key}"] = value
        eval_files = [
            args.model_dir / EVAL_SUMMARY_FILENAME,
            args.model_dir / CALIBRATION_FILENAME,
        ]
        artifact = tracking.wandb.Artifact(name=f"eval-{run.id}", type="evaluation")
        for path in [*eval_files, *sorted(args.model_dir.glob("*.png"))]:
            if path.exists():
                artifact.add_file(str(path))
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
