"""Fine-tune SwinV2-tiny (or compatible HF backbone) on the EAM 5-class DR dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

from scripts.download_data import discover_eam_splits
from src import tracking
from src.constants import DEFAULT_BACKBONE, ICDR_LABELS, REFERABLE_DR_THRESHOLD
from src.eam_data import add_eam_filter_args, load_eam_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_subsample_indices(targets: list[int], max_samples: int, seed: int) -> list[int]:
    """Return deterministic stratified indices up to max_samples preserving class ratios."""
    if max_samples <= 0 or max_samples >= len(targets):
        return list(range(len(targets)))

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_class[int(label)].append(idx)

    total = len(targets)
    selected: list[int] = []
    for label, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        quota = max(1, round(len(idxs) / total * max_samples))
        selected.extend(idxs[: min(quota, len(idxs))])

    if len(selected) > max_samples:
        rng.shuffle(selected)
        selected = selected[:max_samples]
    return sorted(selected)


class HFTransformDataset(Dataset):
    """Wrap an ImageFolder (or Subset) with optional torchvision augmentation + HF processor."""

    def __init__(self, base_dataset: Dataset, processor: AutoImageProcessor, augment: str = "none"):
        self.base_dataset = base_dataset
        self.processor = processor
        self.aug = (
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                ]
            )
            if augment == "light"
            else None
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.base_dataset[idx]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert("RGB")
        if self.aug is not None:
            img = self.aug(img)
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, int(label)


def compute_class_weights(targets: list[int], mode: str, num_classes: int = 5) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "balanced":
        weights = counts.sum() / (num_classes * counts)
    elif mode == "sqrt":
        weights = np.sqrt(counts.sum() / (num_classes * counts))
    else:
        raise ValueError(f"Unknown class-weights mode: {mode}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al. 2017): CE scaled by (1 - p_true)^gamma.

    ``weight`` plays the role of the per-class alpha. With the default mean reduction the sum is
    divided by the summed weights of the batch, exactly like ``nn.CrossEntropyLoss(weight=...)``,
    so gamma=0 reproduces weighted CE.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits.float(), dim=-1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        focal = (1.0 - log_pt.exp()).clamp_min(0.0).pow(self.gamma) * (-log_pt)
        if self.weight is None:
            return focal.mean()
        w = self.weight[target]
        return (w * focal).sum() / w.sum().clamp_min(1e-12)


def build_criterion(loss: str, class_weights: torch.Tensor | None, focal_gamma: float) -> nn.Module:
    if loss == "ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss == "focal":
        return FocalLoss(gamma=focal_gamma, weight=class_weights)
    raise ValueError(f"Unknown loss: {loss}")


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, float], dict, np.ndarray, np.ndarray]:
    """Return (scalar metrics, per-class report, labels, preds) for a validation pass."""
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_labels: list[int] = []

    for pixel_values, labels in tqdm(loader, desc="Validating", leave=False):
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            logits = model(pixel_values=pixel_values).logits
            loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().tolist())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = probs.argmax(axis=1)
    n_samples = max(len(y_true), 1)

    ref_true = (y_true >= REFERABLE_DR_THRESHOLD).astype(int)
    ref_pred = (y_pred >= REFERABLE_DR_THRESHOLD).astype(int)
    ref_prob = probs[:, REFERABLE_DR_THRESHOLD:].sum(axis=1)
    tp = int(np.sum((ref_true == 1) & (ref_pred == 1)))
    fn = int(np.sum((ref_true == 1) & (ref_pred == 0)))
    tn = int(np.sum((ref_true == 0) & (ref_pred == 0)))
    fp = int(np.sum((ref_true == 0) & (ref_pred == 1)))
    try:
        macro_auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auroc = float("nan")
    try:
        ref_auroc = float(roc_auc_score(ref_true, ref_prob))
    except ValueError:
        ref_auroc = float("nan")

    metrics = {
        "val_loss": total_loss / n_samples,
        "val_acc": float(accuracy_score(y_true, y_pred)),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "val_qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "val_macro_auroc": macro_auroc,
        "val_referable_sensitivity": float(tp / max(tp + fn, 1)),
        "val_referable_specificity": float(tn / max(tn + fp, 1)),
        "val_referable_auroc": ref_auroc,
    }
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=[ICDR_LABELS[i] for i in range(5)],
        output_dict=True,
        zero_division=0,
    )
    return metrics, report, y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SwinV2-tiny for 5-class DR grading.")
    parser.add_argument("--eam-dir", type=Path, default=Path("data/eam"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/swinv2_dr"))
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--class-weights", choices=["none", "balanced", "sqrt"], default="none")
    parser.add_argument(
        "--loss",
        choices=["ce", "focal"],
        default="ce",
        help="Training loss. Class weights (if any) act as focal alpha.",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--augment", choices=["none", "light"], default="none")
    add_eam_filter_args(parser)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="0 uses full EAM train split; >0 uses stratified subset for faster iteration.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Log step-level train metrics to W&B every N optimizer steps.",
    )
    parser.add_argument(
        "--wandb-log-model",
        action="store_true",
        help="Upload the best checkpoint as a versioned W&B model artifact at the end of training.",
    )
    tracking.add_wandb_args(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else None)
    )
    print(f"Device: {device} | AMP dtype: {amp_dtype} | Backbone: {args.backbone}")

    splits = discover_eam_splits(args.eam_dir)
    processor = AutoImageProcessor.from_pretrained(args.backbone)

    filter_kw = {
        "mode": args.eam_images, "pattern": args.augmented_pattern, "allow_empty": args.allow_empty_filter
    }
    train_folder, train_filter = load_eam_split(splits["train"], "train", **filter_kw)
    val_folder, val_filter = load_eam_split(splits["val"], "val", **filter_kw)

    train_indices = stratified_subsample_indices(train_folder.targets, args.max_train_samples, args.seed)
    train_subset = Subset(train_folder, train_indices)
    sampled_targets = [train_folder.targets[i] for i in train_indices]
    print(f"Train samples: {len(train_subset)} (full={len(train_folder)}) | Val samples: {len(val_folder)}")

    train_ds = HFTransformDataset(train_subset, processor=processor, augment=args.augment)
    val_ds = HFTransformDataset(val_folder, processor=processor, augment="none")

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    id2label = {str(k): v for k, v in ICDR_LABELS.items()}
    label2id = {v: str(k) for k, v in ICDR_LABELS.items()}
    model = AutoModelForImageClassification.from_pretrained(
        args.backbone,
        num_labels=5,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    cw = compute_class_weights(sampled_targets, args.class_weights)
    criterion = build_criterion(
        args.loss, cw.to(device) if cw is not None else None, args.focal_gamma
    ).to(device)
    print(
        f"Loss: {args.loss}"
        + (f" (gamma={args.focal_gamma})" if args.loss == "focal" else "")
        + f" | class weights: {args.class_weights}"
        + (f" {[round(float(w), 3) for w in cw]}" if cw is not None else "")
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # evaluate_model reads these back: the weights to undo before temperature scaling, and the
    # image filter so EAM val/test are scored on the same kind of images the model trained on.
    config["class_weights_values"] = cw.tolist() if cw is not None else None
    config["eam_filter"] = {"train": train_filter.as_dict(), "val": val_filter.as_dict()}
    with (args.output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    train_counts = np.bincount(np.asarray(sampled_targets, dtype=np.int64), minlength=5)
    val_counts = np.bincount(np.asarray(val_folder.targets, dtype=np.int64), minlength=5)
    run = tracking.init_run(
        args,
        job_type="train",
        group=args.output_dir.name,
        config={
            **config,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "amp_dtype": str(amp_dtype),
            "torch_version": torch.__version__,
            "n_train": len(train_ds),
            "n_train_full": len(train_folder),
            "n_val": len(val_ds),
            "train_class_counts": train_counts.tolist(),
            "val_class_counts": val_counts.tolist(),
            "effective_batch_size": args.batch_size * args.grad_accum,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "trainable_param_count": int(
                sum(p.numel() for p in model.parameters() if p.requires_grad)
            ),
        },
    )
    if run is not None:
        run.define_metric("trainer/global_step")
        run.define_metric("train/*", step_metric="trainer/global_step")
        run.define_metric("epoch")
        run.define_metric("epoch/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("val/qwk", summary="max")
        run.define_metric("val/loss", summary="min")
        tracking.save_run_reference(run, args.output_dir)

    history: list[dict[str, float]] = []
    best_qwk = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_correct = 0
        window_loss = 0.0
        window_count = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{args.epochs}")
        for step, (pixel_values, labels) in pbar:
            pixel_values = pixel_values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(pixel_values=pixel_values).logits
                loss = criterion(logits, labels) / args.grad_accum

            loss.backward()
            batch_loss = float(loss.item()) * args.grad_accum
            running_loss += batch_loss * labels.size(0)
            running_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            window_loss += batch_loss * labels.size(0)
            window_count += labels.size(0)

            if step % args.grad_accum == 0 or step == len(train_loader):
                grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if run is not None and (
                    global_step % args.log_every == 0 or step == len(train_loader)
                ):
                    run.log(
                        {
                            "trainer/global_step": global_step,
                            "train/loss": window_loss / max(window_count, 1),
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/grad_norm": grad_norm,
                            "train/grad_clipped": float(grad_norm > args.max_grad_norm),
                            "train/epoch_progress": epoch - 1 + step / len(train_loader),
                        }
                    )
                    window_loss, window_count = 0.0, 0

        train_loss = running_loss / max(len(train_ds), 1)
        train_acc = running_correct / max(len(train_ds), 1)
        train_elapsed = time.perf_counter() - t0
        peak_mem_gb = (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        )
        val_metrics, val_report, val_true, val_pred = evaluate_split(
            model, val_loader, criterion, device, amp_dtype
        )
        elapsed = time.perf_counter() - t0

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "epoch_sec": elapsed,
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"acc={val_metrics['val_acc']:.4f} | f1={val_metrics['val_macro_f1']:.4f} | "
            f"qwk={val_metrics['val_qwk']:.4f} ({elapsed:.1f}s)"
        )

        is_best = val_metrics["val_qwk"] > best_qwk
        if run is not None:
            payload = {
                "epoch": epoch,
                "epoch/train_loss": train_loss,
                "epoch/train_acc": train_acc,
                "epoch/lr_end": scheduler.get_last_lr()[0],
                "epoch/time_sec": elapsed,
                "epoch/train_images_per_sec": len(train_ds) / max(train_elapsed, 1e-9),
                "epoch/generalization_gap_loss": val_metrics["val_loss"] - train_loss,
                **{f"val/{k.removeprefix('val_')}": v for k, v in val_metrics.items()},
                **tracking.flatten_per_class(val_report, "val"),
                "val/per_class_table": tracking.per_class_table(val_report),
                "val/confusion_matrix": tracking.confusion_matrix_plot(
                    val_true, val_pred, f"EAM val confusion matrix (epoch {epoch})"
                ),
            }
            if peak_mem_gb is not None:
                payload["epoch/peak_gpu_mem_gb"] = peak_mem_gb
            run.log(payload)

        if is_best:
            best_qwk = val_metrics["val_qwk"]
            best_epoch = epoch
            epochs_no_improve = 0
            if run is not None:
                run.summary["best/epoch"] = epoch
                run.summary["best/val_qwk"] = best_qwk
                for k, v in val_metrics.items():
                    run.summary[f"best/{k}"] = v
            model.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
            print(f"  -> Saved new best checkpoint (val_qwk={best_qwk:.4f}) to {args.output_dir}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered after {args.patience} epochs without QWK improvement.")
                break

    with (args.output_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best val QWK: {best_qwk:.4f} (epoch {best_epoch})")

    if run is not None:
        run.summary["epochs_completed"] = len(history)
        run.summary["early_stopped"] = len(history) < args.epochs
        run.summary["total_train_time_min"] = sum(r["epoch_sec"] for r in history) / 60.0
        if args.wandb_log_model and best_epoch > 0:
            tracking.log_model_artifact(
                run,
                args.output_dir,
                name=f"swinv2-dr-{run.id}",
                metadata={"best_epoch": best_epoch, "best_val_qwk": best_qwk, **config},
                aliases=["best", f"epoch-{best_epoch}"],
            )
        run.finish()


if __name__ == "__main__":
    main()
