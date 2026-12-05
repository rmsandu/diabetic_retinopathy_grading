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
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

from scripts.download_data import discover_eam_splits
from src.constants import DEFAULT_BACKBONE, ICDR_LABELS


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


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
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
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n_samples = max(len(all_labels), 1)
    return {
        "val_loss": total_loss / n_samples,
        "val_acc": float(accuracy_score(all_labels, all_preds)),
        "val_macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
        "val_qwk": float(cohen_kappa_score(all_labels, all_preds, weights="quadratic")),
    }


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
    parser.add_argument("--augment", choices=["none", "light"], default="none")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="0 uses full EAM train split; >0 uses stratified subset for faster iteration.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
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

    train_folder = ImageFolder(splits["train"])
    val_folder = ImageFolder(splits["val"])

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
    criterion = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            f,
            indent=2,
        )

    history: list[dict[str, float]] = []
    best_qwk = -1.0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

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
            running_loss += float(loss.item()) * args.grad_accum * labels.size(0)

            if step % args.grad_accum == 0 or step == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(len(train_ds), 1)
        val_metrics = evaluate_split(model, val_loader, criterion, device, amp_dtype)
        elapsed = time.perf_counter() - t0

        record = {"epoch": epoch, "train_loss": train_loss, "epoch_sec": elapsed, **val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"acc={val_metrics['val_acc']:.4f} | f1={val_metrics['val_macro_f1']:.4f} | "
            f"qwk={val_metrics['val_qwk']:.4f} ({elapsed:.1f}s)"
        )

        if val_metrics["val_qwk"] > best_qwk:
            best_qwk = val_metrics["val_qwk"]
            epochs_no_improve = 0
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
    print(f"Training complete. Best val QWK: {best_qwk:.4f}")


if __name__ == "__main__":
    main()
