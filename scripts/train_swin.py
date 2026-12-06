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
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

from scripts.download_data import check_grade_folders, discover_eam_splits
from src import resume, tracking
from src.clean_split import load_clean_split, sha256_file
from src.constants import DEFAULT_BACKBONE, ICDR_LABELS, REFERABLE_DR_THRESHOLD
from src.losses import FocalLoss, focal_terms
from src.paper_check import (
    PAPER_RECIPE,
    SELECT_METRICS,
    is_original_file,
    paper_match_summary,
    patience_exhausted,
    recipe_deviations,
    should_stop_early,
    subset_metrics,
)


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


PATCH_MERGE_STRIDE = 32  # SwinV2: 4x4 patches, then three 2x patch-merging stages


def configure_image_size(processor: AutoImageProcessor, image_size: int) -> int:
    """Set the processor's resize target; 0 keeps the backbone's own size. Returns the size used.

    SwinV2 uses relative (log-spaced continuous) position bias, so the pretrained weights accept
    other input sizes; the side must be a multiple of 32 so every stage has whole patches.
    """
    if image_size == 0:
        return int(processor.size["height"])
    if image_size % PATCH_MERGE_STRIDE:
        raise ValueError(
            f"--image-size must be a multiple of {PATCH_MERGE_STRIDE}, got {image_size}"
        )
    processor.size = {"height": image_size, "width": image_size}
    return image_size


class RecordDataset(Dataset):
    """(file path, grade) pairs from clean-split records, in the shape HFTransformDataset expects."""

    def __init__(self, records: list[dict]):
        self.records = records
        self.targets = [int(r["dr_grade"]) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.records[idx]["file_path"], self.targets[idx]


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
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                ]
            )
            if augment == "light"
            else None
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.base_dataset[idx]
        if isinstance(img, Image.Image):
            img = img.convert("RGB")
        else:
            with Image.open(img) as im:
                img = im.convert("RGB")
        if self.aug is not None:
            img = self.aug(img)
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, int(label)


def compute_class_weights(
    targets: list[int], mode: str, num_classes: int = 5
) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    counts = np.maximum(counts, 1.0)
    if mode == "balanced":
        weights = counts.sum() / (num_classes * counts)
    elif mode == "sqrt":
        weights = np.sqrt(counts.sum() / (num_classes * counts))
    else:
        raise ValueError(f"Unknown class-weights mode: {mode}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class LossTracker:
    """Running means of plain cross-entropy and of the training objective.

    ``ce`` is always the unweighted per-image cross-entropy, so it is comparable across runs that
    train with different losses. ``objective`` is the exact loss the optimiser minimises:
    sum(w_i * l_i) / sum(w_i), with l_i the per-image focal term (cross-entropy when gamma = 0),
    matching ``nn.CrossEntropyLoss(weight=w)`` and ``FocalLoss(gamma, alpha=w)``.
    """

    def __init__(self, class_weights: torch.Tensor | None = None, gamma: float = 0.0):
        self.class_weights = class_weights
        self.gamma = float(gamma)
        self.reset()

    @property
    def is_plain(self) -> bool:
        """True when the objective is plain cross-entropy (nothing extra to log)."""
        return self.class_weights is None and self.gamma == 0

    def reset(self) -> None:
        self.ce_sum = 0.0
        self.n = 0
        self.weighted_sum = 0.0
        self.weight_total = 0.0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        logits = logits.detach().float()
        self.ce_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        self.n += labels.numel()
        if not self.is_plain:
            terms = focal_terms(logits, labels, self.gamma)
            if self.class_weights is None:
                w = torch.ones_like(terms)
            else:
                w = self.class_weights.to(logits.device)[labels]
            self.weighted_sum += float((w * terms).sum())
            self.weight_total += float(w.sum())

    @property
    def ce(self) -> float:
        return self.ce_sum / max(self.n, 1)

    @property
    def objective(self) -> float:
        if self.is_plain:
            return self.ce
        return self.weighted_sum / max(self.weight_total, 1e-12)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
) -> tuple[dict[str, float], dict, np.ndarray, np.ndarray]:
    """Return (scalar metrics, per-class report, labels, preds) for a validation pass.

    ``val_loss`` is unweighted cross-entropy for every run; ``val_train_objective`` (only with
    class weights or focal loss) is the loss the run optimises.
    """
    model.eval()
    losses = LossTracker(class_weights, focal_gamma)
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
        losses.update(logits, labels)
        all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().tolist())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = probs.argmax(axis=1)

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
        "val_loss": losses.ce,
        "val_acc": float(accuracy_score(y_true, y_pred)),
        "val_balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # labels= pins the 0..4 grade spacing even if a grade is absent from y_true and y_pred.
        "val_qwk": float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(5)))
        ),
        "val_kappa": float(cohen_kappa_score(y_true, y_pred, labels=list(range(5)))),
        "val_macro_auroc": macro_auroc,
        "val_referable_sensitivity": float(tp / max(tp + fn, 1)),
        "val_referable_specificity": float(tn / max(tn + fp, 1)),
        "val_referable_auroc": ref_auroc,
    }
    if not losses.is_plain:
        metrics["val_train_objective"] = losses.objective
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(5)),
        target_names=[ICDR_LABELS[i] for i in range(5)],
        output_dict=True,
        zero_division=0,
    )
    return metrics, report, y_true, y_pred


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune SwinV2-tiny for 5-class DR grading.")
    parser.add_argument(
        "--recipe",
        choices=["custom", "paper"],
        default="custom",
        help="paper = Isztl et al. 2026 recipe as defaults: provided folders, full train folder, "
        "100-epoch cosine schedule, unweighted CE, no augmentation, no early stopping, best epoch "
        "by val balanced accuracy. Flags given explicitly still win and are logged as deviations.",
    )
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
        help="Training loss. --class-weights gives the per-class weights (focal alpha).",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--augment",
        choices=["none", "light"],
        default="none",
        help="light = horizontal flip, rotation +-15 deg, mild colour jitter, for every grade.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Frozen clean split (e.g. data/splits/eam_clean_v1.csv.gz) instead of the EAM folders.",
    )
    parser.add_argument(
        "--id-registry", type=Path, default=Path("data/splits/eam_id_registry.csv.gz")
    )
    parser.add_argument("--eam-root", type=Path, default=Path("data/eam/augmented_resized_V2"))
    parser.add_argument(
        "--image-size",
        type=int,
        default=0,
        help="Input side in pixels (multiple of 32); 0 = backbone default (256). Saved with the "
        "checkpoint's processor, so evaluation uses the same size.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="0 uses full EAM train split; >0 uses stratified subset for faster iteration.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after this many epochs without improving --select-metric; 0 disables.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=f"Continue an interrupted run from {resume.STATE_FILENAME} in --output-dir (saved after "
        "every epoch, removed when the run finishes). Pass the same arguments as the original run.",
    )
    parser.add_argument(
        "--select-metric",
        choices=sorted(SELECT_METRICS),
        default="qwk",
        help="Validation metric that picks the saved checkpoint (and drives --patience).",
    )
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        default=0,
        help="Stop after N epochs but keep the LR schedule of --epochs, so epochs 1..N get the "
        "same learning rates as in the full run (e.g. --epochs 100 --stop-after-epochs 15). "
        "0 = run all --epochs.",
    )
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
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse twice: once for --recipe, then with that recipe's values as defaults."""
    parser = build_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.recipe == "paper":
        parser.set_defaults(**PAPER_RECIPE)
    args = parser.parse_args(argv)
    if args.stop_after_epochs < 0 or args.stop_after_epochs > args.epochs:
        parser.error("--stop-after-epochs must be between 0 and --epochs")
    if args.patience < 0:
        parser.error("--patience must be >= 0")
    return args


def main() -> None:
    args = parse_args()

    set_seed(args.seed)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else None)
    )
    print(f"Device: {device} | AMP dtype: {amp_dtype} | Backbone: {args.backbone}")
    deviations = recipe_deviations(vars(args))
    if args.recipe == "paper":
        if deviations:
            print("[WARN] --recipe paper with deviations from the paper (paper -> ours):")
            for key, (paper_value, ours) in deviations.items():
                print(f"         {key}: {paper_value} -> {ours}")
        else:
            print("Recipe: paper (Isztl et al. 2026), no deviations.")
    if args.stop_after_epochs:
        print(
            f"LR schedule spans {args.epochs} epochs; training stops after {args.stop_after_epochs}."
        )
    select_key = SELECT_METRICS[args.select_metric]

    processor = AutoImageProcessor.from_pretrained(args.backbone)
    image_size = configure_image_size(processor, args.image_size)
    print(f"Input size: {image_size}x{image_size}")
    split_info: dict[str, str] = {}
    val_is_original: np.ndarray | None = None  # only for the provided folders
    if args.split_manifest is not None:
        records = load_clean_split(args.split_manifest, args.id_registry, args.eam_root)
        train_folder: Dataset = RecordDataset(records["train"])
        val_folder: Dataset = RecordDataset(records["val"])
        split_info = {
            "split_manifest": args.split_manifest.name,
            "split_manifest_sha256": sha256_file(args.split_manifest),
            "id_registry_sha256": sha256_file(args.id_registry),
        }
        print(
            f"Clean split {args.split_manifest.name} (sha256 {split_info['split_manifest_sha256'][:12]})"
        )
    else:
        splits = discover_eam_splits(args.eam_dir)
        train_folder = ImageFolder(splits["train"])
        val_folder = ImageFolder(splits["val"])
        check_grade_folders(train_folder.class_to_idx)
        check_grade_folders(val_folder.class_to_idx)
        # Original photos in the provided val folder, to track the augmentation shortcut per epoch.
        val_is_original = np.array(
            [bool(is_original_file(path)) for path, _ in val_folder.samples], dtype=bool
        )
        print(f"Val originals: {int(val_is_original.sum())} of {len(val_is_original)} files")

    train_indices = stratified_subsample_indices(
        train_folder.targets, args.max_train_samples, args.seed
    )
    train_subset = Subset(train_folder, train_indices)
    sampled_targets = [train_folder.targets[i] for i in train_indices]
    print(
        f"Train samples: {len(train_subset)} (full={len(train_folder)}) | Val samples: {len(val_folder)}"
    )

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
        image_size=image_size,
    ).to(device)

    cw = compute_class_weights(sampled_targets, args.class_weights)
    if cw is not None:
        cw = cw.to(device)
    focal_gamma = args.focal_gamma if args.loss == "focal" else 0.0
    criterion: nn.Module = (
        FocalLoss(gamma=focal_gamma, alpha=cw)
        if args.loss == "focal"
        else nn.CrossEntropyLoss(weight=cw)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    history: list[dict[str, float]] = []
    best_score = -1.0  # best value of --select-metric so far
    best_epoch = 0
    epochs_no_improve = 0
    global_step = 0
    start_epoch = 1
    resumed_at: list[int] = []
    saved_state: dict | None = None
    if args.resume:
        saved_state = resume.load_state(args.output_dir, config)
        model.load_state_dict(saved_state["model"])
        optimizer.load_state_dict(saved_state["optimizer"])
        scheduler.load_state_dict(saved_state["scheduler"])
        history = saved_state["history"]
        # "best_qwk": states saved before --select-metric existed (always QWK then).
        best_score = saved_state.get("best_score", saved_state.get("best_qwk"))
        best_epoch = saved_state["best_epoch"]
        epochs_no_improve = saved_state["epochs_no_improve"]
        global_step = saved_state["global_step"]
        start_epoch = saved_state["epoch"] + 1
        resumed_at = [*saved_state["resumed_at"], start_epoch]
        print(
            f"Resuming {args.output_dir} at epoch {start_epoch}/{args.epochs} "
            f"(best {select_key} {best_score:.4f} at epoch {best_epoch}, step {global_step})"
        )
    else:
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
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device),
            "amp_dtype": str(amp_dtype),
            "torch_version": torch.__version__,
            **split_info,
            "input_size": image_size,
            "recipe_deviations": {k: list(v) for k, v in deviations.items()},
            "n_train": len(train_ds),
            "n_train_full": len(train_folder),
            "n_val": len(val_ds),
            "train_class_counts": train_counts.tolist(),
            "val_class_counts": val_counts.tolist(),
            "class_weights_values": cw.tolist() if cw is not None else None,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "trainable_param_count": int(
                sum(p.numel() for p in model.parameters() if p.requires_grad)
            ),
        },
        resume_id=saved_state["wandb_run_id"] if saved_state else None,
    )
    if run is not None:
        run.define_metric("trainer/global_step")
        run.define_metric("train/*", step_metric="trainer/global_step")
        run.define_metric("epoch")
        run.define_metric("epoch/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("val/qwk", summary="max")
        run.define_metric("val/balanced_acc", summary="max")
        run.define_metric("val/loss", summary="min")
        tracking.save_run_reference(run, args.output_dir)
        if resumed_at:
            run.summary["resumed_at_epochs"] = resumed_at

    if saved_state is not None:
        # Last, after model init and W&B setup, so the next epoch draws the same shuffle order and
        # augmentation seeds as it would have without the interruption.
        resume.restore_rng_state(saved_state["rng"])
        del saved_state

    stop_now = False
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses = LossTracker(cw, focal_gamma)
        window_losses = LossTracker(cw, focal_gamma)
        running_correct = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"Epoch {epoch}/{args.epochs}",
        )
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
            epoch_losses.update(logits, labels)
            window_losses.update(logits, labels)
            running_correct += int((logits.argmax(dim=-1) == labels).sum().item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if run is not None and (
                    global_step % args.log_every == 0 or step == len(train_loader)
                ):
                    step_payload = {
                        "trainer/global_step": global_step,
                        "train/loss": window_losses.ce,
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/grad_norm": grad_norm,
                        "train/grad_clipped": float(grad_norm > args.max_grad_norm),
                        "train/epoch_progress": epoch - 1 + step / len(train_loader),
                    }
                    if not window_losses.is_plain:
                        step_payload["train/objective"] = window_losses.objective
                    run.log(step_payload)
                    window_losses.reset()

        train_loss = epoch_losses.ce
        train_acc = running_correct / max(len(train_ds), 1)
        train_elapsed = time.perf_counter() - t0
        peak_mem_gb = (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        )
        val_metrics, val_report, val_true, val_pred = evaluate_split(
            model, val_loader, device, amp_dtype, cw, focal_gamma
        )
        if val_is_original is not None and val_is_original.any():
            orig = subset_metrics(val_true[val_is_original], val_pred[val_is_original])
            val_metrics["val_orig_balanced_acc"] = orig["balanced_accuracy"]
            val_metrics["val_orig_acc"] = orig["accuracy"]
            val_metrics["val_orig_qwk"] = orig["qwk"]
        elapsed = time.perf_counter() - t0

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **({"train_objective": epoch_losses.objective} if not epoch_losses.is_plain else {}),
            "train_acc": train_acc,
            "epoch_sec": elapsed,
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"acc={val_metrics['val_acc']:.4f} | bacc={val_metrics['val_balanced_acc']:.4f} | "
            f"f1={val_metrics['val_macro_f1']:.4f} | "
            f"qwk={val_metrics['val_qwk']:.4f}"
            + (
                f" | orig bacc={val_metrics['val_orig_balanced_acc']:.4f}"
                if "val_orig_balanced_acc" in val_metrics
                else ""
            )
            + f" ({elapsed:.1f}s)"
        )

        is_best = val_metrics[select_key] > best_score
        if run is not None:
            payload = {
                "epoch": epoch,
                "epoch/train_loss": train_loss,
                **(
                    {"epoch/train_objective": epoch_losses.objective}
                    if not epoch_losses.is_plain
                    else {}
                ),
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
            best_score = val_metrics[select_key]
            best_epoch = epoch
            epochs_no_improve = 0
            if run is not None:
                run.summary["best/epoch"] = epoch
                run.summary["best/select_metric"] = select_key
                for k, v in val_metrics.items():
                    run.summary[f"best/{k}"] = v
            model.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
            print(
                f"  -> Saved new best checkpoint ({select_key}={best_score:.4f}) to {args.output_dir}"
            )
        else:
            epochs_no_improve += 1

        # Written every epoch so an interrupted run keeps its curves.
        with (args.output_dir / "training_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        if patience_exhausted(epochs_no_improve, args.patience):
            print(
                f"Early stopping triggered after {args.patience} epochs without "
                f"{select_key} improvement."
            )
            break
        stop_now = should_stop_early(epoch, args.stop_after_epochs)
        if epoch < args.epochs:
            # Saved after the best checkpoint: a crash in between replays this epoch on resume.
            # Also kept after --stop-after-epochs, so the run can be extended later with --resume.
            resume.save_state(
                args.output_dir,
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "history": history,
                    "resumed_at": resumed_at,
                    "config": config,
                    "wandb_run_id": run.id if run is not None else None,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": resume.capture_rng_state(),
                },
            )
        if stop_now:
            print(
                f"Stopping after epoch {epoch} (--stop-after-epochs); the LR schedule was "
                f"planned for {args.epochs} epochs."
            )
            break

    if not stop_now:
        resume.clear_state(args.output_dir)
    print(f"Training complete. Best {select_key}: {best_score:.4f} (epoch {best_epoch})")

    if args.split_manifest is None and history:
        match = paper_match_summary(history, args.epochs, deviations)
        with (args.output_dir / "paper_match_summary.json").open("w", encoding="utf-8") as f:
            json.dump(match, f, indent=2)
        paper = match["paper_val_balanced_accuracy"]
        print(f"Paper comparison (EAM val, all files; paper SwinV2-tiny {paper:.2%}):")
        for rule, sel in match["selection"].items():
            verdict = "within" if sel["within_tolerance"] else "outside"
            print(
                f"  {rule:<22} epoch {sel['epoch']:>3d}: balanced acc {sel['val_balanced_acc']:.2%} "
                f"({sel['gap_to_paper_pp']:+.1f} pp, {verdict} +/-{match['tolerance_pp']:g} pp)"
                + (
                    f" | originals only {sel['val_orig_balanced_acc']:.2%}"
                    if "val_orig_balanced_acc" in sel
                    else ""
                )
            )
        if run is not None:
            for rule, sel in match["selection"].items():
                for k, v in sel.items():
                    run.summary[f"paper_match/{rule}/{k}"] = v

    if run is not None:
        run.summary["epochs_completed"] = len(history)
        run.summary["early_stopped"] = len(history) < args.epochs
        run.summary["stop_after_epochs"] = args.stop_after_epochs
        run.summary["total_train_time_min"] = sum(r["epoch_sec"] for r in history) / 60.0
        if args.wandb_log_model and best_epoch > 0:
            tracking.log_model_artifact(
                run,
                args.output_dir,
                name=f"swinv2-dr-{run.id}",
                metadata={
                    "best_epoch": best_epoch,
                    "select_metric": select_key,
                    "best_score": best_score,
                    **config,
                },
                aliases=["best", f"epoch-{best_epoch}"],
            )
        run.finish()


if __name__ == "__main__":
    main()
