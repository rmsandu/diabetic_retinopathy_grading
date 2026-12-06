"""Sanity check 3: does the model score higher on EAM's augmented copies than on original photos?

Scores one checkpoint on the provided EAM val/test folders, then reports balanced accuracy, QWK
and per-grade recall on (a) all files, (b) original photos only, (c) augmented copies only,
and per augmentation suffix. If (a) is much higher than (b), the paper-style number is helped by
the augmented copies: grade 0 is never augmented, and the suffixes differ by grade and split.

    # GPU inference + analysis (RTX 4090: ~1-2 min for val + test at 256 px)
    uv run python -m scripts.shortcut_test --model-dir models/paper_match_e15

    # Re-analyse cached logits without a GPU (torch not needed)
    uv run python -m scripts.shortcut_test --model-dir models/paper_match_e15 --from-cache

Writes <model-dir>/shortcut_test.json, shortcut_test.png and shortcut_logits.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.constants import ICDR_LABELS
from src.paper_check import PAPER_REFERENCE, shortcut_lines, shortcut_report

CACHE_NAME = "shortcut_logits.npz"


def plot_shortcut(reports: dict[str, dict], out_path: Path) -> None:
    """Per-grade recall, originals vs augmented copies, one panel per split."""
    splits = list(reports)
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5 * len(splits), 4.6), squeeze=False)
    x = np.arange(5)
    width = 0.38
    for ax, split in zip(axes[0], splits):
        rep = reports[split]
        for offset, subset, color in (
            (-width / 2, "original", "#2563EB"),
            (width / 2, "augmented", "#F59E0B"),
        ):
            m = rep[subset]
            if not m["n"]:
                continue
            vals = [np.nan if r is None else r for r in m["recall_per_grade"]]
            label = f"{subset} (n={m['n']:,}, bal. acc {m['balanced_accuracy']:.1%})"
            ax.bar(x + offset, vals, width, label=label, color=color)
        ax.axhline(
            PAPER_REFERENCE["swinv2_tiny_val"]["balanced_accuracy"],
            color="#6B7280",
            ls="--",
            lw=1,
            label="paper's 69.6% (bal. acc, all val files)",
        )
        ax.set_xticks(x, [f"{g}\n{ICDR_LABELS[g]}" for g in range(5)], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("recall (share of grade predicted correctly)")
        allm = rep["all"]
        ax.set_title(
            f"EAM {split}: all files bal. acc {allm['balanced_accuracy']:.1%}, "
            f"originals {rep['original']['balanced_accuracy']:.1%}",
            fontsize=10,
        )
        ax.legend(fontsize=7, loc="upper right")
        ax.text(width / 2, 0.02, "no\ncopies", fontsize=7, ha="center", va="bottom")
    fig.suptitle("Shortcut test: recall on original photos vs augmented copies", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_inference(
    model_dir: Path, eam_dir: Path, splits: list[str], batch_size: int, workers: int
) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    from scripts.download_data import discover_eam_splits
    from scripts.evaluate_model import FolderWithPaths, collect_logits

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).to(device)
    folders = discover_eam_splits(eam_dir)
    cache = {}
    for split in splits:
        ds = FolderWithPaths(ImageFolder(folders[split]), processor)
        loader = DataLoader(ds, batch_size=batch_size, num_workers=workers)
        logits, labels, paths = collect_logits(model, loader, device, f"EAM {split}")
        cache[f"{split}_logits"] = logits
        cache[f"{split}_labels"] = labels
        cache[f"{split}_names"] = np.array([Path(p).name for p in paths])
    return cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--eam-dir", type=Path, default=Path("data/eam"))
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument(
        "--from-cache", action="store_true", help=f"Reuse <model-dir>/{CACHE_NAME}."
    )
    args = parser.parse_args(argv)

    cache_path = args.model_dir / CACHE_NAME
    if args.from_cache:
        with np.load(cache_path) as npz:
            cache = {k: npz[k] for k in npz.files}
    else:
        cache = run_inference(
            args.model_dir, args.eam_dir, args.splits, args.batch_size, args.num_workers
        )
        np.savez_compressed(cache_path, **cache)
        print(f"Saved logits to {cache_path}")

    reports = {}
    for split in args.splits:
        logits = cache[f"{split}_logits"]
        rep = shortcut_report(
            cache[f"{split}_labels"], logits.argmax(axis=1), cache[f"{split}_names"].tolist()
        )
        reports[split] = rep
        print("\n".join(shortcut_lines(rep, f"EAM {split} ({args.model_dir.name})")))
        print()

    out_json = args.model_dir / "shortcut_test.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"model_dir": str(args.model_dir), "reports": reports}, f, indent=2)
    plot_shortcut(reports, args.model_dir / "shortcut_test.png")
    print(f"Saved {out_json} and {args.model_dir / 'shortcut_test.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
