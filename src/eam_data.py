"""Load EAM split folders with the optional original-only filter applied (shared by train/eval)."""

from __future__ import annotations

import argparse
from pathlib import Path

from torchvision.datasets import ImageFolder

from src.eam_filter import (
    DEFAULT_AUGMENTED_PATTERN,
    EAM_IMAGE_MODES,
    FilterReport,
    check_filter_matched,
    filter_samples,
)


def add_eam_filter_args(parser: argparse.ArgumentParser, default_mode: str | None = "all") -> None:
    parser.add_argument(
        "--eam-images",
        choices=EAM_IMAGE_MODES,
        default=default_mode,
        help="'original' drops the pre-made augmented copies shipped in the Kaggle EAM release "
        "from every split (train, val, test); 'all' keeps them (paper setup).",
    )
    parser.add_argument(
        "--augmented-pattern",
        type=str,
        default=None,
        help="Regex (case-insensitive) matched against the file stem and sub-folder names to "
        f"spot augmented copies. Default: {DEFAULT_AUGMENTED_PATTERN}",
    )
    parser.add_argument(
        "--allow-empty-filter",
        action="store_true",
        help="Do not fail when --eam-images original matches no file in a split.",
    )


def load_eam_split(
    split_dir: Path,
    split: str,
    mode: str = "all",
    pattern: str | None = None,
    allow_empty: bool = False,
) -> tuple[ImageFolder, FilterReport]:
    """ImageFolder over split_dir whose samples/targets exclude augmented copies if requested."""
    folder = ImageFolder(split_dir)
    if folder.class_to_idx != {str(c): c for c in range(5)}:
        raise RuntimeError(f"Unexpected EAM class folders in {split_dir}: {folder.class_to_idx}")
    kept, report = filter_samples(folder.samples, split_dir, mode=mode, pattern=pattern)
    check_filter_matched(report, split, allow_empty=allow_empty)
    folder.samples = kept
    folder.imgs = kept
    folder.targets = [label for _, label in kept]
    print(report.summary_line(split))
    if report.dropped_examples:
        print(f"    e.g. dropped: {', '.join(report.dropped_examples)}")
    return folder, report
