"""Separate the original EAM images from the pre-made augmented copies in the Kaggle release.

The Kaggle EAM release (v2) ships ~55% extra images that are augmented copies of originals
(flips, rotations, ...). Training on them over-represents the rare grades that were augmented,
and keeping them in val/test inflates scores (a copy of a test image can sit in train).

The file-name convention of those copies is not documented on the data card, so detection is a
regular expression over the image path relative to its split folder (file stem and any
subfolder names). ``scripts/audit_eam_files.py`` prints the name patterns present on disk so the
expression can be checked, or replaced with ``--augmented-pattern``, before a run.

Torch-free on purpose so it can be unit tested anywhere.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

EAM_IMAGE_MODES = ("all", "original")

# Matches a marker token such as "aug", "augmented", "flip", "rot90", "rotated", "mirror",
# "bright", "contrast", "zoom" or "copy", delimited by _ - . space, digits, or the string edges.
DEFAULT_AUGMENTED_PATTERN = (
    r"(?:^|[_\-\s.])"
    r"(?:aug(?:mented|mentation)?|flip(?:ped)?|h?v?flip|rot(?:ate|ated|ation)?\d*|"
    r"mirror(?:ed)?|bright(?:ness)?|contrast|zoom(?:ed)?|copy)"
    r"(?:[_\-\s.\d]|$)"
)


@dataclass
class FilterReport:
    """What a filter pass kept and dropped, per class."""

    mode: str
    pattern: str
    kept: Counter = field(default_factory=Counter)
    dropped: Counter = field(default_factory=Counter)
    dropped_examples: list[str] = field(default_factory=list)

    @property
    def n_kept(self) -> int:
        return int(sum(self.kept.values()))

    @property
    def n_dropped(self) -> int:
        return int(sum(self.dropped.values()))

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "pattern": self.pattern,
            "n_kept": self.n_kept,
            "n_dropped": self.n_dropped,
            "kept_per_class": [int(self.kept.get(c, 0)) for c in range(5)],
            "dropped_per_class": [int(self.dropped.get(c, 0)) for c in range(5)],
            "dropped_examples": self.dropped_examples,
        }

    def summary_line(self, split: str) -> str:
        kept = [int(self.kept.get(c, 0)) for c in range(5)]
        dropped = [int(self.dropped.get(c, 0)) for c in range(5)]
        present = [k for k in kept if k > 0]
        ratio = f"{max(present) / min(present):.0f}:1" if present else "n/a"
        return (
            f"EAM {split:>5s} [{self.mode}]: kept {self.n_kept} {kept} | "
            f"dropped {self.n_dropped} {dropped} | max:min class ratio {ratio}"
        )


def compile_pattern(pattern: str | None) -> re.Pattern[str]:
    return re.compile(pattern or DEFAULT_AUGMENTED_PATTERN, re.IGNORECASE)


def is_augmented(path: str | Path, split_root: str | Path | None, pattern: re.Pattern[str]) -> bool:
    """True if the file stem, or any folder between split_root and the file, matches pattern."""
    p = Path(path)
    try:
        rel = p.relative_to(split_root) if split_root is not None else Path(p.name)
    except ValueError:
        rel = Path(p.name)
    parts = [*rel.parent.parts, p.stem]
    return any(pattern.search(part) for part in parts)


def filter_samples(
    samples: list[tuple[str, int]],
    split_root: str | Path | None,
    mode: str = "all",
    pattern: str | None = None,
    n_examples: int = 5,
) -> tuple[list[tuple[str, int]], FilterReport]:
    """Return (kept samples, report). ``mode='all'`` keeps everything but still counts matches."""
    if mode not in EAM_IMAGE_MODES:
        raise ValueError(f"Unknown EAM image mode {mode!r}; expected one of {EAM_IMAGE_MODES}")
    regex = compile_pattern(pattern)
    report = FilterReport(mode=mode, pattern=regex.pattern)
    kept: list[tuple[str, int]] = []
    for path, label in samples:
        if mode == "original" and is_augmented(path, split_root, regex):
            report.dropped[int(label)] += 1
            if len(report.dropped_examples) < n_examples:
                report.dropped_examples.append(Path(path).name)
            continue
        kept.append((path, label))
        report.kept[int(label)] += 1
    return kept, report


class NoAugmentedImagesFound(RuntimeError):
    """Raised when mode='original' matched nothing, so the filter would silently do nothing."""


def check_filter_matched(report: FilterReport, split: str, allow_empty: bool = False) -> None:
    if report.mode == "original" and report.n_dropped == 0 and not allow_empty:
        raise NoAugmentedImagesFound(
            f"--eam-images original removed 0 files from EAM {split}. The augmented-copy naming "
            "is probably different from the pattern. Run `python -m scripts.audit_eam_files` to "
            "see the file-name patterns and pass the right one with --augmented-pattern "
            "(or --allow-empty-filter if this split really has no augmented copies)."
        )
