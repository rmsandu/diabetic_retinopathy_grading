"""Show how EAM image files are named, to check which ones are pre-made augmented copies.

Run this once on the machine that holds the data, before training with --eam-images original:

    uv run python -m scripts.audit_eam_files --eam-dir data/eam

For each split it prints:
  * per-class counts for all files, and for the files the augmented pattern would keep/drop,
  * the most common file-name "shapes" (digit runs replaced by #) with an example each,
    so an unexpected naming scheme for the augmented copies is easy to spot.

If the pattern misses the copies (e.g. they are named ``1234_left_3.jpeg``), pass a better one
with --augmented-pattern here, and the same value to train_swin / evaluate_model.
Torch-free; only needs the standard library.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.eam_filter import compile_pattern, filter_samples

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def find_split_dirs(eam_root: Path) -> dict[str, Path]:
    for candidate in [eam_root, *sorted(p for p in eam_root.rglob("*") if p.is_dir())]:
        found = {
            s: candidate / s
            for s in SPLITS
            if (candidate / s).is_dir() and all((candidate / s / str(c)).is_dir() for c in range(5))
        }
        if len(found) == 3:
            return found
    raise FileNotFoundError(
        f"No train/val/test folders with class sub-folders 0..4 under {eam_root}"
    )


def list_samples(split_dir: Path) -> list[tuple[str, int]]:
    samples = []
    for c in range(5):
        for p in sorted((split_dir / str(c)).rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((str(p), c))
    return samples


def name_shape(path: Path, split_dir: Path) -> str:
    """'12345_left_rot90.jpeg' -> '#_left_rot#.jpeg' (sub-folders below the class kept)."""
    rel = path.relative_to(split_dir)
    sub = "/".join(rel.parts[1:-1])
    shape = re.sub(r"[0-9a-f]{12,}", "<hex>", path.name.lower())
    shape = re.sub(r"\d+", "#", shape)
    return f"{sub}/{shape}" if sub else shape


def audit_split(split: str, split_dir: Path, pattern: str | None, top: int) -> dict:
    samples = list_samples(split_dir)
    _, report = filter_samples(samples, split_dir, mode="original", pattern=pattern, n_examples=10)
    shapes: Counter[str] = Counter()
    example: dict[str, str] = {}
    by_class: dict[str, Counter[int]] = defaultdict(Counter)
    regex = compile_pattern(pattern)
    flagged: dict[str, bool] = {}
    for path_str, label in samples:
        p = Path(path_str)
        s = name_shape(p, split_dir)
        shapes[s] += 1
        by_class[s][label] += 1
        example.setdefault(s, p.name)
        flagged.setdefault(s, bool(regex.search(p.stem)))

    total = [sum(1 for _, y in samples if y == c) for c in range(5)]
    print(f"\n=== EAM {split}: {len(samples)} files | per class {total}")
    print(f"    pattern keeps {report.n_kept} {report.as_dict()['kept_per_class']}")
    print(f"    pattern drops {report.n_dropped} {report.as_dict()['dropped_per_class']}")
    if report.dropped_examples:
        print(f"    dropped e.g.: {', '.join(report.dropped_examples[:5])}")
    print(f"    top {top} file-name shapes (count | per class | dropped? | example):")
    for s, n in shapes.most_common(top):
        per_class = [by_class[s][c] for c in range(5)]
        mark = "DROP" if flagged[s] else "keep"
        print(f"      {n:>7d} | {per_class} | {mark} | {s:<40s} | {example[s]}")
    return {
        "n_files": len(samples),
        "per_class": total,
        "filter": report.as_dict(),
        "top_shapes": [
            {
                "shape": s,
                "count": n,
                "per_class": [by_class[s][c] for c in range(5)],
                "example": example[s],
            }
            for s, n in shapes.most_common(top)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit EAM file names for augmented copies.")
    parser.add_argument("--eam-dir", type=Path, default=Path("data/eam"))
    parser.add_argument("--augmented-pattern", type=str, default=None)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    splits = find_split_dirs(args.eam_dir)
    report = {s: audit_split(s, d, args.augmented_pattern, args.top) for s, d in splits.items()}
    print(
        "\nCheck: with the copies removed, train should hold roughly 72k images and Severe (3) "
        "should be the rarest grade (~900). If 'pattern drops' is 0 or far off, look at the "
        "shapes above and pass --augmented-pattern."
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
