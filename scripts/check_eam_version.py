"""Sanity check 1: is the local EAM copy the same dataset version the paper used?

Counts every file per split and grade (all files and original photos only) and compares with
the paper's 143,669 total and ~80/10/10 split, and with the EAM v2 counts our earlier runs used.
Takes a few seconds (file names only, no images are opened). Torch-free.

    uv run python -m scripts.check_eam_version --eam-dir data/eam

Exit code 0 when every check passes, 1 otherwise. Writes the counts and checks to --out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.download_data import discover_eam_splits
from src.paper_check import check_dataset_version, count_eam


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eam-dir", type=Path, default=Path("data/eam"))
    parser.add_argument("--out", type=Path, default=Path("reports/eam_version_check.json"))
    args = parser.parse_args(argv)

    splits = discover_eam_splits(args.eam_dir)
    print(f"EAM split folders under {splits['train'].parent}")
    counts = count_eam(splits)
    for kind in ("all", "original"):
        for split in ("train", "val", "test"):
            c = getattr(counts, kind)[split]
            print(f"  {kind:<8} {split:<5} {sum(c):>7,d}  per grade {c}")

    checks = check_dataset_version(counts)
    print()
    for check in checks:
        print(check.line())
    n_fail = sum(not c.ok for c in checks)
    print(
        f"\n{len(checks) - n_fail}/{len(checks)} checks passed."
        + (" Same dataset version as the paper and our earlier runs." if n_fail == 0 else "")
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "eam_dir": str(args.eam_dir),
                "counts": counts.as_dict(),
                "checks": [c.__dict__ for c in checks],
                "all_passed": n_fail == 0,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"Saved {args.out}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
