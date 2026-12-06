"""Sanity checks against Isztl et al. 2026 (SwinV2-tiny on EAM, 69.61% "accuracy").

Three checks, all torch-free so they can be unit tested anywhere:

1. **Same data** (:func:`count_eam`, :func:`check_dataset_version`): does the local copy of EAM have
   the paper's 143,669 files, and the per-split / per-grade counts of the Kaggle v2 release that our
   earlier runs used? A mismatch means a different dataset version, and no score comparison is fair.
2. **Same recipe** (:data:`PAPER_RECIPE`, :func:`best_epoch`, :func:`paper_match_summary`): the
   paper's training recipe on the provided folders, with the epoch picked by validation accuracy and
   balanced accuracy on validation reported, as the paper did.
3. **Shortcut test** (:func:`shortcut_report`): score one model on the augmented copies and on the
   original photos separately, per grade. A large gap means the headline number is helped by the
   augmented copies (grade 0 is never augmented, so "looks augmented" alone means "not grade 0").

Original vs augmented is decided by :func:`src.clean_split.parse_eam_filename` (the ``-600``
suffix scheme checked on all 143,669 files when the clean split was built), not by a guessed regex.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.clean_split import EAM_SPLITS, parse_eam_filename
from src.constants import REFERABLE_DR_THRESHOLD
from src.metrics import confusion_counts, kappa_from_confusion

N_GRADES = 5
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# --------------------------------------------------------------------------------------------
# What the paper reports (Isztl et al. 2026, SwinV2-tiny row and Methods)
# --------------------------------------------------------------------------------------------

PAPER_REFERENCE = {
    "total_files": 143_669,
    "split_fractions": {"train": 0.80, "val": 0.10, "test": 0.10},
    # The paper calls this "Severe NPDR: 8.22%". In the data it is the PDR (grade 4) share of the
    # provided train folder (9,475 / 115,241); Severe NPDR is 6.9%. Never quote it as Severe NPDR.
    "quoted_8_22_percent": 0.0822,
    "swinv2_tiny_val": {
        # Reported as "top-1 accuracy"; only balanced (macro) accuracy fits the paper's F1 / AUROC.
        "balanced_accuracy": 0.6961,
        "macro_f1": 0.7020,
        "macro_auroc": 0.9202,
    },
}

# The paper's training recipe (Methods). Values are train_swin.py argument names.
PAPER_RECIPE = {
    "epochs": 100,
    "lr": 4e-4,
    "weight_decay": 0.05,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "batch_size": 64,
    "grad_accum": 4,  # effective batch 256
    "class_weights": "none",
    "loss": "ce",
    "augment": "none",
    "max_train_samples": 0,  # full provided train folder, augmented copies included
    "split_manifest": None,  # the provided train/val/test folders, not the clean split
    "select_metric": "balanced_acc",
    "patience": 0,  # no early stopping in the paper
    "seed": 42,
}

# Counts of the Kaggle EAM v2 release (augmented_resized_V2) as scanned on the 4090, 5 Dec 2026.
# [grade 0, 1, 2, 3, 4] per split. "original" = files without an augmentation suffix after -600.
EAM_V2_COUNTS = {
    "all": {
        "train": [55_162, 18_470, 24_198, 7_936, 9_475],
        "val": [6_895, 1_840, 3_024, 1_000, 1_468],
        "test": [6_896, 1_862, 2_999, 978, 1_466],
    },
    "original": {
        "train": [55_162, 3_700, 12_100, 995, 1_905],
        "val": [6_895, 462, 1_510, 125, 245],
        "test": [6_896, 465, 1_513, 127, 251],
    },
}

DEFAULT_TOLERANCE_PP = 2.0  # "within about 1-2 points of 69.6% means the pipeline matches"


# --------------------------------------------------------------------------------------------
# Check 1: same data
# --------------------------------------------------------------------------------------------


def is_original_file(name: str) -> bool | None:
    """True for an un-augmented EAM file, False for an augmented copy, None if the name is unknown."""
    try:
        return parse_eam_filename(Path(name).name).is_original
    except ValueError:
        return None


@dataclass
class EamCounts:
    all: dict[str, list[int]] = field(default_factory=dict)
    original: dict[str, list[int]] = field(default_factory=dict)
    unparsed: dict[str, int] = field(default_factory=dict)
    unparsed_examples: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return int(sum(sum(v) for v in self.all.values()))

    def as_dict(self) -> dict:
        return {
            "all": self.all,
            "original": self.original,
            "unparsed": self.unparsed,
            "unparsed_examples": self.unparsed_examples,
            "total": self.total,
        }


def count_eam(split_dirs: dict[str, Path], n_examples: int = 5) -> EamCounts:
    """Count files per split and grade, all and un-augmented, under ``<split>/<grade>/``."""
    counts = EamCounts()
    for split in EAM_SPLITS:
        split_dir = split_dirs[split]
        all_c, orig_c = [0] * N_GRADES, [0] * N_GRADES
        unparsed = 0
        for grade in range(N_GRADES):
            folder = Path(split_dir) / str(grade)
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing EAM folder: {folder}")
            for path in folder.iterdir():
                if not (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
                    continue
                all_c[grade] += 1
                original = is_original_file(path.name)
                if original is None:
                    unparsed += 1
                    if len(counts.unparsed_examples) < n_examples:
                        counts.unparsed_examples.append(f"{split}/{grade}/{path.name}")
                elif original:
                    orig_c[grade] += 1
        counts.all[split] = all_c
        counts.original[split] = orig_c
        counts.unparsed[split] = unparsed
    return counts


@dataclass(frozen=True)
class Check:
    name: str
    expected: object
    observed: object
    ok: bool
    note: str = ""

    def line(self) -> str:
        mark = "PASS" if self.ok else "FAIL"
        text = f"[{mark}] {self.name}: expected {self.expected}, found {self.observed}"
        return f"{text}  ({self.note})" if self.note else text


def check_dataset_version(counts: EamCounts, split_tolerance_pp: float = 1.0) -> list[Check]:
    """Compare local counts with the paper's totals and the known EAM v2 counts."""
    checks: list[Check] = []
    total = counts.total
    checks.append(
        Check(
            "total files (paper: 143,669)",
            PAPER_REFERENCE["total_files"],
            total,
            total == PAPER_REFERENCE["total_files"],
        )
    )
    for split, frac in PAPER_REFERENCE["split_fractions"].items():
        observed = sum(counts.all.get(split, [])) / total if total else 0.0
        checks.append(
            Check(
                f"{split} share of all files (paper: {frac:.0%})",
                f"{frac:.1%} +/- {split_tolerance_pp:g} pp",
                f"{observed:.1%}",
                abs(observed - frac) * 100 <= split_tolerance_pp,
            )
        )
    for kind in ("all", "original"):
        for split in EAM_SPLITS:
            expected = EAM_V2_COUNTS[kind][split]
            observed = getattr(counts, kind).get(split)
            checks.append(
                Check(
                    f"{split} per-grade counts, {kind} files (EAM v2)",
                    expected,
                    observed,
                    observed == expected,
                )
            )
    train = counts.all.get("train", [0] * N_GRADES)
    pdr_share = train[4] / sum(train) if sum(train) else 0.0
    checks.append(
        Check(
            "paper's '8.22%' = PDR (grade 4) share of provided train folder",
            f"{PAPER_REFERENCE['quoted_8_22_percent']:.2%}",
            f"{pdr_share:.2%}",
            round(pdr_share, 4) == PAPER_REFERENCE["quoted_8_22_percent"],
            "the paper labels it Severe NPDR; it is PDR. Severe NPDR share here: "
            f"{(train[3] / sum(train) if sum(train) else 0):.2%}",
        )
    )
    n_unparsed = sum(counts.unparsed.values())
    checks.append(
        Check(
            "every file name fits the EAM -600[-AUG] scheme",
            0,
            n_unparsed,
            n_unparsed == 0,
            "unknown names are counted as neither original nor augmented" if n_unparsed else "",
        )
    )
    return checks


# --------------------------------------------------------------------------------------------
# Check 2: same recipe
# --------------------------------------------------------------------------------------------

SELECT_METRICS = {"qwk": "val_qwk", "acc": "val_acc", "balanced_acc": "val_balanced_acc"}


def recipe_deviations(config: dict) -> dict[str, tuple[object, object]]:
    """Recipe settings in ``config`` that differ from the paper: {name: (paper, ours)}."""
    out = {}
    for key, paper_value in PAPER_RECIPE.items():
        ours = config.get(key)
        if ours is not None and not isinstance(ours, (int, float, str)):
            ours = str(ours)
        if isinstance(paper_value, float) and isinstance(ours, (int, float)):
            same = abs(paper_value - float(ours)) < 1e-12
        else:
            same = ours == paper_value
        if not same:
            out[key] = (paper_value, ours)
    return out


def should_stop_early(epoch: int, stop_after_epochs: int) -> bool:
    """True once ``epoch`` (1-based) reaches --stop-after-epochs (0 = never).

    The LR schedule keeps its full --epochs length, so epochs 1..N get the same learning rates as
    the first N epochs of the full run.
    """
    return stop_after_epochs > 0 and epoch >= stop_after_epochs


def patience_exhausted(epochs_no_improve: int, patience: int) -> bool:
    """Early stopping on the selection metric; patience 0 disables it (the paper's setting)."""
    return patience > 0 and epochs_no_improve >= patience


def best_epoch(history: list[dict], metric_key: str) -> dict:
    """The history record with the highest ``metric_key`` (first one on ties)."""
    if not history:
        raise ValueError("empty training history")
    return max(history, key=lambda r: (r[metric_key], -r["epoch"]))


def paper_match_summary(
    history: list[dict],
    planned_epochs: int,
    deviations: dict | None = None,
    tolerance_pp: float = DEFAULT_TOLERANCE_PP,
) -> dict:
    """Compare the best validation balanced accuracy with the paper's 69.61%.

    Reports two selection rules, both on validation as in the paper: epoch with the best balanced
    accuracy (the paper's "accuracy" is most likely balanced) and epoch with the best standard
    accuracy (the literal reading). Both are optimistic: the epoch is picked on the same set.
    """
    paper = PAPER_REFERENCE["swinv2_tiny_val"]["balanced_accuracy"]
    out: dict = {
        "paper_val_balanced_accuracy": paper,
        "tolerance_pp": tolerance_pp,
        "epochs_run": len(history),
        "planned_epochs": planned_epochs,
        "recipe_deviations": {k: list(v) for k, v in (deviations or {}).items()},
        "selection": {},
    }
    for rule, key in (("best_val_balanced_acc", "val_balanced_acc"), ("best_val_acc", "val_acc")):
        rec = best_epoch(history, key)
        bacc = float(rec["val_balanced_acc"])
        gap_pp = (bacc - paper) * 100
        entry = {
            "epoch": int(rec["epoch"]),
            "val_balanced_acc": bacc,
            "val_acc": float(rec["val_acc"]),
            "gap_to_paper_pp": gap_pp,
            "within_tolerance": abs(gap_pp) <= tolerance_pp,
        }
        for extra in ("val_macro_f1", "val_macro_auroc", "val_qwk", "val_orig_balanced_acc"):
            if extra in rec:
                entry[extra] = float(rec[extra])
        out["selection"][rule] = entry
    return out


# --------------------------------------------------------------------------------------------
# Check 3: shortcut test (augmented copies vs original photos)
# --------------------------------------------------------------------------------------------


def _recalls(y_true: np.ndarray, y_pred: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for g in range(N_GRADES):
        mask = y_true == g
        out.append(float(np.mean(y_pred[mask] == g)) if mask.any() else None)
    return out


def subset_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Balanced accuracy, accuracy, QWK, kappa, referable sens/spec and per-grade recall."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = int(y_true.size)
    if n == 0:
        return {"n": 0}
    cm = confusion_counts(y_true, y_pred, N_GRADES)
    recalls = _recalls(y_true, y_pred)
    present = [r for r in recalls if r is not None]
    ref_t = y_true >= REFERABLE_DR_THRESHOLD
    ref_p = y_pred >= REFERABLE_DR_THRESHOLD
    return {
        "n": n,
        "n_per_grade": np.bincount(y_true, minlength=N_GRADES).tolist(),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(np.mean(present)),
        "qwk": kappa_from_confusion(cm, weights="quadratic"),
        "cohen_kappa": kappa_from_confusion(cm),
        "referable_sensitivity": float(np.mean(ref_p[ref_t])) if ref_t.any() else None,
        "referable_specificity": float(np.mean(~ref_p[~ref_t])) if (~ref_t).any() else None,
        "recall_per_grade": recalls,
        "confusion_matrix": cm.tolist(),
    }


def augmentation_code(name: str) -> str:
    """'-FA', '-FS-HFA', ... for an augmented copy, 'original' for an original, '?' if unknown."""
    try:
        aug = parse_eam_filename(Path(name).name).aug
    except ValueError:
        return "?"
    return aug or "original"


def shortcut_report(y_true, y_pred, file_names: list[str]) -> dict:
    """Metrics on all files, original photos only and augmented copies only, plus the gaps.

    ``per_aug_code`` breaks augmented copies down by suffix per grade, which is where the
    shortcut shows up (e.g. grade-2 test copies use '-HBF', a grade-3 suffix in train).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    codes = [augmentation_code(n) for n in file_names]
    is_orig = np.array([c == "original" for c in codes])
    is_aug = np.array([c not in ("original", "?") for c in codes])

    report = {
        "all": subset_metrics(y_true, y_pred),
        "original": subset_metrics(y_true[is_orig], y_pred[is_orig]),
        "augmented": subset_metrics(y_true[is_aug], y_pred[is_aug]),
        "n_unparsed": int(sum(c == "?" for c in codes)),
    }
    a, o = report["all"], report["original"]
    if o["n"]:
        report["drop_all_to_original_pp"] = {
            k: (a[k] - o[k]) * 100 for k in ("balanced_accuracy", "accuracy", "qwk")
        }

    per_code: dict[str, dict] = {}
    by = Counter(zip(codes, y_true.tolist()))
    for (code, grade), n in sorted(by.items()):
        if code in ("original", "?"):
            continue
        mask = np.array([c == code for c in codes]) & (y_true == grade)
        preds = np.bincount(y_pred[mask], minlength=N_GRADES).tolist()
        per_code.setdefault(code, {})[str(grade)] = {
            "n": int(n),
            "recall": float(np.mean(y_pred[mask] == grade)),
            "predicted_grade_counts": preds,
        }
    report["per_aug_code"] = per_code
    return report


def shortcut_lines(report: dict, label: str) -> list[str]:
    """Human-readable summary of :func:`shortcut_report`."""

    def fmt(x):
        return "  -  " if x is None else f"{x:.2f}"

    lines = [f"Shortcut test, {label}"]
    lines.append(f"{'subset':<10}{'n':>8}{'bal.acc':>9}{'acc':>7}{'QWK':>7}  recall grade 0..4")
    for subset in ("all", "original", "augmented"):
        m = report[subset]
        if not m["n"]:
            lines.append(f"{subset:<10}{0:>8}")
            continue
        rec = " ".join(fmt(r) for r in m["recall_per_grade"])
        lines.append(
            f"{subset:<10}{m['n']:>8}{m['balanced_accuracy']:>9.3f}{m['accuracy']:>7.3f}"
            f"{m['qwk']:>7.3f}  {rec}"
        )
    drop = report.get("drop_all_to_original_pp")
    if drop:
        lines.append(
            f"all -> originals: balanced accuracy {-drop['balanced_accuracy']:+.1f} pp, "
            f"QWK {-drop['qwk'] / 100:+.3f}"
        )
    if report["n_unparsed"]:
        lines.append(
            f"[WARN] {report['n_unparsed']} file names did not parse (left out of subsets)"
        )
    return lines
