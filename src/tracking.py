"""Optional Weights & Biases experiment tracking shared by training and evaluation scripts.

All helpers degrade to no-ops when ``wandb`` is not installed or ``--wandb-mode disabled`` is
passed, so the pipeline never hard-depends on a W&B account (e.g. CPU unit tests, offline demos).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from src.constants import ICDR_LABELS

DEFAULT_WANDB_PROJECT = "dr-grading-swinv2"
WANDB_RUN_FILENAME = "wandb_run.json"
CLASS_NAMES = [ICDR_LABELS[i] for i in range(len(ICDR_LABELS))]

try:  # pragma: no cover - exercised only when wandb is installed
    import wandb
except ImportError:  # pragma: no cover
    wandb = None  # type: ignore[assignment]


def add_wandb_args(parser: argparse.ArgumentParser) -> None:
    """Register the common W&B CLI flags on an argparse parser."""
    group = parser.add_argument_group("Weights & Biases")
    group.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default=os.environ.get("WANDB_MODE", "online"),
        help="online syncs live; offline writes ./wandb for later `wandb sync`; disabled = no-op.",
    )
    group.add_argument(
        "--wandb-project",
        default=None,
        help=f"Defaults to $WANDB_PROJECT, else the training run's project, else "
        f"'{DEFAULT_WANDB_PROJECT}'.",
    )
    group.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    group.add_argument("--wandb-run-name", default=None)
    group.add_argument(
        "--wandb-group",
        default=None,
        help="Group related runs. Defaults to the checkpoint dir name so train + eval runs of one "
        "model sit together.",
    )
    group.add_argument("--wandb-tags", nargs="*", default=[])


def init_run(
    args: argparse.Namespace,
    job_type: str,
    config: dict[str, Any],
    group: str | None = None,
    name: str | None = None,
    project: str | None = None,
    resume_id: str | None = None,
):
    """Start a W&B run. Returns ``None`` when tracking is disabled/unavailable.

    Evaluation deliberately starts a *new* run (same group) instead of resuming the finished
    training run: summary updates on resumed finished runs are not reliably persisted server-side
    and resuming also overwrites the training run's job_type/tags.

    ``resume_id`` continues an interrupted (crashed) training run under the same id, so its
    curves stay in one run; config values that changed on restart (e.g. ``num_workers``) are
    overwritten rather than rejected.
    """
    if args.wandb_mode == "disabled":
        return None
    if wandb is None:
        print("[WARN] wandb is not installed; continuing without experiment tracking.")
        return None

    kwargs: dict[str, Any] = {
        "project": args.wandb_project
        or os.environ.get("WANDB_PROJECT")
        or project
        or DEFAULT_WANDB_PROJECT,
        "entity": args.wandb_entity,
        "mode": args.wandb_mode,
        "job_type": job_type,
        "config": config,
        "tags": list(args.wandb_tags) + [job_type],
        "group": args.wandb_group or group,
        "name": args.wandb_run_name or name,
    }
    if resume_id is not None:
        kwargs.update(id=resume_id, resume="must", config=None)
    run = wandb.init(**kwargs)
    if resume_id is not None:
        run.config.update(config, allow_val_change=True)
    print(f"W&B run: {run.name} ({run.id}) mode={args.wandb_mode} url={run.url or 'n/a'}")
    return run


def save_run_reference(run, output_dir: Path) -> None:
    """Persist run id/project/group next to the checkpoint so evaluation can link to it."""
    if run is None:
        return
    payload = {
        "id": run.id,
        "name": run.name,
        "project": run.project,
        "entity": run.entity,
        "group": run.group,
        "url": run.url,
        "model_artifact": None,
    }
    with (output_dir / WANDB_RUN_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_run_reference(model_dir: Path) -> dict | None:
    path = model_dir / WANDB_RUN_FILENAME
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def confusion_matrix_plot(labels: np.ndarray, preds: np.ndarray, title: str):
    """Interactive W&B confusion matrix (None when tracking is unavailable)."""
    if wandb is None:
        return None
    return wandb.plot.confusion_matrix(
        y_true=np.asarray(labels).tolist(),
        preds=np.asarray(preds).tolist(),
        class_names=CLASS_NAMES,
        title=title,
    )


def per_class_table(report: dict):
    """Turn an sklearn ``classification_report(output_dict=True)`` into a W&B table."""
    if wandb is None:
        return None
    table = wandb.Table(columns=["grade", "class", "precision", "recall", "f1", "support"])
    for idx, name in enumerate(CLASS_NAMES):
        row = report.get(name, {})
        table.add_data(
            idx,
            name,
            row.get("precision", 0.0),
            row.get("recall", 0.0),
            row.get("f1-score", 0.0),
            int(row.get("support", 0)),
        )
    return table


def flatten_per_class(report: dict, prefix: str) -> dict[str, float]:
    """Scalar per-class recall/F1 keys (line-chartable across epochs/runs)."""
    out: dict[str, float] = {}
    for idx, name in enumerate(CLASS_NAMES):
        row = report.get(name, {})
        out[f"{prefix}/recall_{idx}_{_slug(name)}"] = float(row.get("recall", 0.0))
        out[f"{prefix}/f1_{idx}_{_slug(name)}"] = float(row.get("f1-score", 0.0))
    return out


def log_model_artifact(run, model_dir: Path, name: str, metadata: dict, aliases: list[str]) -> None:
    """Upload a HF checkpoint directory as a versioned W&B model artifact.

    The artifact reference is written into ``wandb_run.json`` so the evaluation run can declare
    it as an input (model lineage: train run -> model artifact -> eval run).
    """
    if run is None or wandb is None:
        return
    artifact = wandb.Artifact(name=name, type="model", metadata=metadata)
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and path.name != WANDB_RUN_FILENAME:
            artifact.add_file(str(path))
    run.log_artifact(artifact, aliases=aliases)

    ref = load_run_reference(model_dir) or {}
    ref["model_artifact"] = f"{run.entity}/{run.project}/{name}:{aliases[0]}"
    with (model_dir / WANDB_RUN_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2)


def _slug(text: str) -> str:
    return text.lower().replace(" ", "_")
