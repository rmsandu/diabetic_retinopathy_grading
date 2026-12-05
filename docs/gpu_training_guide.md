# RTX 4090 (WSL) Training & Validation Guide

Run this guide on your **Windows + WSL2 (Ubuntu) NVIDIA RTX 4090 (24/25 GB VRAM)** machine on the `gpu-swin-training` branch.

---

## 1. Environment Setup (WSL2)

```bash
# Keep the repo, data and checkpoints on the WSL filesystem (~/...), not under /mnt/c:
# reading many small images through /mnt/c is several times slower.
mkdir -p ~/develop && cd ~/develop
git clone <YOUR_REPO_URL> diabetic_retinopathy_grading
cd diabetic_retinopathy_grading
git checkout gpu-swin-training

# Install uv if not present (installs to ~/.local/bin)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync a uv-managed Python 3.12 + training/dev/explainability extras into ./.venv (~7 GB)
uv sync --managed-python --extra train --extra dev --extra explain
```

> On Linux, `torch`/`torchvision` are pinned to the PyTorch **CUDA 12.6** wheel index
> (`[tool.uv.sources]` in `pyproject.toml`). The default PyPI build (CUDA 13.2) crashes with
> `munmap_chunk(): invalid pointer` on `torch.cuda.is_available()` under WSL with driver 610.x.
> macOS still resolves the PyPI build (MPS).

Verify CUDA & `bf16` support:
```bash
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"
```

> Run the training/evaluation scripts as modules (`python -m scripts.<name>`) from the repo root:
> they import `scripts.*` / `src.*`, which fails with `No module named 'scripts'` when launched as
> `python scripts/<name>.py`.

### Weights & Biases login
`wandb` ships with the `train` extra. Authenticate once (or export `WANDB_API_KEY`):
```bash
uv run wandb login
```
Tracking is **on by default** (`--wandb-mode online`, project `dr-grading-swinv2`). Use
`--wandb-mode offline` on a flaky connection (then `uv run wandb sync wandb/offline-run-*`) or
`--wandb-mode disabled` to turn it off. `WANDB_PROJECT` / `WANDB_ENTITY` / `WANDB_MODE` env vars
are respected.

---

## 2. Kaggle Credentials & Dataset Download

Place your `kaggle.json` API token at `~/.kaggle/kaggle.json`:
```bash
mkdir -p ~/.kaggle
chmod 600 ~/.kaggle/kaggle.json
```

Download **IDRiD** (external validation cohort, ~516 images) and **EAM** (internal train/val/test):
```bash
uv run python scripts/download_data.py --dataset all --data-dir data
```

---

## 3. Two-Minute Pipeline Sanity Check

Run a 2-epoch smoke test on 2,000 stratified images to verify GPU throughput and checkpoint saving before committing to a full run:
```bash
uv run python -m scripts.train_swin \
  --eam-dir data/eam \
  --output-dir models/swinv2_dr_smoke \
  --max-train-samples 2000 \
  --epochs 2 \
  --batch-size 64 \
  --grad-accum 4
```

---

## 4. MVP Training (`microsoft/swinv2-tiny-patch4-window8-256`)

Matches the PLOS One paper's hyperparameters (`AdamW`, `lr=4e-4`, cosine schedule, `10%` warmup, `weight_decay=0.05`, `grad_clip=1.0`, effective batch size `256`, `bf16`):

**Option A — Fast Stratified MVP (~15–20 min on RTX 4090):**
```bash
uv run python -m scripts.train_swin \
  --eam-dir data/eam \
  --output-dir models/swinv2_dr \
  --max-train-samples 30000 \
  --epochs 15 \
  --patience 5 \
  --batch-size 64 \
  --grad-accum 4 \
  --lr 4e-4
```

**Option B — Full EAM Training (~45–60 min on RTX 4090):**
```bash
uv run python -m scripts.train_swin \
  --eam-dir data/eam \
  --output-dir models/swinv2_dr \
  --max-train-samples 0 \
  --epochs 25 \
  --patience 6 \
  --batch-size 64 \
  --grad-accum 4 \
  --lr 4e-4
```
*(Optional: test `--class-weights sqrt --augment light` in a separate `--output-dir models/swinv2_dr_weighted` to compare Severe NPDR recall — `val/recall_3_severe_npdr` in W&B.)*

Add `--wandb-log-model` to upload the best checkpoint (~110 MB) as a versioned W&B model artifact
(aliases `best`, `epoch-N`); the evaluation run then records it as its input for lineage.

---

## 5. Calibration, External Validation & Hardware Profiling

Fits Temperature Scaling on EAM `val`, evaluates on EAM `test` (internal) and IDRiD (external), runs blank/noise sanity checks, profiles RTX 4090 latency/VRAM, and exports PNG plots + `eval_summary.json`:

```bash
uv run python -m scripts.evaluate_model \
  --model-dir models/swinv2_dr \
  --eam-dir data/eam \
  --idrid-dir data/idrid
```

Every cohort metric (accuracy, macro F1/AUROC, kappa, QWK, referable-DR sensitivity/specificity/AUROC,
post-calibration ECE) gets a **95% percentile-bootstrap confidence interval** (2,000 resamples of
images, seed 42; ~15 s for the 14k-image EAM test split). They are printed per cohort and stored under
`cohorts.<cohort>.confidence_intervals` in `eval_summary.json`. Tune with `--n-bootstrap`
(`0` disables), `--ci-level` and `--bootstrap-seed`. Resampling is per image because EAM has no
patient IDs, so both eyes of one patient can fall in the same resample and the intervals are
slightly too narrow. Resamples where a metric is undefined (e.g. no referable case drawn) are
skipped; `n_valid` records how many were used.

---

### What gets logged to W&B

Each checkpoint dir is one W&B **group** (default: the `--output-dir` name, e.g. `swinv2_dr`)
holding a `train` run and an `evaluate` run. `models/<dir>/wandb_run.json` links them.

| Run | Key / panel | Purpose |
| --- | --- | --- |
| train | config: all CLI args, device/GPU, AMP dtype, train/val class counts, class-weight values, param count, effective batch, warmup/total steps | Reproducibility |
| train | `train/loss`, `train/lr`, `train/grad_norm`, `train/grad_clipped` (every `--log-every` optimizer steps) | Optimisation health / LR schedule |
| train | `epoch/train_loss`, `epoch/train_acc`, `epoch/generalization_gap_loss`, `epoch/time_sec`, `epoch/train_images_per_sec`, `epoch/peak_gpu_mem_gb` | Over-fitting, throughput, VRAM |
| train | `val/loss`, `val/acc`, `val/macro_f1`, `val/qwk`, `val/macro_auroc`, `val/referable_{sensitivity,specificity,auroc}` | Model selection (best = max `val/qwk`) |
| train | `val/recall_<k>_<grade>`, `val/f1_<k>_<grade>`, `val/per_class_table`, `val/confusion_matrix` (each epoch) | Minority-grade (Mild/Severe NPDR) behaviour |
| train | summary `best/*`, `epochs_completed`, `early_stopped`, `total_train_time_min` | Run comparison table |
| evaluate | `eval/calibration/{temperature,nll_before,nll_after,ece_before,ece_after}` | Temperature scaling on EAM val |
| evaluate | `eval/{eam_test,idrid_external}/{accuracy,macro_f1,macro_auroc,cohen_kappa,qwk,referable_dr_*,ece_before,ece_after,n_samples}` | Internal vs external validation |
| evaluate | `eval/<cohort>/<metric>_ci_{low,high}`, `eval/<cohort>/{ci_level,n_bootstrap}` | Bootstrap confidence intervals |
| evaluate | `eval/<cohort>/{confusion_matrix,reliability_diagram}` images, `per_class_table`, `confusion_matrix_table`, `top_failure_modes` tables | Error analysis |
| evaluate | `eval/sanity/{blank_black,gaussian_noise}/*`, `eval/hardware/{p50_ms,p95_ms,mean_ms,peak_vram_mb,param_count}` | OOD sanity checks, latency profile |
| evaluate | artifact `eval-<run id>` (eval_summary.json, calibration.json, PNGs) | Audit trail |

---

## 5b. Loss Comparison on Un-augmented EAM (`--eam-images original`)

The Kaggle EAM release ships pre-made augmented copies (~55% extra images). They over-represent
the grades that were augmented and can leak copies of val/test images into train. This
experiment drops them from **every** split, applies the same random augmentation to every grade
on the fly (`--augment light`: horizontal flip + rotation up to 15 degrees), and compares three
losses on the real imbalance (expected ~72k train images, Severe NPDR ~876, about 63:1).

**Step 1 — check the file names (1 min, no GPU).** The data card does not document how the copies
are named, so the default pattern (tokens like `aug`, `flip`, `rot90`, `rotated`, `mirror`) is a
guess. Confirm it before training:
```bash
uv run python -m scripts.audit_eam_files --eam-dir data/eam --out reports/eam_audit.json
```
It prints per-class counts kept/dropped per split and the most common file-name shapes (digits
shown as `#`). Expect train to keep about 72k. If the copies use another naming scheme (e.g.
`#_left_#.jpeg`), re-run with `--augmented-pattern '<regex>'` until the counts look right, and pass
the same `--augmented-pattern` to the training commands below. Training also stops with an error
if the filter removes nothing from a split, so a wrong pattern cannot pass silently.

**Step 2 — train three runs** (same seed, data and schedule; only the loss changes):
```bash
COMMON="--eam-dir data/eam --eam-images original --augment light --epochs 25 --patience 6 \
  --batch-size 64 --grad-accum 4 --lr 4e-4 --wandb-tags loss-comparison original-only"

# A. paper baseline: unweighted cross-entropy
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights none \
  --output-dir models/orig_ce
# B. recommended: sqrt class-weighted cross-entropy
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights sqrt \
  --output-dir models/orig_sqrt_ce
# C. sqrt-weighted focal loss (gamma 2)
uv run python -m scripts.train_swin $COMMON --loss focal --focal-gamma 2 --class-weights sqrt \
  --output-dir models/orig_sqrt_focal
```
The filter result (kept/dropped per class) is printed at start and saved in
`training_config.json` under `eam_filter`; the class weights are saved as `class_weights_values`.

**Step 3 — evaluate each on un-augmented EAM test + IDRiD.** `evaluate_model` reads
`eam_images` from `training_config.json`, so val (temperature fitting) and test are filtered the
same way automatically:
```bash
for m in orig_ce orig_sqrt_ce orig_sqrt_focal; do
  uv run python -m scripts.evaluate_model --model-dir models/$m --eam-dir data/eam --idrid-dir data/idrid
done
```
For weighted runs it first subtracts `log(w)` from the logits (undoing the prior shift the weights
add) and only then fits the temperature; the bias is stored as `logit_bias` in
`calibration.json`, and the demo app must add it to the logits before dividing by T. Each cohort
also gets an `as_trained` block (weights kept) so you can see the decision shift the weighting
causes, for example Severe NPDR recall. Use `--undo-class-weights off` to skip the undo.

**Step 4 — one table and one figure:**
```bash
uv run python -m scripts.compare_runs \
  --run "CE=models/orig_ce" --run "sqrt CE=models/orig_sqrt_ce" \
  --run "sqrt focal=models/orig_sqrt_focal" --out reports/loss_comparison
```
Writes `reports/loss_comparison.md` and `.png`: QWK, referable-DR sensitivity/specificity and ECE
with 95% bootstrap CIs per cohort, plus recall per grade.

---

## 6. Copy Trained Checkpoint Back to MacBook Pro M5

Copy the entire `models/swinv2_dr/` directory (~110 MB) to `/Users/raluca/develop/retina_DR/models/swinv2_dr/` on your MacBook Pro (via `scp`, `rsync`, or USB):

```bash
# Example from MacBook Pro:
scp -r <wsl-user>@<windows-ip>:~/retina_DR/models/swinv2_dr /Users/raluca/develop/retina_DR/models/
```

Once `models/swinv2_dr/` is on your MacBook Pro, `src/inference.py` and `app.py` automatically switch from `demo_fallback` to **calibrated SwinV2-tiny MPS inference** and populate the **Validation & Audit Dashboard** tab with your real metrics and plots.
