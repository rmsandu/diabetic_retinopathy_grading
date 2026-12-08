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

### Clean, patient-grouped split (frozen)

The provided EAM folders contain offline-augmented copies and patient leakage
(see `docs/clean_split_plan.md`). The clean split and the synthetic ID registry are committed in
`data/splits/` and are frozen; check that your local images match them:
```bash
uv run python -m scripts.build_clean_split --verify
```
This re-fingerprints the canonical images (~1 min with a GPU, cached in `data/cache/`), rebuilds the registry
and split, and fails if anything differs. A new split needs `--version v2`; v1 is never overwritten.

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

### Clean-split loss comparison (options A/B/C of `docs/clean_split_plan.md`)

All three train on the full clean train split (70,968 images) with on-the-fly augmentation for every grade:
```bash
COMMON="--split-manifest data/splits/eam_clean_v1.csv.gz --augment light --epochs 15 --patience 5 \
  --batch-size 64 --grad-accum 4 --lr 4e-4 --wandb-tags clean-v1 loss-comparison"
# A: unweighted cross-entropy (paper baseline)
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights none \
  --output-dir models/clean_v1_A_ce --wandb-run-name clean-A-ce
# B: cross-entropy with sqrt inverse-frequency class weights
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights sqrt \
  --output-dir models/clean_v1_B_ce_sqrt --wandb-run-name clean-B-ce-sqrt
# C: focal loss, gamma 2, alpha = sqrt class weights
uv run python -m scripts.train_swin $COMMON --loss focal --focal-gamma 2 --class-weights sqrt \
  --output-dir models/clean_v1_C_focal_sqrt --wandb-run-name clean-C-focal-sqrt
```
Higher resolution (run A at 512 px; same recipe, only the input size changes). SwinV2's relative position
bias accepts any multiple of 32; the size is saved with the checkpoint's processor, so evaluation needs no flag.
Batch 32 × 8 keeps the effective batch at 256 (peak 17.7 GB on the RTX 4090, ~11 min/epoch):
```bash
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights none --image-size 512 \
  --batch-size 32 --grad-accum 8 --output-dir models/clean_v1_A_ce_512 --wandb-run-name clean-A-ce-512
```
30 epochs at 512 px, early stopping off (results_summary §8, step 3; ~5.5 h). Later flags override `$COMMON`:
```bash
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights none --image-size 512 \
  --batch-size 32 --grad-accum 8 --epochs 30 --patience 0 --wandb-tags clean-v1 resolution epochs \
  --output-dir models/clean_v1_A_ce_512_e30 --wandb-run-name clean-A-ce-512-e30
```
`val/loss` stays plain cross-entropy in all three; the optimised loss is `*/train_objective`.
`val/balanced_acc` and `val/kappa` (unweighted) are logged for comparison with the paper.

Evaluate each run on the clean test split (temperature fitted on the clean val split). With
`--split-manifest` the bootstrap resamples patient groups (4,660 in test) instead of images:
```bash
uv run python -m scripts.evaluate_model --model-dir models/clean_v1_A_ce \
  --split-manifest data/splits/eam_clean_v1.csv.gz
```

### Resuming an interrupted run

After every epoch, training writes `resume_state.pt` to `--output-dir` (~330 MB: weights, AdamW moments, the
learning-rate schedule position, best-QWK/early-stopping counters, history, random-number state and the W&B run
id). It is replaced atomically each epoch and deleted when the run finishes. If the run is interrupted (WSL
shutdown, sleep, crash), rerun **the same command** with `--resume`:
```bash
uv run python -m scripts.train_swin $COMMON --loss ce --class-weights none --image-size 512 \
  --batch-size 32 --grad-accum 8 --output-dir models/clean_v1_A_ce_512 --wandb-run-name clean-A-ce-512 --resume
```
- The run continues at the epoch after the last completed one; the partial epoch is lost (≤ 11 min at 512 px).
- The data order and augmentations of the remaining epochs match an uninterrupted run (the random state is
  restored at the epoch boundary); results agree up to GPU kernel non-determinism.
- Arguments that define the training trajectory (backbone, epochs, batch size, grad-accum, lr, weight decay,
  warmup, loss, class weights, augmentation, split, image size, seed, …) must match the saved run, or resuming
  is refused with the differences listed. `--num-workers`, `--patience` and W&B flags may change.
- The W&B run continues under the same id; its summary records `resumed_at_epochs`.
- `training_history.json` is now written after every epoch, so an interrupted run keeps its history.
- Runs started before this feature (e.g. the first `clean_v1_A_ce_512` run) have no state file and cannot be
  resumed.

The WSL VM stops when Windows restarts (e.g. for updates) or when `wsl --shutdown` runs; for multi-hour runs,
pause Windows updates and keep the machine from hibernating.

---

### Paper sanity checks (Isztl et al. 2026, SwinV2-tiny 69.6%)

Three checks, one change at a time. The closer the setup is to the paper's, the closer the number
should land to 69.6% (the paper's "accuracy" is balanced accuracy on its validation set).
Run them in order; each takes the output of the one before.

**1. Same data (seconds, no GPU).** Does the local EAM copy have the paper's 143,669 files and the
same per-split, per-grade counts as our earlier runs (EAM v2)?
```bash
uv run python -m scripts.check_eam_version --eam-dir data/eam
# -> reports/eam_version_check.json; exit code 1 if any check fails
```
It also confirms that the paper's "Severe NPDR 8.22%" is the PDR share of the provided train folder
(9,475 / 115,241). Stop here if a count differs: the scores below are not comparable then.

**2. Same recipe (~4.5-5 min/epoch on the 4090, so ~75 min for 15 epochs, ~8 h for 100).**
`--recipe paper` sets the paper's values as defaults: provided train/val folders, the full train
folder (115,241 files incl. augmented copies, not the 30k subset), unweighted CE, no augmentation,
AdamW 4e-4, wd 0.05, cosine with 10% warmup over **100** epochs, clip 1.0, effective batch 256,
no early stopping, checkpoint = best val balanced accuracy. `--stop-after-epochs 15` stops after
15 epochs but keeps the 100-epoch LR schedule, so those 15 epochs get exactly the paper's
learning rates (warm-up alone lasts 10 epochs).
```bash
uv run python -m scripts.train_swin --recipe paper --stop-after-epochs 15 \
  --output-dir models/paper_match_e15 \
  --wandb-run-name paper-match-e15 --wandb-tags paper-match
```
Any flag given explicitly still wins and is printed and logged as a deviation from the paper.
At the end it writes `paper_match_summary.json` and prints the best val balanced accuracy under
both selection rules (best epoch by balanced accuracy, and by standard accuracy) with the gap to
69.61%. Within about 2 points = our pipeline matches the paper's. Both numbers are optimistic,
because the epoch is chosen on the same validation set, as in the paper.
For the full schedule drop `--stop-after-epochs 15` (~8 h, overnight). This is the run that
reproduces the paper exactly (all 100 epochs, nothing changed from `--recipe paper`):
```bash
uv run python -m scripts.train_swin --recipe paper \
  --output-dir models/paper_recipe_e100 \
  --wandb-run-name paper-recipe-e100 --wandb-tags paper-match
# after an interruption: same command + --resume
```
The run prints `Recipe: paper (Isztl et al. 2026), no deviations.` at start-up. The paper's
"resize, center crop" is the SwinV2 processor's resize to 256x256; EAM images are already square,
so a center crop would remove nothing. A run stopped with `--stop-after-epochs` keeps its
`resume_state.pt`, so it can be extended to the full schedule with `--resume --stop-after-epochs 0`
(the selection metric must stay the same; it is checked on resume).

Every epoch also logs `val/orig_balanced_acc` and `val/orig_qwk`: the same metrics on the 9,237
original photos of the val folder only, so the shortcut gap is visible as a curve in W&B.

**3. Shortcut test (~1-2 min).** Score the same checkpoint on augmented copies vs original photos,
per grade and per augmentation suffix, on the provided val and test folders:
```bash
uv run python -m scripts.shortcut_test --model-dir models/paper_match_e15
# re-analyse without the GPU: add --from-cache (uses models/paper_match_e15/shortcut_logits.npz)
```
Writes `shortcut_test.json` and `shortcut_test.png` (recall per grade, originals vs copies). If
balanced accuracy drops sharply from all files to originals only, the paper's number is helped by
the augmented copies (grade 0 is never augmented, so "looks augmented" alone means "not grade 0").
Original vs augmented is read from the file name (`-600` = original, `-600-FA`, `-600-HBF`, ... =
copy), the scheme checked on all 143,669 files when the clean split was built.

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
| train | `train/objective`, `epoch/train_objective`, `val/train_objective` (only with `--class-weights`): the weighted loss being optimised. `train/loss`, `epoch/train_loss` and `val/loss` are always **unweighted** cross-entropy, so they compare across weighting options | Loss comparability |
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

## 6. Copy Trained Checkpoint Back to MacBook Pro M5

Copy the entire `models/swinv2_dr/` directory (~110 MB) to `/Users/raluca/develop/retina_DR/models/swinv2_dr/` on your MacBook Pro (via `scp`, `rsync`, or USB):

```bash
# Example from MacBook Pro:
scp -r <wsl-user>@<windows-ip>:~/retina_DR/models/swinv2_dr /Users/raluca/develop/retina_DR/models/
```

Once `models/swinv2_dr/` is on your MacBook Pro, `src/inference.py` and `app.py` automatically switch from `demo_fallback` to **calibrated SwinV2-tiny MPS inference** and populate the **Validation & Audit Dashboard** tab with your real metrics and plots.
