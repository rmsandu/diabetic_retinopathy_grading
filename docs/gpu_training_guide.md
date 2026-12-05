# RTX 4090 (WSL) Training & Validation Guide

Run this guide on your **Windows + WSL2 (Ubuntu) NVIDIA RTX 4090 (24/25 GB VRAM)** machine on the `gpu-swin-training` branch.

---

## 1. Environment Setup (WSL2)

```bash
git clone <YOUR_REPO_URL> retina_DR
cd retina_DR
git checkout gpu-swin-training

# Install uv if not present, then sync Python 3.12 + training extras
uv sync --extra train --extra dev
```

Verify CUDA & `bf16` support:
```bash
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"
```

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
uv run python scripts/train_swin.py \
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
uv run python scripts/train_swin.py \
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
uv run python scripts/train_swin.py \
  --eam-dir data/eam \
  --output-dir models/swinv2_dr \
  --max-train-samples 0 \
  --epochs 25 \
  --patience 6 \
  --batch-size 64 \
  --grad-accum 4 \
  --lr 4e-4
```
*(Optional: test `--class-weights sqrt --augment light` in a separate `--output-dir models/swinv2_dr_weighted` to compare Severe NPDR recall.)*

---

## 5. Calibration, External Validation & Hardware Profiling

Fits Temperature Scaling on EAM `val`, evaluates on EAM `test` (internal) and IDRiD (external), runs blank/noise sanity checks, profiles RTX 4090 latency/VRAM, and exports PNG plots + `eval_summary.json`:

```bash
uv run python scripts/evaluate_model.py \
  --model-dir models/swinv2_dr \
  --eam-dir data/eam \
  --idrid-dir data/idrid
```

---

## 6. Copy Trained Checkpoint Back to MacBook Pro M5

Copy the entire `models/swinv2_dr/` directory (~110 MB) to `/Users/raluca/develop/retina_DR/models/swinv2_dr/` on your MacBook Pro (via `scp`, `rsync`, or USB):

```bash
# Example from MacBook Pro:
scp -r <wsl-user>@<windows-ip>:~/retina_DR/models/swinv2_dr /Users/raluca/develop/retina_DR/models/
```

Once `models/swinv2_dr/` is on your MacBook Pro, `src/inference.py` and `app.py` automatically switch from `demo_fallback` to **calibrated SwinV2-tiny MPS inference** and populate the **Validation & Audit Dashboard** tab with your real metrics and plots.
