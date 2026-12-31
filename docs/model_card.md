# Model card: `clean_v1_A_ce_512` (SwinV2-tiny, DR grading, 512 px)

*Prepared 8 Dec 2026 for the MLE case-study presentation, updated 9 Dec. Sources are repository files (run outputs under `models/`) unless a link is given. **Measured** = read from logs or run by us; **estimated** = computed from list prices or assumptions, stated next to each number.*

## 1. Summary

| | |
|---|---|
| Task | 5-grade diabetic retinopathy severity on colour fundus photos (ICDR 0 No DR, 1 Mild NPDR, 2 Moderate NPDR, 3 Severe NPDR, 4 Proliferative DR; [Wilkinson 2003](https://doi.org/10.1016/S0161-6420(03)00475-5)) |
| Architecture | SwinV2-tiny ([Liu et al., CVPR 2022](https://arxiv.org/abs/2111.09883)), depths 2-2-6-2, heads 3-6-12-24, embed dim 96, window 8, linear head with 5 outputs |
| Parameters | 27,581,999 (110 MB fp32 safetensors) |
| Compute | 47.4 GFLOPs per 512×512 image (11.9 GFLOPs at 256×256), counted with `torch.utils.flop_counter` |
| Intended use | Research and teaching prototype: a second opinion shown to a physician **after** their own grade, in a blind-first review tool |
| Not intended for | Diagnosis or referral without a physician; non-fundus, very dark, black or noisy photos (refused by the quality gate); populations and cameras not validated here |
| Status | Not a medical device. One training seed. Not prospectively validated. |

## 2. Where the model comes from

- **Base checkpoint:** [`microsoft/swinv2-tiny-patch4-window8-256`](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256) on Hugging Face, ImageNet-1k pre-trained by Microsoft, Apache-2.0 licence. This is the SwinV2-tiny backbone evaluated in the benchmark the case is based on ([Isztl, Spitznagel, Somfai, Santos, PLOS One 2026](https://doi.org/10.1371/journal.pone.0356202)), where it reached 69.61% DR accuracy on EAM, close to RETFound-DINOv2-CFP (71.15%) at about one-eleventh of the parameters.
- **Why not a ready-made DR checkpoint:** the benchmark releases backbones without a DR head. Community DR checkpoints we found document no split, preprocessing or label order, and the most prominent one was trained on IDRiD, our external test set (decision log entries 001 and 004).
- **Fine-tuned by us** on the EAM dataset, with the benchmark's recipe as the starting point (section 4).

## 3. Data

| Role | Dataset | Size | Notes |
|---|---|---|---|
| Train / val / test | EAM: EyePACS + APTOS + Messidor ([Kaggle, ascanipek](https://www.kaggle.com/datasets/ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy)) | 143,669 files → 88,710 unique original photos | Clean split v1 (`data/splits/eam_clean_v1.csv.gz`): train 70,968 / val 8,871 / test 8,871 |
| External test and demo set | IDRiD Disease Grading ([Porwal et al. 2018](https://doi.org/10.3390/data3030025); [Zenodo 17219542](https://zenodo.org/records/17219542), CC BY 4.0) | 516 labelled entries (510 unique photos) | Never used for training, calibration or model selection; MD5 and 413/103 counts verified on download |

**Clean split, and why.** The public EAM files include offline-augmented copies (36% of files), whose augmentation style differs by grade and folder, and both eyes of many EyePACS patients across folders. We kept one original photo per source image, linked near-duplicates with a vessel-pattern descriptor (cosine ≥ 0.7, checked by eye), grouped by EyePACS patient (synthetic one-photo patients for APTOS), and split 80/10/10 with `StratifiedGroupKFold` (seed 42). Result: 47,211 patients, 0 patients or duplicate groups spanning splits, frozen ID registry with SHA-256 checksums. No IDRiD photo matched EAM (best similarity 0.644).

**Grade mix (original photos).** About 75% No DR and 1.2–1.4% Severe NPDR (about 63:1). IDRiD is far richer in disease: 168 / 25 / 168 / 93 / 62 across grades 0–4.

## 4. Fine-tuning recipe

| Setting | Value | Same as benchmark? |
|---|---|---|
| Optimiser | AdamW, lr 4e-4, weight decay 0.05, grad-norm clip 1.0 | yes |
| Schedule | cosine with 10% linear warm-up, stretched over the planned epochs | yes |
| Batch | 32 × 8 gradient accumulation = effective 256 | yes (effective) |
| Precision | bf16 autocast on CUDA | yes |
| Loss | unweighted cross-entropy | yes |
| Input | resize to 512×512 (bicubic), ImageNet mean/std | not stated in the benchmark (it lists "resize, center crop, normalization"; the checkpoint is pre-trained at 256 px). We ran 256 px (runs A/B/C) and 512 px |
| Augmentation | light, on the fly: flips, rotation ±15°, mild colour jitter | **no** (benchmark: minimal, resize/crop/normalise only) |
| Data | clean split v1, original photos only | **no** (benchmark: provided folders) |
| Epochs | 15 planned, early-stopping patience 5, select best validation QWK | **no** (benchmark: 100, best val accuracy) |
| Seed | 42 | yes |

The benchmark recipe itself was also re-run unchanged (100 epochs, all 115,241 training files): best validation balanced accuracy 70.9% vs 69.6% published, which confirms the pipeline matches before any change was made.

Calibration: temperature scaling fitted on the clean validation split only, **T = 1.048** (`calibration.json`).

## 5. Training run and duration (measured)

- Hardware: one NVIDIA RTX 4090 (24 GB) under WSL2, PyTorch 2.14.1+cu126, 12 data-loader workers.
- Run: `clean-A-ce-512`, W&B id `zi4vcm59` (project `dr-grading-swinv2`).
- 654 s per epoch (2,218 steps of 32 images, plus validation). The machine restarted 36% into epoch 14, so training ran 13.4 epochs ≈ **2.4 GPU-hours**. The selected checkpoint is **epoch 11** (validation QWK 0.821), reached after ≈ 2.0 h. Later epochs 12–13 did not improve validation QWK. Resume support was added afterwards (`src/resume.py`).
- Training compute ≈ 3 × 47.4 GFLOPs × 70,968 images × 13.4 epochs ≈ **1.35 × 10¹⁷ FLOPs** (estimate, ignores validation passes).
- All runs of the project: **17.6 GPU-hours** of training (sum of `epoch_sec` in each `training_history.json`; per-run breakdown in `training_hours.json`). Rented at Oct 2026 list prices this would cost about USD 8 (median USD 0.48/h) to USD 16 (USD 0.89/h) ([amcompute.com](https://www.amcompute.com/gpu-cloud-prices/rtx-4090); estimate). GPU energy ≈ 8 kWh at 450 W board power (estimate).

## 6. Results (measured, scored once after selection)

| Cohort | n | QWK [95% CI] | Referable DR (grade ≥ 2) sens / spec | Referable AUROC | Accuracy | Balanced acc. | ECE after T |
|---|---|---|---|---|---|---|---|
| EAM clean test | 8,871 (4,660 patient groups) | 0.808 [0.791, 0.825] | 0.813 / 0.961 | 0.956 | 0.879 | 0.562 | 0.013 |
| IDRiD external | 516 | 0.815 [0.780, 0.845] | 0.898 / 0.943 | 0.977 | 0.626 | 0.543 | 0.161 |

CIs: percentile bootstrap, 2,000 resamples, patient groups on EAM and images on IDRiD.

Per-grade recall on IDRiD: No DR 0.77, Mild 0.52, Moderate 0.80, Severe 0.22, PDR 0.40. On EAM test: 0.97, 0.11, 0.76, 0.35, 0.62. Severe NPDR and PDR are often graded one step too low, which still counts as referable but understates urgency.

**Why this model was selected** (pre-registered rule: best clean-validation QWK; paired bootstrap for changes): 512 px beat 256 px (+0.024 QWK on EAM test, +0.036 on IDRiD, CIs exclude 0); 30 epochs did not beat 15 on validation (−0.002) and lowered IDRiD referable sensitivity (0.90 → 0.79). Sqrt-weighted CE (run B) is the documented alternative when rare-grade recall matters more than specificity.

## 7. Latency and serving cost

| Setting | p50 per image | Status |
|---|---|---|
| RTX 4090, 512 px | 10.8 ms (218 MB VRAM) | measured in `evaluate_model.py` |
| Cloud CPU (Xeon), 512 px, 1 / 2 / 4 threads | 431 / 268 / 150 ms | measured 8 Dec 2026, forward pass only, fp32, batch 1 |
| Cloud CPU, 256 px, 1 / 2 / 4 threads | 123 / 78 / 48 ms | measured, same setup |
| End to end in the test container (decode, quality gate, model), 2 CPUs | 0.5–0.7 s | measured 7 Dec (decision log entry 032) |
| MacBook Pro M5 (CPU and MPS) | to be measured | run `bench_latency.py` |

Serving footprint: ≈ 7 s container start-up, ≈ 0.8 GB RAM at peak for normal uploads. Cloud cost for the demo set-up (Cloud Run 2 vCPU / 2 GiB scaling to zero, Cloud SQL db-f1-micro, private bucket): about **USD 10 per month**, almost all of it the always-on database; scoring costs about USD 0.05 per 1,000 images beyond a free tier of roughly 90,000 images per month ([Cloud Run pricing](https://cloud.google.com/run/pricing), [Cloud SQL pricing](https://cloud.google.com/sql/pricing); list prices for the default region, read 8 Dec 2026; Zurich is a Tier-2 region with somewhat higher prices; estimate).

## 8. Safety around the model

- **Quality gate first** (`src/quality_gate.py`): black and very noisy photos are refused as ungradable; blur, noise, darkness and over-exposure produce a warning. Reason: without it, random noise is graded "No DR" at 98% confidence, and blur or noise pushes real photos towards confident "No DR".
- **Uncertainty flag:** top probability < 0.65 or margin to the second grade < 0.15.
- **Blind-first:** the AI grade is revealed only after the physician saves their own grade; every grade, override and comment is stored with user and timestamp.

## 9. Known limitations

- Over-confident on IDRiD (ECE 0.16) although well calibrated on EAM (0.013): a new camera or population needs local recalibration.
- Mild NPDR is hard at this resolution (EAM recall 0.11); Severe NPDR recall is low on both cohorts.
- One seed per configuration; differences under about one QWK point are not claimed.
- EAM labels come from single graders per dataset; 284 near-identical photo pairs carry different grades (label-noise estimate). IDRiD contains 6 byte-identical file pairs, 3 with different grades.
- Patient ID and age in the demo table are synthetic and flagged; the eye is read from the optic-disc position.
- Grad-CAM and occlusion heatmaps are implemented (`docs/explainability.md`) but not yet run on these weights or validated against lesion masks, so they are not shown.

## 10. Reproduce

```bash
uv run python -m scripts.train_swin --split-manifest data/splits/eam_clean_v1.csv.gz --augment light \
  --epochs 15 --patience 5 --lr 4e-4 --loss ce --class-weights none --image-size 512 \
  --batch-size 32 --grad-accum 8 --output-dir models/clean_v1_A_ce_512 --wandb-run-name clean-A-ce-512
uv run python -m scripts.evaluate_model --model-dir models/clean_v1_A_ce_512 --split-manifest data/splits/eam_clean_v1.csv.gz
```
Peak VRAM during training: 17.7 GB on the RTX 4090 (`docs/gpu_training_guide.md`).

Exact arguments: `models/clean_v1_A_ce_512/training_config.json`. Full history of decisions and LLM prompts: `docs/llm_prompts_log.md`.
