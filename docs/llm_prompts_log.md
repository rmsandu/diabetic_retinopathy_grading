# LLM Prompt History & Decision Log

> **Purpose (Ground Rule #3):** Track prompts used during development of the Retinal Image Review Tool, along with what was **adopted**, **modified**, or **discarded** and why.

## Logging Convention

Each entry records:
- **Entry ID** (`001`, `002`, ...) and **Timestamp** (ISO-8601 local time)
- **Phase** (e.g., `Planning`, `Setup`, `Training`, `Evaluation`, `UI`, `Testing`)
- **Tool / Model**
- **Prompt** (exact or faithfully summarized user/assistant prompt)
- **Adopted**: What was accepted as proposed
- **Modified**: What was changed or adapted and why
- **Discarded**: What was rejected or deferred and why

You can append new entries using:
```bash
python3 scripts/log_prompt.py \
  --phase "PhaseName" \
  --tool "Antigravity" \
  --prompt "..." \
  --adopted "..." \
  --modified "..." \
  --discarded "..."
```

---

## Entries

### Entry 001 — 2026-12-05T13:26:29+01:00
- **Phase:** Planning
- **Tool / Model:** Antigravity
- **Prompt:** `/plan how to best implement the given task for the MLE engineering job with the given time and available resources. weigh pros & cons. start with MVP. then plan for the WOW demo if there is time. read the paper and the task in the folder. keep in mind the specs of my macbook pro : MacBook Pro with an Apple M5 (10 CPU and 10 GPU cores) and 16 GB of memory shared between CPU and GPU, running macOS 26.6, with 174 GB of free disk. i also have an nvidia 4090 RTC with 25 GB VRAM`
- **Adopted:**
  - Two-machine split: fine-tuning, calibration, and validation on RTX 4090 (WSL/PyTorch); offline-capable Streamlit + SQLite + MPS inference demo on M5 MacBook Pro.
  - Phased MVP -> WOW Demo roadmap: `SwinV2-tiny` (27.6M) fine-tuned on EAM and externally validated/demoed on IDRiD (516 images) with Temperature Scaling and Blind-First review UI.
  - WOW extensions targeted directly at the PLOS One paper's Limitations section (Grad-CAM, `RETFound-DINOv2-CFP` side-by-side + hardware profiling, red-free/CLAHE view, image quality + agreement dashboard).
- **Modified:**
  - Confirmed RTX 4090 is on a separate Windows+WSL machine, so training/evaluation scripts will be standalone (`scripts/train.py`, `scripts/evaluate.py`) with checkpoint export back to the MacBook Pro.
- **Discarded:**
  - Using unverified community Hugging Face DR checkpoints as the primary model (kept only as a fallback if training/data download were blocked).

### Entry 002 — 2026-12-05T13:51:12+01:00
- **Phase:** Setup
- **Tool / Model:** Antigravity
- **Prompt:** `first Initialize repo with uv (Python 3.12) and pyproject.toml. Create docs/llm_prompts_log.md to track prompts used and what we adopted, modified, or discarded (required by Ground Rules). and setup prompt history trackig.`
- **Adopted:**
  - Git repository initialization with `.gitignore` excluding `.venv/`, datasets, checkpoints, and SQLite `.db` files.
  - `uv` project configuration pinned to Python `3.12` (`.python-version`, `pyproject.toml`) with optional dependency groups (`explain`, `train`, `dev`).
  - `docs/llm_prompts_log.md`, `scripts/log_prompt.py` CLI helper, and `AGENTS.md` workspace rule for automatic prompt logging.
- **Modified:**
  - Deferred `uv sync` of heavy ML packages until the next step per user instruction to pause after initial setup.
- **Discarded:**
  - None.

### Entry 003 — 2026-12-05T14:05:46+01:00
- **Phase:** Phase 1 - Parallel Tracks
- **Tool / Model:** Antigravity
- **Prompt:** `plan phase 1: parallel tracks (fine-tuning Swin on RTX 4090 vs Streamlit clinical review app on M5 MacBook Pro) with separate git branches`
- **Adopted:** Shared artifact contract (src/constants.py, src/calibration.py) on main; disjoint branches gpu-swin-training and streamlit-clinical-review; HuggingFace AutoImageProcessor + calibration.json drop-in contract
- **Modified:** Added explicit demo_fallback mode in DRModelService so Mac UI is testable before 4090 weights arrive without silent fake confidence
- **Discarded:** Modifying pyproject.toml separately per branch (finalized requests dependency on main first to prevent merge conflicts)

### Entry 004 — 2026-12-05T14:59:04+01:00
- **Phase:** Model Validation Planning
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `do we know how good are these random fine-tuned models from the internet or on which data they have been trained and validated? if i fine-tune my own swin model on which dataset should I fine-tune it? how can I verify myself?`
- **Adopted:** Fine-tune SwinV2-tiny (microsoft/swinv2-tiny-patch4-window8-256) on the paper's EAM dataset (EyePACS+APTOS+Messidor, 143,669 images, ICDR 0-4) with the paper's recipe; keep IDRiD Disease Grading (516 images, not in EAM) as a fully external test set; report held-out EAM test metrics separately from validation; verification = quadratic weighted kappa, macro F1/AUROC, confusion matrix, referable-DR (grade>=2) sensitivity/specificity with bootstrap 95% CIs, calibration (ECE + reliability plot, temperature scaling fitted on EAM val only), per-source-dataset breakdown, near-duplicate check (perceptual hash) between EAM and IDRiD, Grad-CAM spot checks, sanity check vs paper's 69.61% SwinV2-tiny DR accuracy.
- **Modified:** Corrected earlier assistant advice that proposed the community ClementP/FundusDRGrading-swinv2_base checkpoint as a no-fine-tune starting point: it was trained on IDRiD (so cannot be externally validated on IDRiD), its model card gives self-reported kappa with unstated splits and no documented preprocessing or class mapping. Also flagged that the paper selects the best epoch on the same validation set it reports (optimistic) and splits EAM per image, not per patient.
- **Discarded:** Using ClementP (or other unverified Hugging Face DR checkpoints) as the primary model; kept at most as an optional baseline evaluated only on data it never saw. Messidor-2 as an external test set, because it is already inside EAM.

### Entry 005 — 2026-12-05T15:03:43+01:00
- **Phase:** Model Validation Planning
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `why not IDRiD (Zenodo) + EAM (Kaggle) dataset for training?`
- **Adopted:** Primary model: train on EAM only, keep all 516 IDRiD Disease Grading images as an untouched external test set (and as the demo set, so the UI never shows predictions on training images). Optional ablation: second model fine-tuned on EAM + IDRiD official training split (413), both models compared on the IDRiD official test split (103), to quantify the benefit of local/target-domain data.
- **Modified:** Suggested combined training only as a clearly separated experiment, using IDRiD's official train/test split, instead of pooling all IDRiD images into training.
- **Discarded:** Pooling all of IDRiD into training: adds <0.4% more images, removes the only external validation cohort (the paper's own stated limitation), and would make the IDRiD-based demo show inflated predictions on images the model has already seen.

### Entry 006 — 2026-12-05T15:04:56+01:00
- **Phase:** Model Validation Planning
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `what is the difference between messidor2 and messidor?`
- **Adopted:** Treat both Messidor and Messidor-2 as unusable for external validation of an EAM-trained model: Messidor-2 is in EAM and contains 1,058 of the original Messidor images.
- **Modified:** Flagged as an open check: confirm which Messidor version EAM uses and that IDRiD has no overlap (perceptual-hash check).
- **Discarded:** Original Messidor as a test set (0-3 non-ICDR scale and overlaps Messidor-2).

### Entry 007 — 2026-12-05T15:15:42+01:00
- **Phase:** Model Validation Planning
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `elaborate on: the paper uses Messidor-2 for its DME task together with IDRiD. So what datasets/data and split has the paper used to fine-tune SwinV2 for DR?`
- **Adopted:** Reproduce the paper's DR setup: EAM only (143,669 images, ICDR 0-4), stratified 80/10/10 (~114.9k/14.4k/14.4k), microsoft/swinv2-tiny-patch4-window8-256, AdamW lr 4e-4, cosine + 10% warmup, wd 0.05, clip 1.0, eff. batch 256, bf16, seed 42, resize+center crop+normalize, unweighted CE. Benchmark target: val acc 69.61%, macro AUROC 0.9202, macro F1 0.7020. Additionally report the untouched 10% EAM test split, which the paper does not report.
- **Modified:** Clarified that IDRiD (Zenodo) and Messidor-2 (Kaggle) were used by the paper only for the separate 3-class DME task, not for DR; so IDRiD DR grades are unseen by the paper's DR pipeline and valid for external testing.
- **Discarded:** None.

### Entry 008 — 2026-12-05T15:31:36+01:00
- **Phase:** Data Verification
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `check if the download script downloads the right data`
- **Adopted:** Verified scripts/download_idrid.py: Zenodo record 17219542 (the paper's IDRiD source, CC BY 4.0) -> 'B. Disease Grading.zip'; local zip MD5 matches Zenodo (b9239a4b956021a1cf0225522f11f58f); 413 train + 103 test images, labels match official IDRiD grade distribution; parser yields 516 records with 0 split/path mismatches; SQLite has 516 images.
- **Modified:** Proposed (not applied) fixes: verify MD5 after download; detect split from the IDRiD folder name relative to the dataset root instead of the absolute path (a parent dir containing 'test' would mislabel every image); drop the cross-split fallback lookup; assert expected counts 413/103.
- **Discarded:** None.

### Entry 009 — 2026-12-05T16:51:38+01:00
- **Phase:** Data Verification
- **Tool / Model:** Claude Code (Remote Control)
- **Prompt:** `implement 2 and 3 and commit (2: verify the Zenodo MD5 after download; 3: assert official IDRiD counts 413 train / 103 test)`
- **Adopted:** Added file_md5/verify_md5 (checks against the md5 Zenodo publishes in the record API; fails before extraction on mismatch or missing checksum) and validate_idrid_counts (fails unless exactly 413 train / 103 test) to both IDRiD downloaders: scripts/download_data.py (gpu-swin-training) and scripts/download_idrid.py (streamlit-clinical-review). Unit tests for both checks plus a mocked corrupt-download test. Verified the real local zip passes (md5 b9239a4b956021a1cf0225522f11f58f) and 516 records validate.
- **Modified:** Count check also runs on the cached 'already present' path, not only after a fresh download.
- **Discarded:** Fix 1 (path-based train/test detection) not requested; left for later. Did not reformat unrelated pre-existing long lines.

### Entry 010 — 2026-12-05T15:39:03+01:00
- **Phase:** Phase 1 - GPU Track (Experiment Tracking)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `setup weigjts and biases for experiment tracking. check if all the necesseary metrics are logged into w&b`
- **Adopted:** New src/tracking.py (optional W&B helpers, no-op when wandb missing or --wandb-mode disabled); wandb>=0.18 added to the train extra. train_swin.py logs full config (args, device, class counts, class weights, param counts, schedule), step-level train/loss, lr, grad_norm, clip rate; epoch-level train acc/loss, generalization gap, throughput, peak VRAM; val loss/acc/macro-F1/QWK/macro-AUROC/referable sens/spec/AUROC, per-class recall/F1 + per-class table + confusion matrix every epoch; best/* summary; optional --wandb-log-model checkpoint artifact. evaluate_model.py logs a separate 'evaluate' run in the same group with calibration (T, NLL/ECE before/after), per-cohort metrics for EAM test and IDRiD external, confusion/reliability plots, per-class/confusion/failure-mode tables, sanity checks, hardware profile and an eval artifact. Added IDRiD reliability diagram. Verified end-to-end on a synthetic dataset against a separate dr-grading-smoke W&B project via the public API.
- **Modified:** First design resumed the finished training run from evaluation; dropped because resuming overwrote the run's job_type/tags (train/smoke-test lost). Eval now uses its own run grouped with training (group = checkpoint dir name), linked via wandb_run.json (train_run_id) and run.use_artifact(model) for lineage. Guide commands switched to 'python -m scripts.<name>' because 'python scripts/<name>.py' raised ModuleNotFoundError: scripts (pre-existing bug).
- **Discarded:** HF Trainer WandbCallback / accelerate trackers (training loop is custom PyTorch, would need a rewrite). Uploading checkpoints by default (opt-in via --wandb-log-model to avoid ~110 MB uploads per run). Logging per-image predictions tables (heavy, deferred to the Streamlit audit dashboard).
- **Notes:** W&B summary for new/resumed runs on the hosted backend appeared in the API only minutes after the run finished. Verified via the server-side wandb-summary.json file, so it is ingestion lag, not lost data.

### Entry 011 — 2026-12-05T16:05:05+01:00
- **Phase:** Phase 1 - GPU Track (Environment)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `setup venv`
- **Adopted:** Installed uv 0.13.13 (official installer, ~/.local/bin). Created project .venv with uv sync --extra train --extra dev --extra explain (137 packages, generated uv.lock). Put the uv cache on C: (UV_CACHE_DIR=/mnt/c/Users/Raluca/.cache/uv, UV_LINK_MODE=copy) because the WSL root disk has ~13 GB free. Verified: torch 2.14.1+cu126, CUDA on RTX 4090, bf16 matmul, wandb auth, 6/6 tests, 1-epoch SwinV2 smoke train via uv run python -m scripts.train_swin.
- **Modified:** First sync resolved torch 2.15.0+cu132 from PyPI, which crashed (munmap_chunk(): invalid pointer) on torch.cuda.is_available() under WSL with driver 610.88. Pinned torch/torchvision to the PyTorch cu126 index for sys_platform == 'linux' only via [tool.uv.sources], so macOS/MPS keeps PyPI wheels. Updated the GPU guide setup section accordingly.
- **Discarded:** Placing .venv on the WSL-native filesystem for faster imports (only ~13 GB free; torch env is ~7 GB). Reusing the base conda env (torch 2.7) instead of a reproducible uv-locked venv. Upgrading the NVIDIA driver to support cu132 (outside project scope).

### Entry 012 — 2026-12-05T18:51:01+01:00
- **Phase:** Model Validation (Uncertainty of Metrics)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `add bootstrap confience intervals and unit tests`
- **Adopted:** New src/metrics.py: confusion-matrix/rank-based scalar_metrics (accuracy, macro F1, macro OvR AUROC, Cohen kappa, QWK, referable-DR sens/spec/AUROC, ECE) and bootstrap_ci (percentile bootstrap, 2000 image-level resamples, seed 42, 95%). evaluate_model.py computes point estimates through scalar_metrics, attaches cohorts.<cohort>.confidence_intervals (low/high/n_valid per metric) to eval_summary.json, prints 'value [low, high]' per cohort, logs eval/<cohort>/<metric>_ci_{low,high} to W&B; flags --n-bootstrap (0 disables), --ci-level, --bootstrap-seed. tests/test_metrics.py (18 tests): every metric equals sklearn, CIs bracket the point estimate, seed reproducibility, accuracy CI ~ binomial normal approximation, CIs narrow with n, undefined resamples skipped, bad args rejected, cohort output JSON-serializable. Verified on the smoke checkpoint: EAM test (n=14,201) bootstrap takes ~15 s.
- **Modified:** Reimplemented the metrics with numpy (bincount confusion matrix, Mann-Whitney AUROC) instead of calling sklearn per resample, to keep 2000 resamples of 14k images fast; equality with sklearn enforced in tests. Undefined referable sensitivity/specificity now return NaN instead of 0 (the previous max(denominator,1) silently reported 0 and would bias bootstrap intervals). CI on ECE is post-calibration only.
- **Discarded:** Patient-level (cluster) bootstrap: EAM has no patient IDs; limitation documented (intervals slightly optimistic). Stratified bootstrap and BCa intervals: kept the standard percentile method for simplicity and interpretability. CIs on per-epoch validation metrics during training: not needed for model selection and would slow every epoch.

### Entry 013 — 2026-12-05T20:50:35+01:00
- **Phase:** Training
- **Tool / Model:** Claude Code (cloud thread, Claude Opus 5.5)
- **Prompt:** `Train only on the un-augmented EAM images (about 72,000 in train). Apply random augmentation during training to every grade equally (--augment light). Report EAM scores on un-augmented test images alongside IDRiD. With the duplicates removed the real imbalance is about 63:1 (only 876 Severe in train), so compare sqrt weights or focal loss. Needs a small filter option in the data loading code.`
- **Adopted:** --eam-images original filter (src/eam_filter.py, src/eam_data.py) applied to train, val and test; scripts/audit_eam_files.py to check file-name patterns before training; --loss focal --focal-gamma (weights act as alpha); evaluate_model inherits the filter from training_config.json, subtracts log(w) before temperature scaling (logit_bias in calibration.json) and also reports an as-trained view; scripts/compare_runs.py table + CI figure; guide section 5b with the three runs (CE, sqrt CE, sqrt focal).
- **Modified:** Augmented-copy naming is not documented on the Kaggle data card and could not be checked from the cloud (no Kaggle access), so detection is a configurable regex with a loud failure if it matches nothing, instead of a hard-coded rule.
- **Discarded:** Perceptual-hash grouping of copies (slow on ~140k images; only needed if names carry no marker). Label smoothing and CORN/ordinal losses deferred (see LOSS_STRATEGY.md).
