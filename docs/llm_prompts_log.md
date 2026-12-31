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

### Entry 013 — 2026-12-05T19:39:09+01:00
- **Phase:** Phase 1 - GPU Track (Loss Comparison)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `what weighted options should I implement and why? the paper mentions focal loss. what is the class distribution? -> let's do just run 1 and 2 (unweighted CE vs sqrt-weighted CE). double check the QWK is implemented`
- **Adopted:** Class distribution analysed: EAM train files 47.9/16.0/21.0/6.9/8.2% (7:1) but EAM is offline-augmented (suffixes -FA/-HB/-HFF/...); unique source images are 75.9/4.8/15.8/1.2/2.4% (63:1), Severe NPDR = 876 unique train images x ~9 copies. Recommended sqrt inverse-frequency weights (grade3/grade0 = 2.6x) over balanced (7x) to avoid over-fitting the few unique minority images. Two runs launched (30k stratified subsample, 15 epochs, patience 5, paper recipe): models/swinv2_dr_ce (unweighted CE) and models/swinv2_dr_ce_sqrt (sqrt weights). QWK verified: matches an independent textbook (Kaggle) implementation and sklearn to 1e-16 on 500 random cohorts, gives 1 / -1 / ~0 for perfect / reversed / random, penalises 0->4 more than 0->1; ImageFolder maps folder '0'..'4' to index 0..4 in all splits. Hardening: train-time QWK now passes labels=0..4 to sklearn (without it, a grade absent from both labels and predictions collapses the grade spacing); check_grade_folders guard in train/eval. val/loss and train/loss are now always unweighted CE (comparable across runs); the weighted objective is logged separately as */train_objective with exact sum(w*l)/sum(w) averaging (LossTracker). 5 new tests (32 total).
- **Modified:** Validation loss previously used the training criterion, so a weighted run would have reported a different quantity than the unweighted run; split into plain CE + weighted objective. Logged train loss averaged weighted batch means by batch size (slightly wrong with class weights); replaced by exact running sums.
- **Discarded:** Focal loss (gamma=2, with/without sqrt alpha) and balanced weights deferred by the user (only runs 1 and 2). WeightedRandomSampler skipped (dataset already oversampled offline). Effective-number weighting (Cui et al. 2019) deferred.
- **Notes:** Leakage found in the EAM split: ~7% of val/test images share a source image with train (APTOS '-GF' variants), and ~76% of EyePACS test images have the fellow eye in train. Same split as the paper, so the paper comparison holds, but EAM test metrics are optimistic vs IDRiD; to be reported in the write-up.

### Entry 014 — 2026-12-05T20:25:24+01:00
- **Phase:** Phase 1 - GPU Track (Loss Comparison Results)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `(results of run 1 unweighted CE vs run 2 sqrt-weighted CE; evaluation of the selected model)`
- **Adopted:** Selected unweighted CE (models/swinv2_dr_ce, best epoch 13): val QWK 0.847 vs 0.840 for sqrt (paired bootstrap diff -0.007 [-0.012, -0.001]); sqrt only raised Moderate recall and referable sensitivity (+1.2 pt) while lowering Severe (-5.9 pt) and PDR (-3.3 pt) recall. Both runs memorise the 30k subset (train CE 0.01, val CE minimum at epoch 4, then rising to 1.6); T=4.17 needed (val ECE 0.177 -> 0.015). Evaluated: EAM test QWK 0.832 [0.825, 0.839], acc 0.703; IDRiD QWK 0.765 [0.720, 0.803], referable sens 0.855 / spec 0.933. Fixed evaluate_model crash at exit (exit 132, Tcl_AsyncDelete): matplotlib forced to Agg because WSLg sets DISPLAY.
- **Modified:** Investigated why EAM test Moderate NPDR recall (0.28) was half the val value (0.60): EAM's offline augmentation types differ by grade and by split (train grade 2 = '-ALL', test grade 2 = '-HBF', a type that occurs in train only for grade 3). The model predicts augmented test grade-2 images as 1/3/4 (recall 0.04) while their originals reach 0.52. Augmentation artefacts are a label shortcut: on un-augmented images grade-1 recall is 0.14 (val) / 0.17 (test) vs 0.83 on augmented copies. On original images only, val and test agree (QWK 0.731 vs 0.729 [0.711, 0.745]); the weighting difference disappears (0.731 vs 0.725).
- **Discarded:** Did not evaluate run 2 on test (selection on val only). Class weights judged ineffective in this regime: both runs reach ~0 training loss, where importance weights have little effect on the converged solution (Byrd & Lipton 2019).
- **Notes:** Implication: EAM metrics on mixed augmented/original images (and the paper's numbers on the same split) are inflated/distorted by shortcut learning. Proposed next step: train and evaluate on original images only (true imbalance 63:1, where class weights/focal loss matter) with uniform on-the-fly augmentation.

### Entry 015 — 2026-12-05T20:47:00+01:00
- **Phase:** Model Validation (Paper Comparison)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `how many images are in the dataset? side-by-side comparison of unweighted scores vs the paper; double check metric definitions; other discrepancies; per-eye split not possible without metadata; should augmentation be split per train/test; how did the paper split; why train on 30k instead of 143k`
- **Adopted:** Counts: 143,669 files (train 115,241 / val 14,227 / test 14,201) = paper's number, of which 92,351 un-augmented and ~88,763 unique source images (APTOS Gaussian-filtered 'GF' variants merged); 51,318 offline-augmented copies. Paper-comparable val metrics (SwinV2-tiny, unweighted, epoch 13): macro F1 0.7085 vs paper 0.7020, macro AUROC 0.9230 vs 0.9202, balanced accuracy 0.6943 vs paper 'top-1 accuracy' 69.61%; standard accuracy 0.7870; unweighted Cohen kappa 0.683 (paper gives kappa only as efficiency bars); QWK 0.847 (not in paper). Flagged: paper's accuracy is most likely macro-averaged (balanced) accuracy (its Methods list accuracy among 'macro-averaged metrics', and only balanced accuracy reconciles its accuracy with its F1/AUROC); paper kappa is unweighted Cohen (1960), not QWK; paper reports best-of-100-epochs validation accuracy on the selection set, no test set. Discrepancies: 'Severe NPDR 8.22%' is actually the Proliferative DR share of the provided train folder (Severe NPDR = 6.9%), suggesting the paper used the dataset's provided folders; those folders are not class-stratified (grade 1 16.0% train vs 12.9% val); 36% of the 143,669 images are augmented copies with class- and split-specific augmentation types; 1,226 source images span splits; 14,229 of 43,550 EyePACS patients have eyes in different splits.
- **Modified:** Corrected the user's assumption that per-eye/patient grouping is impossible: EyePACS filenames (88% of files) encode patient id + eye ('11182_left'), so EyePACS can be grouped by patient; only APTOS (and any Messidor images) lack patient ids. Clarified that the runs used a 30,000-image stratified subsample (guide Option A, ~20 min/run), not 33k.
- **Discarded:** Did not re-run with balanced accuracy as the selection metric or with 100 epochs; proposed instead a clean re-split (un-augmented only, grouped by source image and EyePACS patient, stratified 80/10/10) with on-the-fly augmentation, pending user approval.
- **Notes:** Paper PDF read from the user's Desktop (PLoS One 21(8): e0356202, Aug 2026).

### Entry 016 — 2026-12-05T21:04:42+01:00
- **Phase:** Documentation + Data Pipeline Planning
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `summarize the results of the training, the conversation, the comparison with the paper in an .md file, with metric definitions and file/split numbers. second: why would you use 30k images without mentioning it - create a plan for a pre-processing for a clean split`
- **Adopted:** docs/results_summary.md: dataset counts (all files and originals per split/grade, composition, leakage), metric definitions (accuracy, balanced accuracy, recall, macro F1, macro AUROC, Cohen kappa, QWK, referable sens/spec/AUROC, CE/NLL, ECE, temperature scaling, bootstrap and paired-bootstrap CIs), chronological work log, run setup vs paper, learning curves, run comparison, held-out results (EAM test all/originals, IDRiD), shortcut analysis, paper side-by-side, metric-definition check and discrepancies. docs/clean_split_plan.md: filename parsing -> canonical un-augmented image per source photo (88,710) -> pHash/MD5 duplicate detection incl. IDRiD -> groups (EyePACS patient, APTOS photo) -> StratifiedGroupKFold 80/10/10 (dry run: 70,967/8,871/8,872, 0 groups spanning splits) -> versioned manifest + --split-manifest loaders -> full-data training with on-the-fly augmentation -> tests and evaluation protocol.
- **Modified:** Acknowledged that the 30k-file subsample (guide Option A) was a deviation from the paper (26% of training files, 15 vs 100 epochs) that should have been flagged when launching; recorded as an explicit deviation in the summary and removed from the plan (full clean train split).
- **Discarded:** Implementation of the clean split deferred until the plan is approved (open decision: 80/10/10 vs 70/15/15).

### Entry 017 — 2026-12-05T21:36:59+01:00
- **Phase:** Data Pipeline Planning (Clean Split)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `for clean_split_plan.md create synthetic IDs for APTOS data. keep the patient and image IDs consistent and frozen once defined. let's do 80/10/10. add a third training option with focal loss for extreme class imbalance`
- **Adopted:** Plan Step 3: synthetic IDs for every source photo (EAM-I-000001.., 88,763 incl. excluded) and patient (EAM-P-000001.., 47,211 = 43,550 EyePACS patients + 3,661 APTOS synthetic one-patient-per-photo); assigned once from a deterministic sort, then frozen in a committed append-only registry (data/splits/eam_id_registry.csv) with source_key, eye, grade, canonical file, pixel MD5, status, added_in; rules: never renumber/reuse, exclusion as status, integrity check on grade/MD5 change, pinned SHA-256, versioned immutable split files referencing only synthetic IDs. Split decided 80/10/10 (StratifiedGroupKFold, seed 42; ~105 Severe NPDR in val/test, reported with CIs, IDRiD as second check). Step 8: three loss options on the full clean train split - A unweighted CE, B sqrt-weighted CE (clean-train weights 0.24/0.96/0.53/1.92/1.36), C focal loss gamma=2 with alpha = sqrt weights; selection on clean-val QWK, paired bootstrap comparison, then all three evaluated once on clean test and IDRiD; patient-level bootstrap for test CIs.
- **Modified:** Duplicate links are recorded between image IDs and merged only into group_id, so patient IDs stay frozen. Focal alpha uses sqrt rather than balanced weights (64x) to avoid over-correcting when combined with gamma.
- **Discarded:** Hash-derived IDs (stable without a registry but opaque to audit and tied to source names); 70/15/15 split; gamma sweep kept optional.

### Entry 018 — 2026-12-05T22:03:09+01:00
- **Phase:** Data Pipeline (Clean Split Build)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `commit the docs and the pending fixes. then start building the split and id registry and commit again. after start the training options`
- **Adopted:** Built and committed split v1 (060587e): src/clean_split.py + scripts/build_clean_split.py; frozen registry data/splits/eam_id_registry.csv.gz (88,763 image IDs EAM-I-*, 47,211 patient IDs EAM-P-*; 53 augmented-only photos kept as excluded), split eam_clean_v1.csv.gz (train 70,968 / val 8,871 / test 8,871; grades 53718/3406/11300/845/1699 in train), eam_duplicates.csv, summary JSON, SHA256SUMS. Duplicates: pixel MD5 (106 exact APTOS pairs, 4 groups with conflicting grades) + high-pass vessel-pattern descriptor, cosine similarity on GPU; links merged into group_id (46,716 groups, largest 67 images). 0 IDRiD duplicates (best similarity 0.644, visually a different eye). Verified: 0 patients/groups/duplicate pairs span splits; --verify rebuild is byte-identical; build refuses to overwrite v1. 27 tests (parser, canonical choice, frozen/append-only IDs, integrity errors, grouping, split determinism and balance, deterministic gzip, descriptor, end-to-end load, committed-file checksums).
- **Modified:** pHash (Hamming <= 6) replaced by the vessel descriptor: fundus images collide at low frequency (3M candidate pairs). Link threshold set to 0.7 instead of the 0.6 used for exploration, after visual inspection per similarity band: at 0.6 shared camera artefacts (dust, flare) chained unrelated photos into a 468-image group; at 0.7 re-shots of the same eye still link (largest group 67). IDRiD exclusion uses the stricter 0.9. .gitignore changed to data/* + !data/splits/ so only the frozen split files are committed.
- **Discarded:** Threshold 0.8/0.9 (would leave same-eye re-shots in different splits); relabelling grade-conflicting duplicates (kept as-is, listed in eam_duplicates.csv as label-noise report).
- **Notes:** 284 linked pairs carry different grades, an estimate of label noise among near-identical photos.

### Entry 019 — 2026-12-05T22:03:09+01:00
- **Phase:** Phase 1 - GPU Track (Clean-Split Loss Options)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `(same prompt) ... after start the training options`
- **Adopted:** Committed 58ec93a and fc0316a: src/losses.py FocalLoss(gamma, alpha) averaged like weighted CE, sum(a_y*FL)/sum(a_y), float32 log-softmax (gamma=0 reduces exactly to CE / weighted CE); train_swin --loss {ce,focal}, --focal-gamma, --split-manifest (checksums verified, manifest hash logged to W&B); LossTracker logs the exact objective for weighted and focal losses while val/loss stays plain CE; validation logs balanced accuracy and unweighted kappa (the paper's metrics); --augment light = flip + rotation 15 + mild colour jitter for every grade. Evaluation: balanced accuracy in scalar_metrics with CI; bootstrap_ci(groups=) cluster bootstrap over patient groups; evaluate_model --split-manifest (calibrate on clean val, test on clean test with 4,660 groups). Launched sequentially on the full clean train split (15 epochs, patience 5, eff. batch 256, lr 4e-4): A clean-A-ce, B clean-B-ce-sqrt, C clean-C-focal-sqrt (gamma 2, alpha sqrt weights).
- **Modified:** Bootstrap CIs on the clean test split resample patient groups instead of images, so both eyes of a patient are not counted as independent evidence. Throughput checked before launch (6 vs 12 workers similar, ~7 it/s, ~3 min/epoch).
- **Discarded:** Gamma sweep and balanced (64x) alpha for focal loss; WeightedRandomSampler; 100 epochs as in the paper (15 epochs with early stopping, documented as a deviation).
- **Notes:** 1-epoch focal smoke run needed T=0.30 (underconfident, as expected from focal loss), so calibration matters more for run C.

### Entry 020 — 2026-12-06T00:07:46+01:00
- **Phase:** Phase 1 - GPU Track (Clean-Split Results)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `(results of clean-split runs A unweighted CE, B sqrt-weighted CE, C focal gamma=2 alpha=sqrt; evaluation on clean test and IDRiD)`
- **Adopted:** All three completed 15 epochs (best epochs 13/13/12). Selected A by the pre-registered rule (best val QWK 0.797; B 0.792, C 0.783; C-A -0.015 [-0.028,-0.002] with paired patient-group bootstrap). Clean test (4,660 groups): QWK 0.785/0.783/0.782, balanced acc 0.538/0.570/0.571, kappa 0.631/0.601/0.599, referable sens 0.751/0.765/0.763, spec 0.972/0.966/0.965; B and C +3.3 balanced-accuracy points (Severe NPDR recall 0.32 -> 0.43/0.47) and -3 kappa points vs A, QWK unchanged. IDRiD: QWK 0.778/0.781/0.795; referable sens/spec A 0.910/0.907, B 0.929/0.777, C 0.768/0.985. Added scripts/compare_runs.py (paired group bootstrap, logits cached) and docs/results_summary.md section 9.
- **Modified:** Reported the result against the leaky-split model: balanced accuracy 0.694 -> 0.54 on clean val (paper 69.6% inflated by shortcut/leakage); EAM test and IDRiD now agree (0.785 vs 0.778); IDRiD improved vs the leaky-split model (QWK 0.765 -> 0.778, referable sens 0.855 -> 0.910). Recorded B as the alternative if minority recall is the goal instead of overriding the selection rule after seeing test results.
- **Discarded:** Picking a model on test or IDRiD numbers; focal loss as default (no gain over sqrt CE on EAM, worst calibration T=0.46, shifts IDRiD Moderate to Mild costing 14 points referable sensitivity).
- **Notes:** One seed per configuration; A/B differences are within 1 QWK point.

### Entry 021 — 2026-12-06T00:20:53+01:00
- **Phase:** Model Validation (Decision Rules) + Planning
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `what is the next best course of action? train on 100 epochs unweighted with on-the-fly augmentation? -> document what you said above. then start 1 (decision-rule tuning), summarize results and commit. last start 2, training at 512 px and add the --image-size flag`
- **Adopted:** Documented the plan in results_summary section 8: (1) post-hoc decision rules on run A, (2) run A at 512 px, (3) 30 epochs without early stopping before any 100-epoch run. Implemented src/decision.py (logit adjustment, per-grade offsets by coordinate ascent, ordinal thresholds on the expected grade, grade-only metrics) + scripts/tune_decision.py + 4 tests; fitted on clean val only, scored once on test (patient-group bootstrap) and IDRiD. Results (section 10): no free lunch - every rule trades kappa/accuracy for rare-grade recall; kappa-kept offsets put A within CI of B (kappa +0.010 [-0.004,+0.023], balanced acc -0.016 [-0.038,+0.004]); ordinal max-QWK thresholds raise QWK +0.024 test / +0.043 IDRiD but cost 9 kappa points and 5 accuracy points; argmax is already kappa-optimal; Mild NPDR recall maxes out at 0.48 with No-DR recall 0.81. Plain argmax kept as default.
- **Modified:** Recommended against the user's proposal of 100 epochs as the next step: val CE minimum at epoch 9 and flat QWK over epochs 12-15; the cosine schedule scales with run length, so with patience 5 a 100-epoch run would stop at a high learning rate. Proposed resolution first (Mild NPDR lesions are a few pixels at 256 px), then a 30-epoch no-early-stopping test.
- **Discarded:** Reporting the QWK-optimised thresholds as the headline (QWK gain comes from pushing predictions to middle grades); logit adjustment tau=1 as default (No-DR recall 0.75); 100-epoch run for now.

### Entry 022 — 2026-12-06T14:09:30+01:00
- **Phase:** Phase 1 - GPU Track (512 px Results + Resumable Training)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `what are the results from yesterdays runs, which one is the best? did all the training finish? -> can you not restart from epoch 11 checkpoint the training? -> yes go ahead and implement 1 (evaluate the 512 px epoch-11 checkpoint) and 2 (resume support)`
- **Adopted:** Found clean-A-ce-512 stopped 36% into epoch 14/15 (no error; machine restarted), best checkpoint epoch 11 (val QWK 0.821). Evaluated it as is: clean test QWK 0.808 [0.791,0.825] vs A 256 px 0.785; paired (compare_runs, patient groups) QWK +0.024 [+0.011,+0.036], kappa +0.039, balanced acc +0.024 [+0.004,+0.045], macro F1 +0.024, referable sens +0.062 (0.751 -> 0.813) at spec 0.972 -> 0.961; IDRiD QWK 0.778 -> 0.815 (+0.036 [+0.004,+0.074]), referable spec 0.907 -> 0.943; T 1.05, ECE 0.013. Gain is Moderate NPDR recall 0.68 -> 0.76; Mild NPDR unchanged (0.10 -> 0.11). Selected A 512 px by the pre-registered val-QWK rule (reported next to the 256 px baseline). Added src/resume.py + train_swin --resume: per-epoch resume_state.pt (weights, AdamW, scheduler, counters, history, Python/NumPy/torch/CUDA RNG, W&B run id), atomic write, deleted on completion, refuses resume if trajectory-defining args differ; W&B resumes the same run id; training_history.json written every epoch. 3 tests (resumed == uninterrupted bitwise on CPU incl. dropout and shuffle) + real-script smoke test (killed after epoch 1, resumed; epoch 2/3 losses identical to the uninterrupted run). results_summary section 11, GPU guide resume section.
- **Modified:** User asked to restart from the epoch-11 checkpoint; explained it held weights only (no optimizer/schedule/RNG), so a restart would be a different run, and recommended evaluating epoch 11 instead (epochs 12-13 had already run from it without improving; LR ~20% of peak). RNG state is captured after validation so the next epoch's DataLoader shuffle and worker augmentation seeds match an uninterrupted run. State saved weights_only-loadable (NumPy RNG keys stored as a tensor).
- **Discarded:** Approximate restart of the 512 px run from epoch 11 with a fresh optimizer (non-reproducible, small expected gain); mid-epoch checkpoints (at most one epoch lost, ~11 min at 512 px); keeping resume_state.pt after completion (~330 MB per run).
- **Notes:** Comparison is conservative for 512 px (11 epochs vs 13). W&B resume path not exercised in the smoke test (run with --wandb-mode disabled).

### Entry 023 — 2026-12-06T14:54:54+01:00
- **Phase:** Planning (30 epochs at 512 px)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `commit the changes, then plan 30 epoch at 512 px (unweighted, that was the plan, confirm?)`
- **Adopted:** Committed 8908102 (resume) and 295dff3 (512 px results). Confirmed step 3 of the plan was run A (unweighted CE) for 30 epochs with early stopping off; moved it from 256 px to 512 px since 512 px is now selected. Plan in results_summary section 8 step 3 and GPU guide command: clean-A-ce-512 recipe + --epochs 30 --patience 0, output models/clean_v1_A_ce_512_e30, ~5.5 h, resumable. Pre-registered decision: paired patient-group bootstrap on clean val; 30 replaces 15 only if the val QWK gain CI excludes 0; test/IDRiD scored once either way; 100 epochs at 512 px (~18 h) out of scope.
- **Modified:** Found and fixed a regression from the resume refactor: the early-stopping check moved out of the no-improvement branch, so --patience 0 would have stopped after the first epoch; --patience 0 now explicitly turns early stopping off (smoke-tested 2 epochs). Corrected the section 11 claim that B's balanced-accuracy edge is gone: true on test (-0.008 [-0.032,+0.013]) but not on val (-0.039 [-0.059,-0.017]).
- **Discarded:** Weighted CE in the 30-epoch run (would confound loss with schedule); re-running the 15-epoch 512 px baseline to completion first (2.7 h; missing epochs at <7% of peak LR).

### Entry 024 — 2026-12-06T14:59:12+01:00
- **Phase:** Phase 1 - GPU Track (30 epochs at 512 px, launch)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `document the results above with the corrections. then start 30 epoch run 512 px training`
- **Adopted:** results_summary: run-status table for all clean-split runs (epochs done, best epoch, val/test/IDRiD QWK, status), headline 9 qualified (B keeps a 3.9-point val balanced-accuracy edge; A 512 px matches it on test), section 9.4 selection marked superseded by section 11. Launched clean-A-ce-512-e30 (A recipe, 512 px, --epochs 30 --patience 0) detached with nohup/setsid, log models/clean_A_ce_512_e30.log.
- **Modified:** Noted that val QWK differs between the training log (bf16 autocast, 0.821) and compare_runs (fp32, 0.819) for the 512 px epoch-11 checkpoint; the doc tables use the fp32 values.
- **Discarded:** None.

### Entry 025 — 2026-12-06T23:25:50+01:00
- **Phase:** Phase 1 - GPU Track (30 epochs at 512 px, results)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `are you done with the training, what are the results?`
- **Adopted:** clean-A-ce-512-e30 finished 30/30 epochs (5.5 h, no interruption); best epoch 24, val QWK 0.816. Evaluated once on test/IDRiD and compared with compare_runs (patient-group paired bootstrap). Pre-registered rule: val QWK 30-15 = -0.002 [-0.014,+0.009] -> 15 epochs stays, A 512 px 15 epochs remains selected. 30 epochs: val CE minimum at epoch 13 then rising to 0.561 (train CE 0.15); val balanced acc +0.041, val kappa -0.020; test QWK 0.812 vs 0.808 (+0.003 n.s.), kappa -0.017, referable sens -0.031; IDRiD QWK 0.815 -> 0.780 (-0.035 [-0.071,-0.003]), referable sens 0.898 -> 0.789; T 1.54. Documented as results_summary section 12, headline 10, run-status table updated.
- **Modified:** Interpreted the extra epochs as an operating-point shift (more Severe/Mild recall, less Moderate recall) plus overfitting that hurts external generalisation, rather than as a gain in balanced accuracy.
- **Discarded:** Selecting the 30-epoch model for its higher balanced accuracy (would override the pre-registered rule after seeing results); a 100-epoch run.

### Entry 026 — 2026-12-06T18:56:40+00:00
- **Phase:** Phase 1 - GPU Track (Paper Sanity Checks)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** ``create a new PR with these sanity checks suggested` (1. same data: 143,669 files and split sizes; 2. same recipe: full provided train folder, 100-epoch schedule stopped early, best epoch by val accuracy, report val balanced accuracy, expect within 1-2 pts of 69.6%; 3. shortcut test: same model on original photos only)`
- **Adopted:** src/paper_check.py (torch-free): PAPER_REFERENCE, PAPER_RECIPE, EAM v2 per-split/per-grade counts (all + originals), count_eam + check_dataset_version, recipe_deviations, paper_match_summary, shortcut_report. scripts/check_eam_version.py (check 1, exit code 1 on mismatch). train_swin: --recipe paper (paper values as argparse defaults, explicit flags win and are logged as deviations), --select-metric {qwk,acc,balanced_acc}, --stop-after-epochs N (LR schedule keeps --epochs), --patience 0 disables early stopping, per-epoch val/orig_* metrics on the original photos of the provided val folder, paper_match_summary.json, history written every epoch. scripts/shortcut_test.py (check 3: all vs originals vs augmented copies, per grade and per suffix, logits cached, PNG). 14 tests in tests/test_paper_check.py; guide section with commands and runtimes.
- **Modified:** Original vs augmented uses parse_eam_filename from src/clean_split.py (the -600[-AUG] scheme checked on all 143,669 files) instead of the regex guess in PR 1 (src/eam_filter.py). Paper recipe saves the checkpoint on val balanced accuracy (the paper metric under our reading) and the summary reports both selection rules (best balanced accuracy, best standard accuracy), since the paper says only "accuracy".
- **Discarded:** Re-splitting EAM 80/10/10 ourselves to mimic the paper: the 8.22% figure says the paper used the provided folders. Running the training here: the cloud container has no GPU/torch; runs go on the 4090.
- **Notes:** Runtime estimate from clean-split runs (~7 it/s at batch 64): ~4.5-5 min/epoch on 115k train + 14k val, ~75 min for 15 epochs, ~8 h for 100.

### Entry 027 — 2026-12-06T23:35:01+01:00
- **Phase:** Phase 1 - GPU Track (Paper Reproduction, 100 epochs)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** ``rebase PR#2 on gpu-swin-training, then train a model to reproduce the paper results with the identical recipe from the paper``
- **Adopted:** Rebased PR 2 (paper sanity checks) onto gpu-swin-training (8908102 resume, 8332547 --image-size). Merged train_swin: --resume coexists with --select-metric/--stop-after-epochs; resume state stores best_score (falls back to best_qwk for older states); select_metric added to the locked resume args. Check 1 passed 12/12 (143,669 files, EAM v2 counts, 8.22% = PDR share of train). Re-read the paper's Methods and confirmed --recipe paper matches: SwinV2-tiny-256 ImageNet weights, AdamW 4e-4, cosine + 10% warmup, wd 0.05, clip 1.0, eff. batch 256, 100 epochs no early stopping, best val accuracy, no augmentation, unweighted CE, bf16, seed 42. Launched paper-recipe-e100 (--recipe paper, no deviations) on the full provided train folder, log models/paper_recipe_e100.log, ~4.7 min/epoch (~8 h).
- **Modified:** Ran all 100 epochs instead of the PR's suggested 15-epoch stop, since the request was the identical recipe. --stop-after-epochs now keeps resume_state.pt so a short run can be extended with --resume; clear only after a full or early-stopped run. Smoke-tested on GPU (512-image subset, 3 epochs: stop after 1, resume to 3, state cleared).
- **Discarded:** Center crop step (EAM images are square; resize-only processor is equivalent). Different micro-batch (paper gives only the effective batch 256; kept 64 x 4).
- **Notes:** Both selection rules (best val balanced accuracy, best val accuracy) are reported in paper_match_summary.json; the epoch is chosen on val, as in the paper, so the number is optimistic.

### Entry 028 — 2026-12-07T11:17:30+01:00
- **Phase:** Phase 1 - GPU Track (Paper Reproduction, results)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `you finished the 100 epocs, analyze the results and draw a comparison`
- **Adopted:** paper-recipe-e100 finished 100/100 epochs (7.0 h). Check 2: best val balanced acc 70.88% (epoch 4, +1.3 pp vs paper 69.61%), 67.86% at the best-standard-accuracy epoch 91 (-1.7 pp); both within +/-2 pp, so the pipeline reproduces the paper. Ran check 3 (shortcut_test) on the epoch-4 checkpoint and, for a like-for-like baseline, on leaky run 1; ran evaluate_model (provided test + IDRiD). Val 0.708 -> originals 0.567, provided test 0.598, test originals 0.560; augmented Moderate test copies recall 0.03. IDRiD QWK 0.716 [0.667,0.756], worst of all models (leaky run 1 0.765, clean A 256 0.778, clean A 512 0.815), Mild recall 0.08, referable spec 0.777. Curve: val CE min epoch 2, 0.57 -> 2.84, train acc 99.97%, val QWK flat ~0.85, orig bal. acc flat ~0.51; only epochs 3/4/6 (warm-up) exceed 69.61%. results_summary section 13 + headline 11 + artefacts.
- **Modified:** Framed the result as reproduction success plus evidence that the paper's 69.6% is a validation artefact (augmented copies + best-of-100-noisy-epochs selection on the reporting set), not a better model. Compared EAM test numbers only within the provided-folder runs; clean-split models are on a different test set, so IDRiD is used as the common cohort.
- **Discarded:** Paired bootstrap vs clean models (compare_runs scores the clean val/test splits, which overlap the provided train folder this model saw; IDRiD CIs already do not overlap with A 512). Changing the selected model: clean A 512 px stays selected.
- **Notes:** Only the epoch-4 checkpoint was saved, so epochs 91/100 have no test/IDRiD numbers. One seed.

### Entry 029 — 2026-12-07T18:25:40+01:00
- **Phase:** Phase 1 - Data Analysis (Distributions & Image Quality)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `create me photos, diagrams, charts that show the data distribution in the EAM for the best model and EAM original vs augmented (incl. number of labels per disease grade); the same demographics for the IDRiD test set; statistics for patient age; how many and which images are unusable in EAM and IDRiD test (black / very noisy)`
- **Adopted:** scripts/image_quality_scan.py (brightness, green contrast, saturation, Laplacian sharpness, Immerkaer noise on all 88,710 clean EAM + 516 IDRiD images, 1 min) and scripts/data_overview.py (14 PNGs, summary.json, flagged_images.csv with best-model probabilities) + docs/data_overview.md. Two-tier flags set by inspecting sorted contact sheets: unusable = black (mean<18 or green std<1.5) or washed out (>=60% saturated); poor = very dark (18-22), partly over-exposed (25-60%), blurry (Laplacian var<16). EAM clean test: 2 unusable, 19 poor (21, 0.24%); all splits 44 unusable; IDRiD 0. Best model (clean_v1_A_ce_512) predicts No DR on all 44 unusable images (median conf 83%, 3 uncertain); 8 of them carry a disease label.
- **Modified:** Age: not charted - EyePACS, APTOS and IDRiD publish no age/sex/ethnicity; replaced by the available fields (source, laterality, patients with one/both eyes, IDRiD DME grade). Corrected the earlier 'black and noisy images' remark: those were the synthetic sanity probes in evaluate_model.py, not dataset images. Grade colours: ordinal one-hue ramp (validated) instead of the app's ICDR colours, whose orange/red pair failed the colour-distinguishability check. Washed-out threshold raised 0.5 -> 0.6 after one 0.55 image showed visible vessels.
- **Discarded:** Noise as a flag: the Immerkaer estimate ranks sharp, textured retinas highest, not noisy images. A learned gradability model (out of scope; heuristics are explainable and the unusable tier was checked image by image). Guessing the meaning of augmentation codes (undocumented).

### Entry 030 — 2026-12-07T18:55:53+01:00
- **Phase:** Phase 1 - Data Analysis (Distributions & Image Quality)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `we use the entire IDRiD of 516 images as test set; I don't need the official IDRiD train/test split, just the total numbers`
- **Adopted:** Verified every evaluation used all 516 IDRiD images (load_idrid_records reads both folders; all eval_summary.json n_samples=516). IDRiD figures and docs/data_overview.md now report only the 516-image external test set: grade counts 168/25/168/93/62, DME 222/51/243, DR x DME cross-tab on 516, quality flags on 516 (0 flagged), lowest-quality gallery drawn from all 516.
- **Modified:** Gallery captions keep an a./b. folder prefix because IDRiD file names repeat across its two folders (IDRiD_001 exists in both, different photos).
- **Discarded:** Per-folder (413/103) IDRiD breakdowns in figures, tables and summary.json.

### Entry 031 — 2026-12-07T19:48:37+01:00
- **Phase:** Phase 1 - Data Analysis (IDRiD metadata)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `create a csv file for the idrid dataset that has image id, patient id, eye (left/right) and age; since IDRiD is missing those values create synthetic values and keep the mapping and script for reproducibility`
- **Adopted:** scripts/build_idrid_metadata.py -> data/splits/idrid/idrid_metadata_synthetic_v1.csv + SHA256SUMS (frozen, refuses overwrite, --verify byte-identical rebuild); tests/test_idrid_metadata.py. image_id IDRID-I-0001..0516 (sorted by folder, name; names repeat across folders), patient_id synthetic one per image, age synthetic Normal(55,10) clipped 25-80 seed 42 independent of grade, source_folder/source_image mapping, dr_grade, dme_risk, explicit patient_id_synthetic/age_synthetic flags.
- **Modified:** Eye is derived from the image instead of synthesised: optic-disc side (image right = right eye) with a macula cross-check; all 516 reviewed on contact sheets, 4 errors (bright exudates taken for the disc) fixed as documented overrides -> 265 left / 251 right. Detector could not be validated on EyePACS labels (62% agreement) because EyePACS mixes inverted and non-inverted photos; IDRiD is one camera, standard orientation.
- **Discarded:** Random left/right assignment (the image already shows the eye). Random pairing of images into two-eye patients (would invent patient structure that a patient-grouped bootstrap would then trust). Age correlated with grade (would plant a fake signal).

### Entry 032 — 2026-12-07T20:15:00+01:00
- **Phase:** Phase 2 - Serving (end-to-end ML workflow)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `i used lovable to create the UI and the supabase and postgreql integration ... advise on next integration steps.. i assume ONNX conversion? GCP Cloud run?` / `let's park Grad-CAM for the moment, the priority is an end-to-end ML workflow ... what would be the best way to store and upload a dataset of images like IDRiD that already has labels?` / `let's go ahead with the implementation`
- **Adopted:** Supabase Storage (images) + Postgres (one row per image, predictions as columns) since Lovable already uses Supabase. scripts/upload_idrid_to_supabase.py (reuses load_idrid_records, 1024-px JPEG copies; after merging entry 031 it takes image_id/patient_id/eye/age from data/splits/idrid/idrid_metadata_synthetic_v1.csv and stops on a missing file or grade mismatch), supabase/schema.sql (fundus_images, reviews, demo RLS), src/inference.py (same preprocessing/temperature/uncertainty as evaluate_model.py, plus the data_overview quality gate -> "ungradable"), api/main.py (FastAPI: /health, /predict upload, /predict/storage with optional write-back, CORS for Lovable domains, optional API key), scripts/score_supabase.py (scores all rows, writes back, prints QWK/sens/spec vs IDRiD as an end-to-end check), Dockerfile (CPU torch, weights baked in, non-root) + .dockerignore/.gcloudignore, docs/serving_guide.md, tests/test_serving.py (tiny random-weights SwinV2 + fake Supabase).
- **Modified:** Coordinator's `split` column replaced by `source_folder` (all 516 IDRiD images are the external test set). Referable flag kept as argmax grade >= 2 (the validated rule) instead of an untuned P(referable) threshold. Dockerfile uses COPY --chown after the test build showed a mode-600 safetensors file is unreadable by the non-root user. Quality check runs on a <=1100-px copy (3 s -> 1 s per 12 MP upload in the test container).
- **Discarded:** ONNX conversion (not needed for CPU latency of a single image; deferred). Supabase Edge Function as the default path (direct browser call is simpler for the demo; documented as optional). My own hash-based synthetic eye/age (replaced by the frozen metadata table from entry 031, so the database and the CSV agree). Grad-CAM in the API (parked by request).
- **Notes:** Not tested against real Supabase/GCP/Lovable or real weights (no access from the cloud container). Measured only in the test container (2 CPUs, random weights): ~7 s startup, ~0.5-0.7 s per 1024-px image, ~620 MB RAM. A random-noise image passes the quality gate.

### Entry 033 — 2026-12-07T20:16:56+01:00
- **Phase:** Phase 2 - Serving (PR 4 review)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `check PR 4, run tests, solve merge conflicts`
- **Adopted:** No merge conflicts: the PR head already contains gpu-swin-training (8d62b40), GitHub reports MERGEABLE/CLEAN. Full suite on the PR branch: 104 passed, 1 failed (test_catalog_joins_metadata_and_files). Fixed the cause in scripts/download_data.py load_idrid_records: the train/test split of an image was read from its absolute path, so any path containing 'test' (pytest tmp dirs always do) put every image in the test split and same-named train/test images overwrote each other. Split now comes from the folders below idrid_root. After the fix: 105 passed.
- **Modified:** Checked the fix on the real data: identical 516 records (ids, paths, grades) as before, so all reported IDRiD metrics are unaffected; the upload catalog joins all 516 metadata rows to the right files.
- **Discarded:** Changing the test to avoid 'test' in the tmp path (would hide the bug).

### Entry 034 — 2026-12-07T20:39:47+01:00
- **Phase:** Phase 2 - Serving (duplicate guard)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `i already manually uploaded a few idrid images. create a check or fix that doesn't allow duplicate uploads (if that is possible)`
- **Adopted:** upload_idrid_to_supabase.py: --check (read-only audit), stop-on-duplicates before any write, --remove-duplicates (storage objects only, each path printed), idempotent re-runs (skip same source_sha256 unless --overwrite). Audit: table rows duplicated by IDRiD file, content hash or storage path; every storage object outside idrid/<image_id>.jpg is downloaded and matched to the IDRiD originals by SHA-256 and the EAM vessel descriptor (cosine >= 0.9; 1024-px copy ~0.99, different IDRiD photos <= 0.48). schema.sql: source_sha256 column + unique indexes (dataset, source_folder, source_image), (source_sha256), (image_path), safe on existing tables. 4 new tests with a fake Supabase (list/remove added); 109 passed. Simulated on the real data: an original uploaded by hand and a resized copy are both identified.
- **Modified:** Found that IDRiD itself has 6 byte-identical file pairs (3 with different grades: a.021 1 vs a.391 2, a.028 4 vs a.327 3, a.118 0 vs b.064 3) plus one re-exposed pair (a.013/a.397, 0.90). The upload keeps the first image_id per photo (510 uploaded) and prints the dropped ones. Documented in data_overview.md: reported IDRiD metrics count 516 entries = 510 photos.
- **Discarded:** Deleting duplicate table rows automatically (row delete cascades to reviews; SQL printed instead). Recomputing IDRiD metrics on the 510 unique photos (a decision for the user).

### Entry 035 — 2026-12-07T23:10:00+01:00
- **Phase:** Phase 2 - Serving (own SQL backend)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `it is stupid for the database to stay inside lovable because it doesn't scale and it's vendor locked. I should be able to directly run from my local (or other local computer, e.g. from the PACS, hospital) the database. I want an SQL database` / `and i still want to be able to run everything locally on my macbook as a fallback` (chose "Postgres + our own FastAPI backend" over self-hosted Supabase and keeping Lovable Cloud)
- **Adopted:** SQLAlchemy models mirroring the Lovable schema (users replace auth.users+profiles+user_roles; cases, grades, grade_modifications, ai_scores, ground_truth); api/data.py (login/register with scrypt + JWT, /workbench in the frontend's WorkbenchData shape, grade save + history, ground truth and scoring admin-only, AI-score blinding server-side, HMAC-signed expiring image links, image upload); api/manage.py; scripts/import_idrid_to_db.py (510 photos + metadata + labels + optional AI scores on originals with agreement print); docker-compose.yml (Postgres 16 + API); /predict accepts Bearer API key and returns a grade alias (the Lovable app's contract). Frontend (retina-review) switched from supabase-js and Lovable Google OAuth to the API with email/password.
- **Modified:** RLS rules re-implemented in API code and tested on SQLite and PostgreSQL 16. First account becomes admin (as in the Lovable app), sign-up closable with ALLOW_SIGNUP=0. SQLite fallback for a Mac without Docker.
- **Discarded:** Self-hosted Supabase (heavier on a 16 GB Mac, still Supabase-shaped). Lovable Cloud edge-function flow (PR 5). Hospital SSO, DICOM import, HTTPS proxy (documented as next steps).
- **Notes:** Tested with random weights and synthetic images only; real weights, IDRiD files and the Mac are untested.

### Entry 036 — 2026-12-07T23:59:00+01:00
- **Phase:** Phase 2 - Serving (cloud link for the doctors)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `how can i share this demo with doctors on the day of the demo?` (chose "Cloud link") / `it's a demo, let's use google authentication` / `we don't really need lovable, don't we ? we just use the UI fronted idea` / `maybe something like this as an inspiration?` (slide: Cloud Build -> Artifact Registry -> Cloud Run -> Firestore / Cloud Storage / Secret Manager / Gemini)
- **Adopted:** One container serves the static React UI at / and the API at /api (frontend built with vite.static.config.ts, SPA mode, via deploy/build_web.sh). Google Identity Services button; the API verifies the ID token (google-auth: signature, expiry, audience, verified email) and issues its own token; ADMIN_EMAILS, optional ALLOWED_EMAILS / ALLOWED_DOMAINS; email + password kept as offline fallback. deploy/gcp_deploy.sh (service account, private bucket mounted into Cloud Run, Cloud SQL Postgres 16, Secret Manager, Artifact Registry, Cloud Build, Cloud Run service + import job), gcp_import.sh, gcp_teardown.sh. docs/cloud_demo_guide.md.
- **Modified:** The slide's Firestore became Cloud SQL (Raluca wants SQL), Gemini became our own model in the container. When ADMIN_EMAILS is set the "first account is admin" rule is off (a stranger signing in first would otherwise get admin). uvicorn runs with proxy headers so signed image links are https behind Cloud Run.
- **Discarded:** Lovable hosting and Lovable Cloud. Custom domain (optional; the run.app URL is HTTPS already). Firebase Hosting / separate frontend hosting (one service is simpler).
- **Notes:** Tested: backend tests incl. mocked Google tokens, one-URL app in headless Chromium (Google button renders, email fallback, workbench, signed images). Not tested: real GCP resources, real Google sign-in, real weights.

### Entry 037 — 2026-12-07T23:57:17+01:00
- **Phase:** Phase 2 - Serving (quality gate)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `Quality checks should come before the model run (e.g. black or noisy image); keep the rules in one module used by the API, the batch scorer and the data overview. Then: be as lenient as possible for the demo, all IDRiD images must load; keep 2 black and 2 extremely noisy unreadable images as examples.`
- **Adopted:** src/quality_gate.py holds the measures (moved from image_quality_scan.py, identical values) and the rules; Predictor.predict_batch gates first and only sends gradable images to the model (ungradable: no grade, no probabilities, reason). Refused: black (unchanged thresholds) and noisy (Immerkaer noise >= 8 at 512 px; real images max 2.8). Everything else, now including washed out, is graded with a warning. data_overview.py and the scorer use the same rules. 4 demo rows (dataset 'quality-example'): 2 real black EyePACS frames from EAM, 2 IDRiD PDR photos + Gaussian noise sigma 150, built deterministically at upload; schema makes eye/age nullable. All 516 IDRiD originals and 1024-px copies pass. Noise experiment (80 IDRiD photos): the model drifts to No DR and gets more confident with noise; from noise ~14 every photo is No DR at 96-98%.
- **Modified:** First plan also rejected non-fundus images by the shape and colour of the field of view (prototyped: ellipse fit of the round field of view separated photos/documents/noise from fundus images); dropped at the user's request for maximum leniency. Washed out moved from unusable to poor (EAM unusable 44 -> 27).
- **Discarded:** Non-fundus shape/colour check (user: as lenient as possible). Storing quality flags per row in Supabase (only quality_tier kept).

### Entry 038 — 2026-12-08T00:14:53+01:00
- **Phase:** Phase 2 - Serving (Cloud SQL + GCS) and noise notes
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `i am going to drop lovable and move to postgres so adjust this accordingly. also take notes of the noise issue being classified as no DR and make extensive notes. (Answers: Google Cloud SQL; images in a GCS bucket; no UI for now.)`
- **Adopted:** src/serving_store.py (Database on psycopg: fetch/upsert/write_prediction with ON CONFLICT and jsonb; ImageStore on google-cloud-storage) replaces supabase_io; db/schema.sql without Supabase RLS/storage policies; scripts/init_db.py; upload_idrid.py and score_db.py (renamed) use DATABASE_URL + GCS_BUCKET; API /predict/storage reads GCS, writes Postgres, 404 for unknown image_id; CORS localhost only; serving guide rewritten for Cloud SQL (Auth Proxy locally, Unix socket on Cloud Run, secret DATABASE_URL), private bucket, private Cloud Run. Tests: in-memory fakes + tests/test_db_postgres.py against real Postgres 16 (Docker). Verified end to end locally with Postgres + fake-gcs-server and the real model; container builds and serves. Noise: scripts/noise_robustness.py on 510 IDRiD photos x 11 sigma levels; docs/noise_failure_mode.md with tables, hypotheses and options.
- **Modified:** Kept the duplicate guard and the quality-gate examples unchanged in behaviour; only the backends changed. Cloud Run deploy changed to --no-allow-unauthenticated since there is no browser UI.
- **Discarded:** A UI (user: none for now). Lowering the noise threshold or adding a noise warning band: listed as options in the notes, not implemented (lenient-gate decision).
- **Superseded (2026-12-08):** this own Postgres + GCS stack was dropped in favour of the workbench backend from PR 6 (entries 035–036); only the noise notes were kept (entry 040).

### Entry 039 — 2026-12-08T00:46:10+01:00
- **Phase:** Phase 2 - Quality gate and robustness
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `yes add warning for photos for noise above and equal with 3. yes run the same test on blur and darkness`
- **Adopted:** New gate rule noisy_warning (tier poor, graded) for 3 <= noise < 8; every poor flag now gets a quality.reason warning text (noise and blur texts say the model tends to grade too low). scripts/corruption_robustness.py replaces noise_robustness.py and runs noise, blur (Gaussian radius 0.5-12 px at 1024) and darkening (x0.8-0.1) on 510 IDRiD photos with the gate off; outputs in reports/robustness/<corruption>/. Findings: blur drifts to confident No DR like noise (sens 0.90 -> 0.71 at sharpness 17, above the blur threshold 16); darkening is robust until near black, where very_dark/black already apply. Notes extended in docs/noise_failure_mode.md section 10.
- **Modified:** Noise results re-run with the new script reproduce the earlier numbers exactly. Warned photos keep their grade and uncertain=false (text warning only).
- **Discarded:** Not changed: blur warning threshold (raising it to 25 would warn 0.8% of real EAM photos) and marking warned photos as uncertain; both listed as options for the user to decide.

### Entry 040 — 2026-12-08T01:02:25+01:00
- **Phase:** Phase 2 - Quality gate on the workbench backend
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `bring this branch onto their setup as recommended keeping the gpu-training setup. all i want from this branch is: the quality gate with the noise warning; storing ungradable results (AI-score grade may be empty); the 4 quality examples in their import; the robustness notes and figures.`
- **Adopted:** Rebuilt branch quality-gate on origin/gpu-swin-training (PR 6 workbench: SQLAlchemy, Google sign-in, web UI, deploy scripts). Ported src/quality_gate.py, gate-first Predictor, src/quality_examples.py + manifest, corruption_robustness.py + reports/robustness + docs/noise_failure_mode.md, data overview with gate rules. api/db.py: ai_scores.grade/confidence nullable, new quality_reason, idempotent upgrade of older tables (Postgres altered in place, SQLite ai_scores recreated). api/data.py store_score keeps no grade for refused photos; /workbench lists them under aiUngradable. import_idrid_to_db.py adds the 4 examples (--no-examples, --eam-dir); Dockerfile/ignore files ship the manifest; gcp_import.sh uploads the 2 black EAM frames; the import job gets --eam-dir. Tests: gate tests ported, example import and table upgrade tests; upgrade checked on Postgres 16; real import of 20 IDRiD photos + 4 examples with the real model.
- **Modified:** Refused photos are kept out of aiScores because the built UI (retina-review) expects a grade in every AI score; showing 'AI: ungradable' needs a UI change there.
- **Discarded:** The parallel stack from the old branch (src/serving_store.py, db/schema.sql, upload_idrid.py, score_db.py, init_db.py, test_db_postgres.py, its serving guide). Kept only as local backup branch quality-gate-old.

### Entry 041 — 2026-12-08T01:22:52+01:00
- **Phase:** Phase 2 - Serving (UI for the quality gate)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `let's fix the UI (see what's left from the previous task) — i.e. entry 040's open item: the UI could not show 'AI: ungradable' for photos the quality gate refused.`
- **Adopted:** retina-review branch claude/ai-ungradable-ui (948582b, on top of claude/own-sql-backend): AiScoreRecord.grade/confidence nullable plus status, qualityTier, qualityReason; the workbench merges the backend's aiUngradable into the AI scores (same blinding). Viewer shows 'AI grade: Ungradable · no AI grade' and the gate's reason, no agreement badge or confidence; photos graded with a warning (grainy, blurry, dark) show the warning under the AI grade. Case list: 'Ungradable · no AI grade', agreement 'Not assessed'; AI-grade/agreement filters, dashboard metrics and admin AI-vs-truth skip refused photos. CSV export writes ai_grade 'ungradable'. Admin panel lists refused photos with reasons. New vitest file (4 tests); web/ rebuilt from that commit; serving guide updated.
- **Modified:** Backend contract kept as it was (aiScores graded only, aiUngradable apart), so an older UI build still works; only the comments changed.
- **Discarded:** Merging refused photos into aiScores on the backend (would break the UI build already deployed). Marking warned photos as uncertain (still a user decision from entry 039).
- **Notes:** Checked in headless Chromium against the API with the real model (clean_v1_A_ce_512) on 6 IDRiD photos + the 2 noisy examples (black EAM frames missing locally) and one warning set by hand in the scratch DB; no console errors. tsc clean, vitest 15 passed (4 new), backend test_data_api 12 passed.

### Entry 042 — 2026-12-08T01:26:24+01:00
- **Phase:** Phase 2 - Serving (one repo for UI and backend)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `can't we work directly with the ui in gpu-swin-training??? isn't there an easier way than having 2 repos???`
- **Adopted:** UI source moved into frontend/ with git subtree (retina-review branch claude/ai-ungradable-ui @ 948582b, full history kept). deploy/build_web.sh now builds frontend/ by default (bash deploy/build_web.sh); BUILD_INFO names the last commit touching frontend/. Serving and local-stack guides, api/main.py comment and frontend/AGENTS.md (Lovable block and Lovable Cloud/RLS notes replaced by how the UI talks to ../api) updated. The committed web/ build stays, so the 4090 and the Mac need no bun.
- **Modified:** Rebuilding from frontend/ produced byte-identical assets to the build from the separate repo, so web/ only gets a new BUILD_INFO. Docker/gcloud ignore files are allowlists, so frontend/ (and node_modules) never enter the image or the Cloud Build upload.
- **Discarded:** A multi-stage Dockerfile that builds the UI with bun (would remove the committed web/ but needs bun in every build; can come later). Deleting the Lovable/Supabase leftovers in frontend/ (some still imported; separate cleanup). Archiving the retina-review repo (the user's call).

### Entry 043 — 2026-12-08T10:09:12+01:00
- **Phase:** Phase 2 - Serving (frontend cleanup)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `i cannot do a clean merge because there are too many files to merge. what is not necessary? delete everything`
- **Adopted:** Removed Lovable Cloud leftovers from frontend/ on ui-ai-ungradable (PR 8): 45 unused shadcn components (only ui/button.tsx is imported), src/hooks/use-mobile.tsx, src/integrations/ (Supabase + Lovable auth), src/lib/lovable-error-reporting.ts, drizzle/ + drizzle.config.ts, .lovable/, components.json, roadmap.md, src/routes/README.md, public/sample-fundus/ (only referenced as strings in tests). src/start.ts drops the Supabase auth middleware; __root.tsx drops the Lovable error reporter. web/ rebuilt (no Supabase code in the bundle, no sample images). frontend README/AGENTS rewritten without Lovable boilerplate. PR diff vs gpu-swin-training: 137 -> 67 files.
- **Modified:** web/ rebuilt with npx vite build --config vite.static.config.ts and copied the same way as deploy/build_web.sh, because bun is not installed here.
- **Discarded:** Removing unused packages from package.json: needs bun to rewrite bun.lock, and build_web.sh uses --frozen-lockfile. Deleting scripts/upload_idrid_to_supabase.py and score_supabase.py: they exist on gpu-swin-training already, so deleting them would add files to this PR; separate cleanup.
- **Notes:** tsc clean, vitest 15 passed, static build OK and all assets referenced by _shell.html present. eslint: 60 prettier-format errors remain in kept files (441 before, mostly in deleted files).

### Entry 044 — 2026-12-08T10:22:54+01:00
- **Phase:** Phase 2 - Serving (pre-deploy cleanup)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `before I deploy to google cloud clean up anything else unnecessary`
- **Adopted:** Branch cleanup-before-deploy from gpu-swin-training (after PR 8). Removed the Supabase/Lovable serving path: src/supabase_io.py, scripts/upload_idrid_to_supabase.py, scripts/score_supabase.py, scripts/check_ai_scores.py (read Lovable CSV exports), POST /predict/storage and supabase_configured in /health, the supabase package in requirements-serve.txt, Lovable domains in the default CORS regex (now localhost only; the UI is same-origin), 8 Supabase/upload tests, docs/.gitkeep and scripts/.gitkeep. The helpers the IDRiD import still needs (load_catalog, resize_jpeg, file_sha256, drop_content_duplicates) moved to scripts/idrid_catalog.py; agreement() moved into import_idrid_to_db.py. New test for the duplicate drop (replaces the upload test that covered it).
- **Modified:** Kept POST /predict (model API, documented, tested) and its 'grade' alias. Lovable mentions in api/ docstrings and local_stack_guide section 6 kept as history.
- **Discarded:** Training/evaluation scripts, run logs and reports under models/ and reports/: they are the case-study record, not deployment cruft (the Docker/gcloud ignore files are allowlists, so they never reach the image).
- **Notes:** Full pytest: 134 passed, run without the supabase package installed. ruff clean on changed files.

### Entry 045 — 2026-12-08T10:53:47+01:00
- **Phase:** Phase 2 - Serving (pre-deploy tests + CI)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `yes write all of the tests. set up github actions workflow if necessary. review code until all tests pass`
- **Adopted:** On cleanup-before-deploy: (1) container: CI builds the Cloud Run image with a tiny random-weights model (tests/tiny_model.py, also used by the test fixture), checks it refuses to start without SECRET_KEY, starts it on PostgreSQL with sign-up closed and runs scripts/smoke_test.py; tests/test_deploy.py runs the same smoke script against a real uvicorn process locally. (2) PostgreSQL: CI runs tests/test_data_api.py on Postgres 16; checked locally on an embedded Postgres 16 (pgserver). (3) gcp_deploy.sh ends with scripts/smoke_test.py against the service URL. (4) api/security.check_secret_key: refuses to start on Cloud Run (K_SERVICE) or with REQUIRE_SECRET_KEY=1 (set in the Dockerfile) when SECRET_KEY is missing, < 32 chars or the dev key; tests. (5) admin upload: split must match [A-Za-z0-9_-]{1,32}; test. (6) refused photo blinded for a clinician until graded; (7) expired token, expired/other-image link, token signed with another key; (8) backend-UI contract: frontend/src/test/fixtures/workbench.json written by pytest (shape compare) and read by frontend/src/test/backend-contract.test.tsx (required keys typed against the UI interfaces, so tsc fails on drift; render + CSV); (9) tests/test_real_model.py (marker real_model): served predictor on 516 IDRiD photos within 0.01 of eval_summary.json; passes on the 4090 (74 s). GitHub Actions .github/workflows/ci.yml: backend, frontend (tsc, vitest, web/ freshness check), docker. Serving guide section 'Tests and checks'.
- **Modified:** CI triggers on push only (a PR shows its head commit's checks) to avoid double runs on a private repo. web/ freshness check ignores _shell.html (build timestamp) and BUILD_INFO. Smoke test only tries a sign-up when the service reports it closed, so it never creates an account on a live service.
- **Discarded:** ESLint in CI: 60 Prettier formatting errors remain in kept frontend files; formatting the UI is a separate change. Running the real-model test in CI: the weights are not in git.
- **Notes:** Local: pytest 149 passed (incl. real model), data API 23 passed on Postgres 16, vitest 20 passed, tsc clean (bun 1.4.5 and npm), actionlint clean. Docker not available in this WSL, so the docker job is verified on GitHub.

### Entry 046 — 2026-12-08T13:28:59+01:00
- **Phase:** Phase 2 - Serving (pre-deploy hardening)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `delete /predict first (after: why is /predict needed when I use /score to run the inference?)`
- **Adopted:** Removed the public model route POST /predict from api/main.py with its API_KEY check, response helper and disclaimer. The workbench never called it; the model runs only inside the service, in the dr-import job and in POST /api/admin/score (admin only). Smoke test: --image/--api-key/--expect-grade removed; it now checks that /predict answers 404/405. CI docker job: model inference checked by running Predictor inside the built image on a sample photo. Tests: 4 /predict tests and the API-key test removed, new test that the route is gone; the CORS test uses /api/workbench. Serving and local-stack guides updated.
- **Modified:** Chose deletion over keeping /predict behind an API key: it was a leftover of the Supabase design. A 1.5 MB, 98-megapixel upload raised peak memory from 0.8 to 1.9 GB on CPU (Cloud Run has 2 GiB), and its async handler ran the model on the event loop, blocking the workbench during each prediction.
- **Discarded:** Option B (API key in Secret Manager) and D (model in a worker thread): not needed without the route. Option C (lower the 50-megapixel image limit for admin uploads) deferred to a separate change; only admins can upload.
- **Notes:** pytest 146 passed (incl. real model on the 4090).

### Entry 047 — 2026-12-08T13:34:35+01:00
- **Phase:** Phase 2 - Serving (scoring for all users)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `everyone who is logged in should be able to score a photo they don't need to be an admin (clarified: 'Score only' — any signed-in user runs the AI on photos already in the system; upload stays admin-only; blinding kept)`
- **Adopted:** POST /api/admin/score renamed to POST /api/score and opened to any signed-in user (401 without sign-in). It returns only counts and failed image ids, never a grade, so blinding is unchanged: /workbench still reveals an AI score only after the user's own grade. A per-instance lock runs one batch at a time (bounded CPU and memory when several users click). UI: new ScoreCard ('Score new photos') on the dashboard for every user; the admin panel keeps image upload and labels only. Tests: backend (clinician can score, unauthenticated 401, old route gone, counts only) and 4 vitest tests for ScoreCard. web/ rebuilt; guides updated.
- **Modified:** Asked first which meaning of 'score a photo' was wanted (upload+score, score only, or a private quick check); the user chose score only and keeping blinding.
- **Discarded:** Letting clinicians upload photos (would add cases to the shared study list); a private 'photo in, grade out' check (that was the /predict route removed in Entry 046).
- **Notes:** pytest data API 22 passed on SQLite and PostgreSQL 16; vitest 24 passed; tsc clean.

### Entry 048 — 2026-12-08T14:42:06+01:00
- **Phase:** Phase 2 - Serving (cloud data upload)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `explain the deployment process in more detail; what images are scored while uploaded? the images should only be uploaded alongside their ground truth data and the csv file with the synthetic IDs`
- **Adopted:** deploy/gcp_import.sh uploads an allowlist to gs://BUCKET/idrid-raw/: the .jpg photos of '1. Original Images' (rsync with an exclude regex, no macOS ._ files), the 2 IDRiD label CSVs of '2. Groundtruths', and data/splits/idrid/idrid_metadata_synthetic_v1.csv. Refuses to run if the label folder is missing. Lists objects under idrid-raw/ left from earlier uploads (the zip, licence files) with the gcloud storage rm command, without deleting them. The dr-import job reads the metadata CSV from the bucket (--metadata-csv) instead of the copy baked in the image: gcp_deploy.sh job args updated, and gcp_import.sh passes the same --args at execute time so a job deployed earlier also uses it. Serving guide step 5 explains what is uploaded and that scoring happens in the job, not during upload.
- **Modified:** Kept the bucket layout ('B. Disease Grading/...') so the label loader and the noisy quality examples find the files unchanged.
- **Discarded:** Deleting the earlier zip/licence objects automatically: a delete in the cloud is left to the user. Uploading the quality-examples manifest: it is not ground truth and the job reads it from the image.
- **Notes:** Checked: gcloud rsync dry run selects only .jpg/.JPG and skips ._ files and others; import_idrid_to_db.py run on a staged folder holding only the allowlisted files (516 photos + 3 CSVs) loads the catalog and the 4 quality examples.

### Entry 049 — 2026-12-08T16:47:31+01:00
- **Phase:** Phase 3 - UI (guided workflow, model card)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `improve the UI for easier navigation: citations and links for the dataset and model sources (IDRiD, Swin V2 tiny 512) in a footer; make 'Confidence · Model · AI Referable' stand out, with a '?' that explains how confidence is computed and a '?'/link for the model; a new page on how the model was trained, on what data, with results (AUC, CI, QWK, ...); a Save button for clinician name and doctor ID that must be pressed before grading; a short description at the top ('Grade a color fundus photograph on the 5 stage ICDR scale'); store per grade the login email and the exact model too; numbered sections that guide the clinician. (Plan approved; choices: profile saved once per account, model page public.)`
- **Adopted:** Backend: grades and grade_modifications gain user_email and model_version (idempotent ALTER TABLE migration with email backfill, run at startup, so Cloud SQL upgrades itself); PUT /api/grades refuses with 409 until the account has a saved name and doctor ID and records the saved profile, not the request body; model_version = the AI score's model version for that photo, else the version the server runs; /api/workbench adds email and profileComplete; /api/config adds modelVersion. UI: numbered stepper (1 details, 2 choose a case, 3 grade with 3a quality, 3b ICDR grade, 3c lesions, 3d referral, 3e submit, 4 compare with AI, 5 review agreement), steps 2-5 locked until details are saved; page header with the ICDR one-liner; AI result card with large confidence and referable tiles, P(referable), uncertain flag, model chip linking to /model and '?' popovers (hover, click to pin, Esc) whose numbers come from the model card; site footer with citations on every page; public /model page (stat tiles, method, data table, metrics with 95% CI, IDRiD ROC and reliability diagram of the served weights, confusion matrices, training curves, per-grade table, calibration, limitations); scripts/build_model_card.py generates frontend/src/data/model-card.json from eval_summary/calibration/training_config, the training log and the scored check DB; CSV export gains user_email and model_version; history entries show email and model.
- **Modified:** Swin citation: there is no 'swinv2-tiny-512' checkpoint; cited Liu et al. CVPR 2022 and microsoft/swinv2-tiny-patch4-window8-256 (ImageNet-1k, 256 px) and state 'fine-tuned at 512 px'. IDRiD: cited Porwal et al. Data 2018 and named the Zenodo copy used (a re-upload, CC BY 4.0). Links verified with a fetch. The '?' popover is a small custom component instead of Radix Popover: no new dependency, so bun.lock (and the CI frozen install) stays unchanged. Links from the AI card open /model in a new tab so a grading session is not lost. Charts are hand-built SVG (no chart library) following the dataviz method; palette blue/orange/aqua validated against the dark card surface (all pairs pass).
- **Discarded:** Asking the clinician to re-confirm details every session (user chose once per account). EAM-test ROC curve: per-image scores of the 512 px run are not in git (only AUROC + CI shown). Reformatting existing files with Prettier (unrelated churn).
- **Notes:** pytest data API + model card 27 passed; vitest 34 passed; tsc clean; end-to-end in headless Chromium against the local stack: steps locked before save, grade saved with email + model version in SQLite, popovers and chart tooltips work, no hydration errors, no horizontal overflow at 390 px. web/ rebuilt with npx (verified that an npx build of HEAD reproduces the committed assets).

### Entry 050 — 2026-12-08T18:09:19+01:00
- **Phase:** Phase 2 - Serving (deployment settings)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `can i set the project id into the gcp_deploy.sh so i don't get an error everytime?`
- **Adopted:** A git-ignored settings file deploy/deploy.env (template deploy/deploy.env.example) holding PROJECT_ID, GOOGLE_CLIENT_ID, ADMIN_EMAILS, ALLOWED_EMAILS (optional ALLOWED_DOMAINS, REGION). deploy/settings.sh loads it in gcp_deploy.sh, gcp_import.sh and gcp_teardown.sh; PROJECT_ID falls back to the gcloud default project. Values in the file win over shell exports; exports still work without a file. Error messages and the serving guide point to the file.
- **Modified:** Instead of hard-coding the project id in gcp_deploy.sh, one file for all deploy settings, so the OAuth client and the e-mail allow-list stay out of git and need no exports (exported ADMIN_EMAILS etc. also broke local pytest).
- **Discarded:** Hard-coding retina-prototype in the script: it would commit a project-specific value and still leave the other variables to export.
- **Notes:** .gcloudignore whitelists the uploaded files, so deploy.env is never sent to Cloud Build. Checked: the sample file loads (inline comments, empty values), the gcloud fallback works from any directory, bash -n passes on all scripts.

### Entry 051 — 2026-12-08T18:56:06+01:00
- **Phase:** Phase 3 - UI (grading layout)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `start a new branch and PR to fix the UI AI's score. now the AI score is at the bottom of the page and the user has to scroll way too long. ideally we should see everything in one panel. maybe automatically collapse the menu for the grade photo once the user confirms the scoring. remove the checkmark from "grade the photo" headline as its misleading. the menu should be collapsible on and off by the user as well`
- **Adopted:** The step 3 grading form is collapsible with a Hide form / Edit grade (Show form) toggle (aria-expanded). It closes itself after submit and the page scrolls to the grade panel, so the saved-grade summary and the AI result (step 4) appear beside the photo on desktop and together on mobile. Per photo: open while ungraded, closed with a one-line summary (grade, referral, quality, time) once graded; the user's toggle is remembered per photo for the session. Step 3 heading always shows its number, no check mark. A done step (step 1 once details are saved) keeps its number with a small check in the corner.
- **Modified:** Also dropped the check marks of steps 3 and 4 in the sidebar stepper (they reflected only the selected photo, the same misleading signal). Saved modifications became a closed-by-default disclosure so they no longer lengthen the column.
- **Discarded:** Moving the AI card above the form or into a modal: the form-then-AI order keeps the blinding readable, and collapsing achieves the one-panel view without reordering steps.
- **Notes:** vitest 37 passed (3 new: no check mark, toggle, auto-collapse); tsc clean; headless Chromium against the local stack: after submit the AI card is fully in view at 1440×900 (top 186 px, bottom 537 px) and 390×844, no page errors. web/ rebuilt with npx.

### Entry 052 — 2026-12-08T17:30:00+01:00 (merged into main 9 Dec from PR #12)
- **Phase:** Presentation (model card, latency, cost)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `start preparing the presentation for tomorrow (slides) ... prepare a list of WHYs ... write a proper documentation on the model i used, where did i get it from, how i fine-tuned, how long it took. compute the latency, computational cost, the cloud costs as well.` / `use the color scheme from the UI, but keep the background slides white and compatible with google slides`
- **Adopted:** docs/model_card.md (base checkpoint, data, recipe vs benchmark, training duration from logs: A-512 13.4 epochs x 654 s = 2.4 GPU-h, best epoch 11 at 2.0 h; all runs 17.6 GPU-h; results with CIs; latency; serving cost; limitations). scripts/bench_latency.py (CPU/MPS/CUDA p50/p95, random weights, 256 and 512 px). Measured in the cloud workspace (Xeon, 4 vCPU, fp32, batch 1): 27.58M params, 47.4 GFLOPs at 512 px (11.9 at 256), p50 431/268/150 ms at 1/2/4 threads. Cloud cost estimate from Google list prices (8 Dec 2026): about USD 10/month for the demo, mostly Cloud SQL db-f1-micro. Deck (pptx, white slides, UI teal/navy palette, QR-code citations) and WHYs list in the project's presentation folder.
- **Modified:** Results figures redrawn with neutral titles for the talk; existing analysis figures whose titles compared against the published number were not reused on slides.
- **Discarded:** M5 MacBook latency (not reachable from the cloud workspace; run scripts/bench_latency.py on the Mac). Zurich-specific Cloud SQL prices (not listed on the pricing page; default-region prices used and labelled).

### Entry 053 — 2026-12-09T22:40:00+01:00
- **Phase:** Portfolio clean-up (after the 9 Dec interview)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `tidy up the repo and add the readme`
- **Adopted:** README.md (what it is, results at a fixed operating point with QWK CIs, why the EAM data was re-split, all runs table, workbench architecture, local Docker / Cloud Run / training / test commands, layout, docs index, limitations). Model card and latency benchmark from PR #12 brought into main (docs/model_card.md, scripts/bench_latency.py). Run logs moved from models/*.log to models/logs/ (build_model_card.py default and results_summary.md paths updated). Smoke-test outputs (models/swinv2_dr_smoke, smoke logs) removed: the guide regenerates them in two minutes.
- **Modified:** Wording on input resolution: the paper never states one (only "resize, center crop, normalization"), so "deviation from the paper's 256 px" in results_summary.md and the model card became "not stated; 256 and 512 px both reported". Run 1 is described as a reduced recipe, not a reproduction. Findings about the augmented copies are framed as a property of the public dataset version, not of the benchmark's method.
- **Discarded:** Removing the unused streamlit and plotly dependencies: uv.lock could not be regenerated from the cloud workspace (PyTorch index blocked), and a pyproject change without a matching lock would break `uv sync --locked`. Deleting old branches and closing PRs #1/#3: left to the owner.

### Entry 054 — 2026-12-31T15:30:00+01:00
- **Phase:** Portfolio (zero-cost hosting, going public)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `change my db to duckdb` / (asked what for) `Cut Cloud SQL cost` / `i really just don't want to pay anything...my end goal is to publish this on github and amass some stars` / `yes go ahead and do that` (free Hugging Face Docker Space) / `let's drop the HF option and remove all the code written for the HF deployment. let's discuss the Github pages and the LICENCE ...` / `showing the IDRID reference grade is fine. keep docker compose up with postgresql ... apache is fine for license ... weights should go to HF model repo. build the github pages demo and reveal grade. yes export everything from google cloud and delete everything after ... do one final code cleanup, test and review`
- **Adopted:** GitHub Pages demo with no server. `VITE_STATIC_DEMO=1` routes every API call to `frontend/src/lib/static-demo.ts`, which answers the same routes and shapes as api/data.py from `frontend/static-demo/demo.json`, with one guest clinician per browser and grades kept in localStorage. `scripts/build_pages_demo.py --score` wrote demo.json once: 510 IDRiD photos and 2 noisy examples, with AI scores identical to the exported Cloud SQL scores (512 of 512 grades), QWK 0.817 on 510. The Pages build regenerates the photos from Zenodo IDRiD and refuses any photo whose SHA-256 differs from the scored one (`deploy/build_pages.sh`, `.github/workflows/pages.yml`, skipped while the repo is private). The IDRiD reference grade (and DME risk) is revealed in the AI card after the visitor grades, through the same blinding rule as the AI score (`getReferenceIfUnblinded`). The base path (/<repo>/) is set through vite `base` and the TanStack router `basepath`, and plain links use `appPath()`. Licence: Apache-2.0 with a NOTICE asking for citation, CITATION.cff (validated), and README sections on the licence and citation. Weights in a private HF model repo `rmsandu/dr-grading-swinv2-tiny-512` (CC BY-NC 4.0, model card in deploy/hf_model_card.md, SHA-256 verified after download). README, local and serving guides now download the weights with `hf download`. GCP: SQL dump, CSV per table, the whole bucket and the Cloud Run, job and SQL configs went to a local backup outside the repo. Then deleted: Cloud Run service and job, Cloud SQL dr-pg, secrets, Artifact Registry, the image bucket and both Cloud Build buckets. Kept: the project and the OAuth client (free). Clean-up: `ruff check .` and `eslint src` are clean (both now in CI); 2 ruff findings fixed by hand in evaluate_model.py. Tests: pytest 153 passed; vitest 46 passed; tsc clean. Headless Chromium on a Pages-like server (404.html fallback): guest sign-in, photo shown, grade, AI and reference reveal, reload keeps grades, model page under the base path, no page errors. The server-mode UI shows no guest button.
- **Modified:** Server-side guest mode (`DEMO_MODE`, `/api/auth/demo`) and the seed database were dropped with the HF code; only the UI's guest button remains, shown when `/config` says `demo`. The 2 EAM black quality examples are not in the public demo: EAM redistribution is not allowed.
- **Discarded:** DuckDB (single-writer analytics file: wiped on Cloud Run, unsafe on gcsfuse, no ON DELETE CASCADE). The HF Docker Space (402: free accounts no longer get cpu-basic for Docker Spaces). The Cloud Run free tier (not guaranteed $0). Storing the demo photos in git (44 MiB; rebuilt from Zenodo instead). A shared database for the demo (Pages serves only files). Dropping the static-demo chunk from the workbench build (Vite keeps the lazy chunk; it is never fetched there).

### Entry 055 — 2026-12-31T18:30:00+01:00
- **Phase:** Explainability (future work)
- **Tool / Model:** Claude Code (Claude Opus 5.5)
- **Prompt:** `actually i want to keep the occlusion heatmaps` (after PR #3 closed itself when its base branch `gpu-swin-training` was deleted) / `create maybe two separate branches for grad cam and one for occlusion heatmaps for future work?`
- **Adopted:** PR #3 (Entry 021) ported onto today's main as two branches. `heatmaps-occlusion` (from main): `src/explain.py` with occlusion only, plus the rim, lesion and randomisation checks; `scripts/explain_heatmaps.py`; `download_data.py --dataset idrid-seg`; tests; `docs/explainability.md` marked as future work. `heatmaps-gradcam` builds on it and adds Grad-CAM (stages 4 and 3), so either can be merged later without the two conflicting in `src/explain.py`. New: a CLI end-to-end test on the tiny serving-layout model.
- **Modified:** The randomisation check now also works for occlusion (recompute the map on the re-initialised copy). Docs point to `hf download` for the weights instead of copying folders between machines.
- **Discarded:** The Streamlit viewer `app/heatmap_viewer.py` (the UI is now the React workbench; a panel there should come only after the maps are validated, shown after the clinician's grade). Merging either branch now: not run on the published weights and not checked against lesion masks.
