# SwinV2-tiny DR Grading — Results Summary (2026-12-05, clean-split and 512 px results added 2026-12-06, paper recipe 2026-12-07)

Summary of the training/evaluation cycles (developed on the `gpu-swin-training` branch, now in `main`): dataset audit, smoke test,
two full training runs (unweighted vs `sqrt`-weighted cross-entropy), evaluation with bootstrap confidence
intervals, and a side-by-side comparison with the reference paper:

> Isztl D, Spitznagel T, Somfai GM, Santos R (2026). *Compact vision models match domain-specific foundation
> models for several retinal imaging classification tasks: A systematic benchmark.* PLoS One 21(8): e0356202.

**Headline findings**

1. Run 1 (a reduced recipe: 30k training files, 15 epochs, not a reproduction) lands close to the published
   numbers on the paper's metrics: macro F1 0.709 vs 0.702, macro AUROC 0.923 vs 0.920, balanced accuracy 69.4%
   vs the published "top-1 accuracy" 69.6%. The full reproduction with the exact recipe is §13.
2. The paper's "top-1 accuracy" is most likely **balanced (macro-averaged) accuracy**, not standard accuracy
   (our standard accuracy is 78.7%). See [§6.2](#62-metric-definition-check).
3. The EAM dataset contains **51,318 offline-augmented copies (36% of files)** whose augmentation *type* differs
   by grade and by split. The model learns the augmentation as a shortcut. On un-augmented images, validation
   and test agree (QWK 0.731 vs 0.729); on all images they do not (Moderate NPDR recall 0.60 val vs 0.28 test).
4. `sqrt` class weights did **not** help: both runs memorise the training subset (train loss → 0.01), where
   loss weights have little effect. Unweighted cross-entropy was selected.
5. External validation on IDRiD (516 images, never seen in training): QWK 0.765 [0.720, 0.803], referable-DR
   sensitivity 0.855 / specificity 0.933.
6. The current EAM split leaks: 14,229 EyePACS patients have their two eyes in different splits, and 1,226
   source photographs appear in more than one split. A clean re-split is planned in
   [`clean_split_plan.md`](clean_split_plan.md).
7. **On the clean split ([§9](#9-clean-split-v1-results-2026-12-06))** — one un-augmented image per photo,
   patient-grouped, full 70,968-image training set — balanced accuracy is **0.54**, not 0.69: most of the gap to the
   paper is the augmentation shortcut and leakage. EAM test (QWK 0.785) and IDRiD (0.778) now agree, and IDRiD
   improves over the leaky-split model (QWK 0.765 → 0.778, referable sensitivity 0.855 → 0.910).
8. Class-weighted CE and focal loss raise balanced accuracy by 3.3 points on test (Severe NPDR recall 0.32 →
   0.43–0.47) but lower unweighted kappa by 3 points; QWK is unchanged. Selected by the pre-registered rule
   (val QWK): **unweighted CE (run A)**.
9. **Resolution matters more than the loss ([§11](#11-run-a-at-512-px-2026-12-06)).** Run A at 512 px instead
   of 256 px improves every EAM test metric with paired CIs excluding 0: QWK 0.785 → 0.808, kappa +3.9 points,
   balanced accuracy +2.4, referable sensitivity 0.751 → 0.813. IDRiD QWK 0.778 → 0.815. The gain is in Moderate
   NPDR (recall 0.68 → 0.76), not in Mild NPDR (0.10 → 0.11). New selection by val QWK: **A at 512 px**
   (the paper does not state its input resolution; the 256 px runs are reported next to it). It also beats B on test kappa
   (+7 points) and matches B's test balanced accuracy, although B keeps a 3.9-point balanced-accuracy edge on val.
10. **Training longer does not help ([§12](#12-run-a-at-512-px-for-30-epochs-2026-12-06)).** 30 epochs at 512 px
    reach the same val QWK as 15 (−0.002 [−0.014, +0.009]) while validation CE rises from epoch 13 on
    (overfitting). It shifts the operating point towards minority recall (balanced accuracy +4 points on val) at
    the cost of kappa and referable sensitivity, and is worse on IDRiD (QWK 0.815 → 0.780, referable sensitivity
    0.898 → 0.789). By the pre-registered rule **15 epochs stays**; the paper's 100 epochs is not justified here.
11. **The paper's exact recipe reproduces its number; on original photos and on IDRiD it scores lower
    ([§13](#13-paper-recipe-100-epochs-2026-12-07)).** Full provided train folder, 100 epochs, no deviations: best
    val balanced accuracy **70.9%** (epoch 4; paper 69.6%), or 67.9% at the best-standard-accuracy epoch (91);
    both within 2 points. The same checkpoint scores 59.8% on the provided test folder, 56–57% on original
    photos (val and test), and is the **worst model so far on IDRiD** (QWK 0.716 vs 0.765 leaky 30k, 0.815 clean
    512 px; Mild NPDR recall 0.08). Epochs 5–100 memorise the training set (train CE 0.0009, val CE 0.57 → 2.84)
    while val QWK stays flat at ~0.85.

---

## 1. Dataset

### 1.1 EAM (EyePACS + APTOS + Messidor unified, Kaggle `ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy`)

All files are 600×600 JPEGs under `data/eam/augmented_resized_V2/{train,val,test}/{0..4}/`.

**All files (as provided — the split used by the runs below):**

| Split | Total | % of all | Grade 0 No DR | Grade 1 Mild | Grade 2 Moderate | Grade 3 Severe | Grade 4 PDR |
|---|---|---|---|---|---|---|---|
| train | 115,241 | 80.2% | 55,162 (47.9%) | 18,470 (16.0%) | 24,198 (21.0%) | 7,936 (6.9%) | 9,475 (8.2%) |
| val | 14,227 | 9.9% | 6,895 (48.5%) | 1,840 (12.9%) | 3,024 (21.3%) | 1,000 (7.0%) | 1,468 (10.3%) |
| test | 14,201 | 9.9% | 6,896 (48.6%) | 1,862 (13.1%) | 2,999 (21.1%) | 978 (6.9%) | 1,466 (10.3%) |
| **total** | **143,669** | | 68,953 (48.0%) | 22,172 (15.4%) | 30,221 (21.0%) | 9,914 (6.9%) | 12,409 (8.6%) |

**Un-augmented (original) files only:**

| Split | Total | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|---|
| train | 73,862 | 55,162 | 3,700 | 12,100 | 995 | 1,905 |
| val | 9,237 | 6,895 | 462 | 1,510 | 125 | 245 |
| test | 9,252 | 6,896 | 465 | 1,513 | 127 | 251 |
| **total** | **92,351** | 68,953 | 4,627 | 15,123 | 1,247 | 2,401 |

**Composition**

| Quantity | Count |
|---|---|
| Files | 143,669 |
| Offline-augmented copies (filename suffix after `-600`, e.g. `-FA`, `-HB`, `-ALL`) | 51,318 (35.7%) |
| Un-augmented files | 92,351 |
| Unique source photographs (Gaussian-filtered `GF` variants merged with their original) | 88,763 |
| Usable canonical images (one un-augmented image per source photo) | 88,710 |
| EyePACS-named images (`<patient>_<left/right>`) | 85,049 canonical, 43,550 patients |
| APTOS-named images (12-hex-digit ids) | 3,661 canonical (grade counts match the public APTOS-2019 set) |
| Messidor images identifiable by filename | none found |
| Grade labels conflicting between versions of one source photo | 0 |

- Grade 0 has **no** augmented copies; minority grades were oversampled offline (Severe NPDR: ~9 copies per
  original in train). The file-level imbalance is ~7:1, the true imbalance is **~63:1** (grade 0 vs grade 3).
- Augmentation types are grade- and split-specific, e.g. grade 2 uses `-ALL` in train/val but `-HBF` in test,
  and `-HBF` occurs in train only for grade 3.

**Leakage in the provided split**

| Check | Result |
|---|---|
| Source photos with versions in more than one split | 1,226 (mostly APTOS `GF` variants) |
| Val / test images whose source photo is also in train | ≥ 996 (7.0%) / ≥ 974 (6.9%) |
| EyePACS patients with eyes in different splits | 14,229 of 43,550 |
| EyePACS test images whose patient's other eye is in train | 9,548 of 12,521 (76%) |

### 1.2 IDRiD Disease Grading (external validation)

Zenodo record 17219542, MD5 verified (`b9239a4b956021a1cf0225522f11f58f`), 516 images = 413 official train +
103 official test, all used as an external cohort (never trained on).

| Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|
| 168 (32.6%) | 25 (4.8%) | 168 (32.6%) | 93 (18.0%) | 62 (12.0%) |

---

## 2. Metric definitions

Notation: *y* = true ICDR grade (0–4), *ŷ* = predicted grade (argmax of probabilities), *n* = number of
images, *K* = 5 classes. Referable DR = grade ≥ 2 (moderate NPDR or worse).

| Metric | Definition | Range / reading |
|---|---|---|
| **Accuracy** | Fraction of images with *ŷ = y*. Dominated by the majority class (grade 0 ≈ 48% of EAM files, 76% of originals). | 0–1, higher is better |
| **Balanced accuracy** | Mean of per-class recall: (1/K) Σ_k TP_k / (TP_k + FN_k). Equals macro-averaged accuracy. Chance level = 1/K = 0.2. | 0–1 |
| **Per-class recall (sensitivity)** | TP_k / (TP_k + FN_k): share of grade-*k* images predicted as grade *k*. | 0–1 |
| **Macro F1** | Unweighted mean over classes of F1_k = 2·TP_k / (2·TP_k + FP_k + FN_k) (harmonic mean of precision and recall). | 0–1 |
| **Macro AUROC (one-vs-rest)** | For each grade *k*, area under the ROC curve of *P(k)* separating grade *k* from all others; unweighted mean over the 5 grades. Threshold-free ranking quality. | 0.5 = chance, 1 = perfect |
| **Cohen's kappa (unweighted)** | κ = (p_o − p_e) / (1 − p_e): observed agreement *p_o* corrected for chance agreement *p_e* (from the row/column marginals of the confusion matrix). Every disagreement counts the same. | −1 to 1, 0 = chance |
| **Quadratic weighted kappa (QWK)** | κ_w = 1 − Σ w_ij O_ij / Σ w_ij E_ij with weights w_ij = (i − j)² / (K − 1)², *O* = observed confusion matrix, *E* = outer product of marginals / n. Ordinal: calling grade 0 "grade 4" costs 16× more than calling it "grade 1". Standard DR-grading metric (Kaggle EyePACS); our model-selection metric. | −1 to 1 |
| **Referable-DR sensitivity** | Among images with *y ≥ 2*, the fraction predicted *ŷ ≥ 2*. | 0–1 |
| **Referable-DR specificity** | Among images with *y < 2*, the fraction predicted *ŷ < 2*. | 0–1 |
| **Referable-DR AUROC** | AUROC of *P(grade ≥ 2) = P(2)+P(3)+P(4)* for the binary referable/non-referable task. | 0.5–1 |
| **Cross-entropy / NLL (loss)** | −(1/n) Σ log *P(y_i)*: penalises confident wrong predictions. `val/loss` and `train/loss` are always unweighted. | 0 = perfect; ln 5 = 1.609 for a uniform guess |
| **ECE (expected calibration error)** | Predictions binned by confidence (15 equal-width bins); ECE = Σ_b (n_b/n)·\|accuracy_b − confidence_b\|. Measures whether "80% confident" means right 80% of the time. | 0 = perfectly calibrated |
| **Temperature scaling** | Calibrated probabilities = softmax(logits / T); T fitted on EAM val by minimising NLL. T > 1 means the model was overconfident. Does not change *ŷ*. | T = 1: no change |
| **95% bootstrap CI** | Resample the cohort's images with replacement 2,000 times (seed 42), recompute the metric each time, report the 2.5th–97.5th percentiles. Per-image resampling (no patient ids), so slightly optimistic. | |
| **Paired bootstrap difference** | Same resampled image sets for both models; CI of (model B − model A). If the CI excludes 0, the difference is unlikely to be sampling noise of the evaluation set (training-seed noise is not covered). | |

---

## 3. What was done (chronological)

| Step | Outcome |
|---|---|
| Smoke test (2,000 images, 2 epochs) | Pipeline works end to end on the RTX 4090 (bf16, ~7.3 it/s, checkpointing, W&B online). Unit tests 9/9. |
| Bootstrap confidence intervals | `src/metrics.py` (`scalar_metrics`, `bootstrap_ci`), wired into `scripts/evaluate_model.py`, `eval_summary.json` and W&B (`<metric>_ci_low/high`). Flags `--n-bootstrap/--ci-level/--bootstrap-seed`. 2,000 resamples of the 14k-image test set ≈ 15 s. Committed in `67651a8`. |
| QWK verification | Matches an independent textbook (Kaggle) implementation and sklearn to 1e-16 on 500 random cohorts; 1 / −1 / ≈0 for perfect / reversed / random predictions. Hardened: training-time QWK now pins `labels=0..4` (sklearn's default collapses the grade spacing when a grade is absent from both labels and predictions); guard that folder `k` maps to class index `k`. |
| Loss logging | `val/loss` and `train/loss` are always unweighted cross-entropy so runs with different class weights are comparable; the weighted objective is logged separately (`*/train_objective`). |
| Evaluation crash fix | `evaluate_model.py` exited with code 132 (Tk backend under WSLg); matplotlib forced to the `Agg` backend. |
| Runs 1 and 2 | See §4. |
| Shortcut analysis | See §5. |
| Paper comparison | See §6. |

Unit tests: 32 passing (`uv run pytest -q tests`).

---

## 4. Training runs

### 4.1 Setup

| Setting | Our runs | Paper |
|---|---|---|
| Backbone | `microsoft/swinv2-tiny-patch4-window8-256` (27.6M), ImageNet pretrained | same |
| Training images | **30,000-file stratified subsample** of the 115,241 train files (incl. augmented copies) | all train images (80% of 143,669) |
| Epochs | 15, early-stopping patience 5 (not triggered) | 100, no early stopping |
| Checkpoint selection | best validation **QWK** | best validation **accuracy** |
| Optimiser / schedule | AdamW lr 4e-4, wd 0.05, cosine, 10% warmup, grad-clip 1.0 | same |
| Effective batch | 256 (64 × 4 accumulation), bf16 | 256, bf16 |
| Augmentation | none (resize, center crop, normalise) | same |
| Loss | run 1: unweighted CE; run 2: CE with `sqrt` inverse-frequency weights [0.54, 0.93, 0.81, 1.42, 1.30] | unweighted CE |
| Seed / hardware | 42, RTX 4090 (~74 s/epoch, ~19 min/run) | 42, RTX PRO 6000 |

> **Deviation from the paper:** the runs used the guide's fast-MVP option (`--max-train-samples 30000`), i.e.
> 26% of the training files and 15 instead of 100 epochs. This was chosen for turnaround time and was not
> flagged clearly enough when the runs were launched. Full-data training is part of the clean-split plan.

### 4.2 Learning curves (validation, all EAM val files)

| Epoch | Run 1 train loss | Run 1 val loss | Run 1 val QWK | Run 2 train loss | Run 2 val loss | Run 2 val QWK |
|---|---|---|---|---|---|---|
| 1 | 0.985 | 0.777 | 0.761 | 0.997 | 0.763 | 0.802 |
| 4 | 0.519 | **0.659** | 0.820 | 0.526 | **0.681** | 0.819 |
| 8 | 0.154 | 0.993 | 0.828 | 0.159 | 0.940 | 0.828 |
| 13 | 0.016 | 1.555 | **0.847** | 0.017 | 1.633 | 0.836 |
| 15 | 0.010 | 1.617 | 0.846 | 0.011 | 1.707 | **0.841** |

Both runs memorise the 30k subset: validation loss is lowest at epoch 4 and then rises, while QWK keeps
creeping up. The selected checkpoints are strongly overconfident (temperature T = 4.17, val ECE 0.177 → 0.015
after scaling).

### 4.3 Run 1 vs run 2 (EAM val, all files, n = 14,227)

Differences are paired bootstrap 95% CIs (sqrt − unweighted).

| Metric | Run 1 unweighted (epoch 13) | Run 2 `sqrt` (epoch 15) | Difference [95% CI] |
|---|---|---|---|
| QWK | **0.847** | 0.840 | −0.007 [−0.012, −0.001] |
| Accuracy | 0.787 | 0.787 | 0.000 [−0.006, +0.005] |
| Balanced accuracy | 0.694 | 0.683 | |
| Macro F1 | 0.709 | 0.703 | −0.005 [−0.014, +0.003] |
| Macro AUROC | 0.923 | 0.920 | −0.003 [−0.006, −0.001] |
| Referable sensitivity | 0.779 | 0.790 | +0.012 [+0.004, +0.020] |
| Referable specificity | 0.956 | 0.953 | −0.004 [−0.008, +0.001] |
| Recall grade 1 / 2 / 3 / 4 | 0.65 / 0.60 / 0.55 / 0.72 | 0.65 / 0.64 / 0.49 / 0.68 | grade 3: −0.059 [−0.086, −0.032] |

**Decision:** unweighted CE (run 1). `sqrt` weights shifted predictions toward Moderate NPDR but cost Severe
and PDR recall. With the training set memorised, loss weights barely change the converged model. One seed per
run, so training-seed variance is not covered by these CIs.

### 4.4 Selected model (run 1) on held-out cohorts

Temperature-scaled probabilities (T = 4.17, fitted on EAM val). 95% bootstrap CIs.

| Metric | EAM test, all files (n = 14,201) | EAM test, originals only (n = 9,252) | IDRiD external (n = 516) |
|---|---|---|---|
| Accuracy | 0.703 [0.695, 0.710] | 0.829 [0.821, 0.836] | 0.556 [0.512, 0.599] |
| Balanced accuracy | 0.596 | — | 0.492 |
| Macro F1 | 0.584 [0.574, 0.594] | 0.555 [0.533, 0.577] | 0.476 [0.429, 0.519] |
| Macro AUROC | 0.856 [0.852, 0.861] | 0.869 [0.861, 0.877] | 0.841 [0.816, 0.864] |
| Cohen's kappa | 0.559 [0.549, 0.569] | — | 0.411 |
| QWK | 0.832 [0.825, 0.839] | 0.729 [0.711, 0.745] | 0.765 [0.720, 0.803] |
| Referable sensitivity | 0.680 [0.668, 0.692] | 0.644 [0.622, 0.664] | 0.855 [0.815, 0.890] |
| Referable specificity | 0.949 [0.944, 0.953] | 0.971 [0.967, 0.975] | 0.933 [0.892, 0.966] |
| Referable AUROC | 0.916 [0.912, 0.921] | — | 0.954 [0.937, 0.969] |
| ECE after scaling | 0.088 [0.081, 0.095] | — | 0.191 [0.156, 0.235] |
| Recall grade 0–4 | 0.96 / 0.52 / 0.28 / 0.46 / 0.76 | 0.96 / 0.17 / 0.52 / 0.35 / 0.62 | 0.67 / 0.44 / 0.68 / 0.25 / 0.42 |

Inference: 10.3 ms p50 / 12.8 ms p95 per image on the RTX 4090, 142 MB peak VRAM.

---

## 5. The augmentation shortcut

| Recall of the selected model | Val augmented copies | Val originals | Test augmented copies | Test originals |
|---|---|---|---|---|
| Grade 1 Mild | 0.83 | 0.14 | 0.64 | 0.17 |
| Grade 2 Moderate | 0.65 (`-ALL`, same type as train) | 0.55 | **0.04** (`-HBF`, a grade-3 type in train) | 0.52 |
| Grade 3 Severe | 0.57 | 0.38 | 0.47 | 0.35 |
| Grade 4 PDR | 0.74 | 0.59 | 0.79 | 0.62 |

- Of the 1,486 augmented grade-2 test images, 895 are predicted grade 1 and 307 grade 3: the model recognises
  the augmentation, not the lesions.
- Because grade 0 is never augmented, "looks augmented" alone means "not grade 0", which inflates minority
  recall on augmented copies and hides that real Mild NPDR is recognised only ~15% of the time.
- On originals only, val and test agree (QWK 0.731 vs 0.729) and the two loss options are indistinguishable
  (0.731 vs 0.725). These are the honest EAM estimates; IDRiD is the honest external estimate.

---

## 6. Comparison with the paper

### 6.1 Side by side (EAM validation set, as reported by the paper)

| Metric | Paper SwinV2-tiny | Paper best (RETFound-DINOv2-CFP, 303M) | Ours, run 1 (val, all files) | Same definition? |
|---|---|---|---|---|
| "Top-1 accuracy" | 69.61% | 71.15% | 78.70% standard / **69.43% balanced** | ⚠️ paper value is most likely balanced accuracy |
| Macro F1 | 0.7020 | 0.6998 | **0.7085** | ✅ |
| Macro AUROC | 0.9202 | 0.9323 | **0.9230** | ✅ (OvR vs OvO not stated in the paper) |
| Cohen's kappa | only shown as kappa-per-parameter bars (Fig 2), no value | — | 0.683 (unweighted) | ⚠️ no number to compare |
| QWK | not reported | — | 0.847 | ⚠️ not in the paper |
| Test-set / external results | none | none | EAM test + IDRiD (§4.4) | — |

### 6.2 Metric definition check

1. **Accuracy.** Our F1 and AUROC match the paper within 0.007, but our standard accuracy is 9 points higher.
   Our balanced accuracy (69.43%) is within 0.2 points of the paper's 69.61%. The paper's Methods state
   "We report macro-averaged metrics per model: top-1 validation accuracy, macro-averaged AUROC, macro-averaged
   F1-score, and Cohen's Kappa", i.e. accuracy is listed among the macro-averaged metrics. Macro-averaged
   accuracy is balanced accuracy (e.g. torchmetrics `MulticlassAccuracy` averages per class by default). Not
   provable without the paper's code, but it is the only reading consistent with all three reported numbers.
2. **Kappa.** The paper cites Cohen (1960), the unweighted, nominal-scale kappa. It does not report QWK, the
   standard ordinal DR metric we use for model selection.
3. **AUROC.** Macro-averaged in both; the paper does not say one-vs-rest or one-vs-one.
4. **Selection bias.** The paper reports the best validation accuracy over 100 epochs on the same set used to
   pick the epoch, with no test set. Our validation numbers have the same optimism (best-QWK epoch); our test
   and IDRiD numbers do not.

### 6.3 Other discrepancies

| Paper statement | What the data shows |
|---|---|
| "Severe NPDR class: 8.22%" | Severe NPDR is 6.9%. 8.22% is exactly the **Proliferative DR** share of the provided `train` folder (9,475 / 115,241); the abstract's "most severe class ... 8%" also refers to PDR. |
| "stratified split 80/10/10" | The provided folders are 80.2/9.9/9.9 but not class-stratified (Mild 16.0% train vs 12.9% val; PDR 8.2% vs 10.3%). The 8.22% figure suggests the paper used these folders. No grouping by source photo or patient is described. |
| "143,669 fundus images" | 51,318 (36%) are offline-augmented copies; ~88.8k unique photographs. Not mentioned. True imbalance ~63:1, not ~7:1. |
| Validation accuracy as the result | Includes augmented images carrying the grade-specific shortcut (§5); EyePACS fellow eyes span splits. |
| "1.54 pp accuracy gain ≈ 15 more correctly classified patients per 1,000 at ~5% referable DR" | Mixes a 5-class (likely balanced) accuracy with a binary referable base rate; the arithmetic does not follow. |
| Limitations: "no calibration" | Confirmed relevant: our SwinV2-tiny needs T = 4.2 (strongly overconfident). |
| Limitations: "no external validation" | Addressed here with IDRiD: QWK 0.765, balanced accuracy 0.49 (vs 0.69 on EAM val). |
| Limitations: focal loss / ordinal losses not tried | `sqrt`-weighted CE tried here, no gain in the memorisation regime; focal loss deferred to the clean split. |

---

## 7. Limitations of these results

- §4–§6: 30k training subset, 15 epochs, one seed per configuration; EAM val/test leak (patients, source photos)
  and carry the augmentation shortcut; only the originals-only and IDRiD numbers are free of the shortcut, and
  only IDRiD is free of patient leakage; bootstrap CIs resample images.
- §9 (clean split): one seed per configuration, 15 of the paper's 100 epochs (validation QWK was still rising
  slowly at epoch 15 for A); duplicate detection is threshold-based (0.7), so a few re-shots of the same eye may
  remain unlinked; APTOS photos of one patient cannot be grouped (no IDs); 284 linked duplicate pairs carry
  different grades (label noise).
- The paper's metric definitions are inferred from its text, not its code.

## 8. Next steps

Done 2026-12-05/06: clean split v1 and the three loss options (§9). Next, in this order (decided 2026-12-06):

**Not next: 100 epochs.** The paper trains for 100 epochs; we trained 15. Run A's curve argues against simply
training longer:

- Validation CE reached its minimum at epoch 9 (0.426) and rose to 0.449 by epoch 15 while training CE kept
  falling (0.40 → 0.28): the onset of overfitting. Validation QWK was flat over the last four epochs
  (0.796–0.799). On the 30k leaky subset, longer training only memorised the data (training CE 0.01).
- The cosine schedule is stretched to the run length, so 100 epochs is a different recipe, not more of the same:
  the learning rate stays high about 6× longer. Most of A's late gain (QWK 0.78 → 0.80, epochs 9–13) came
  while the learning rate was annealing. With `--patience 5` a 100-epoch run would likely stop at epoch 20–30,
  still at a high learning rate, and never reach that phase. Any long run needs early stopping off.
- Cost: ~4.5 h of GPU for an expected gain inside the CI (±0.02 QWK).

**1. Decision-rule tuning on run A (no training) — done, §10.** Fit per-grade decision offsets or ordinal thresholds on the
clean val split only, then evaluate once on test and IDRiD. Question: can A reach B's minority-grade recall
(+3 balanced-accuracy points) without retraining, and what does that cost in kappa? Results in §10.

**2. Run A at 512 px instead of 256 px (~2 h) — done, §11.** The largest expected gain. Mild NPDR is the bottleneck (recall
0.10–0.19) and is defined by microaneurysms, a few pixels wide in a 600 px photo and largely lost at 256 px.
The SwinV2 checkpoint accepts 384 and 512 px inputs (checked; ~2.5× slower per batch at 512). Implemented as
`--image-size`. The paper does not state its input resolution (only "resize, center crop, normalization";
the checkpoint is pre-trained at 256 px), so the 256 px runs are reported next to 512 px, not replaced by it. Everything else stays as in run A, so resolution is the only change.

**3. Is the model under-trained? Run A at 512 px for 30 epochs (~5.5 h) — done, §12: no.** Originally
planned at 256 px (~1.5 h); moved to 512 px because 512 px is now the selected configuration (§11), so the
question is whether *that* model is under-trained. Unweighted CE, as planned: changing the loss and the
schedule together would make the result uninterpretable, and B's balanced-accuracy edge, while still present on
val, is matched on test by A at 512 px (§11). Weighted CE at 512 px is a separate, later question.

- **Recipe.** Identical to `clean-A-ce-512` except `--epochs 30 --patience 0` (early stopping off; the
  cosine schedule and its 10% warmup stretch to 30 epochs, so the learning rate stays high twice as long and
  anneals over epochs ~20–30). Seed 42, same clean split, `light` augmentation, effective batch 256.
- **Baseline.** `clean-A-ce-512`, best epoch 11 of 13 completed (val QWK 0.821, val CE minimum 0.382 at epoch
  11, training CE 0.30 at epoch 13). The baseline is short of its last two epochs (learning rate < 7% of peak),
  which biases the comparison slightly in favour of 30 epochs.
- **Pre-registered decision** (fixed before the run): compare best-val-QWK checkpoints on clean **val** with
  the paired patient-group bootstrap (`scripts/compare_runs.py`).
  - Val QWK gain with CI excluding 0 → 30 epochs replaces 15; evaluate once on test and IDRiD.
  - Otherwise → 15 epochs stays, and the 30-epoch curve is the evidence that the paper's 100 epochs would not
    help on this data. Test and IDRiD are still scored once, for the record, but do not change the selection.
  - 100 epochs at 512 px (~18 h) is out of scope either way.
- **What to watch** (W&B `clean-A-ce-512-e30`): training CE vs validation CE (overfitting starts when val CE
  rises while training CE falls; at 256 px it began around epoch 9 of 15), val QWK and balanced accuracy over
  the annealing phase, Mild/Severe NPDR recall.
- **Operations.** Resumable (`--resume`, GPU guide §4): at most one epoch (~11 min) is lost if WSL stops. Pause
  Windows updates for the night. Disk: +440 MB (checkpoint and resume state).
- **Caveat.** One seed: a difference below ~0.01 QWK cannot be told apart from seed noise (a second seed is
  still open, below).

Also open: a second seed for A and B (their difference, ≤ 1 QWK point, is within single-run noise); IDRiD
calibration (ECE 0.17–0.26 after EAM-fitted temperature scaling, a domain shift that a single temperature
cannot fix).

## 9. Clean split v1 results (2026-12-06)

### 9.1 Setup

- Data: `data/splits/eam_clean_v1.csv.gz` (frozen; see [`clean_split_plan.md`](clean_split_plan.md)): one
  un-augmented image per source photo, grouped by patient and by duplicate links, StratifiedGroupKFold 80/10/10.
  Train 70,968 / val 8,871 / test 8,871 images; 4,667 val and 4,660 test patient groups; imbalance 63:1.
- Training: full clean train split, on-the-fly `light` augmentation for every grade (flip, ±15° rotation, mild
  colour jitter), 15 epochs, patience 5, effective batch 256, AdamW lr 4e-4, cosine with 10% warmup, bf16,
  seed 42. Selection: best val QWK epoch.

| Run | Loss | Best epoch | W&B (train / eval) |
|---|---|---|---|
| A | unweighted cross-entropy | 13 | `clean-A-ce` (9n4a8ygm) / `clean-A-ce-eval` (383sgbwy) |
| B | CE, sqrt inverse-frequency weights [0.24, 0.96, 0.53, 1.92, 1.36] | 13 | `clean-B-ce-sqrt` / `clean-B-ce-sqrt-eval` (ksf66l9z) |
| C | focal loss, γ = 2, α = sqrt weights | 12 | `clean-C-focal-sqrt` / `clean-C-focal-sqrt-eval` (9d5dx8rr) |

Training was stable in all three runs: training CE ended at 0.28 / 0.37 / 0.57 and validation CE reached its
minimum around epochs 9–12, rising only slightly afterwards; no memorisation as on the 30k leaky subset (train
CE 0.01).

### 9.2 Validation and test (95% CIs: 2,000 bootstrap resamples of patient groups)

| Metric | A val | B val | C val | A test | B test | C test |
|---|---|---|---|---|---|---|
| QWK | **0.797** [0.778, 0.815] | 0.792 | 0.783 | **0.785** [0.766, 0.802] | 0.783 [0.764, 0.800] | 0.782 [0.764, 0.799] |
| Balanced accuracy | 0.542 [0.516, 0.569] | 0.574 | **0.577** | 0.538 [0.510, 0.566] | 0.570 [0.542, 0.600] | **0.571** [0.544, 0.599] |
| Cohen's kappa | **0.652** | 0.616 | 0.607 | **0.631** [0.610, 0.650] | 0.601 [0.581, 0.621] | 0.599 [0.579, 0.618] |
| Macro F1 | 0.588 | **0.589** | 0.586 | 0.577 | **0.584** | 0.574 |
| Macro AUROC | **0.903** | 0.899 | 0.892 | **0.898** | 0.892 | 0.890 |
| Accuracy | **0.875** | 0.853 | 0.851 | **0.869** | 0.847 | 0.850 |
| Referable sensitivity | — | — | — | 0.751 [0.729, 0.774] | **0.765** [0.743, 0.788] | 0.763 [0.740, 0.786] |
| Referable specificity | — | — | — | **0.972** [0.968, 0.976] | 0.966 | 0.965 |
| Referable AUROC | — | — | — | 0.945 | **0.946** | 0.941 |
| ECE after scaling (T) | — | — | — | **0.016** (T = 1.24) | 0.038 (T = 0.99) | 0.060 (T = 0.46) |
| Recall grade 0–4 (test) | | | | 0.97 / 0.10 / 0.68 / 0.32 / 0.62 | 0.94 / 0.19 / 0.67 / 0.43 / 0.63 | 0.95 / 0.15 / 0.64 / 0.47 / 0.65 |

Paired differences (same resampled groups for every model; `scripts/compare_runs.py`):

| Difference | QWK val | QWK test | Balanced acc. test | Kappa test | Referable sens. test |
|---|---|---|---|---|---|
| B − A | −0.005 [−0.016, +0.006] | −0.003 [−0.014, +0.008] | **+0.033** [+0.011, +0.054] | **−0.030** [−0.044, −0.016] | **+0.014** [+0.001, +0.028] |
| C − A | **−0.015** [−0.028, −0.002] | −0.004 [−0.017, +0.009] | **+0.033** [+0.009, +0.056] | **−0.032** [−0.047, −0.018] | +0.012 [−0.004, +0.028] |
| C − B | −0.010 [−0.021, +0.002] | −0.001 [−0.013, +0.011] | +0.000 [−0.020, +0.020] | −0.002 [−0.016, +0.011] | −0.002 [−0.016, +0.012] |

Bold differences have CIs excluding 0.

### 9.3 IDRiD external (n = 516, image-level bootstrap)

| Metric | A | B | C |
|---|---|---|---|
| QWK | 0.778 [0.734, 0.815] | 0.781 [0.735, 0.820] | 0.795 [0.755, 0.830] |
| Balanced accuracy | 0.518 [0.469, 0.571] | 0.548 [0.497, 0.599] | 0.537 [0.485, 0.592] |
| Cohen's kappa | 0.469 | **0.522** | 0.424 |
| Macro F1 | 0.503 | **0.558** | 0.494 |
| Referable sensitivity | 0.910 [0.877, 0.939] | **0.929** [0.899, 0.956] | 0.768 [0.720, 0.813] |
| Referable specificity | 0.907 [0.865, 0.946] | 0.777 [0.715, 0.834] | **0.985** [0.965, 1.000] |
| Referable AUROC | **0.973** | 0.967 | 0.965 |
| ECE after scaling | 0.221 | 0.173 | 0.259 |
| Recall grade 0–4 | 0.76 / 0.48 / 0.82 / 0.20 / 0.32 | 0.70 / 0.24 / 0.83 / 0.42 / 0.55 | 0.70 / 0.64 / 0.44 / 0.55 / 0.35 |

Paired (B − A): kappa +0.053 [+0.006, +0.101], macro F1 +0.056 [+0.011, +0.102]; (C − A): referable sensitivity
−0.142 [−0.179, −0.104], because C moves IDRiD Moderate NPDR images to Mild (grade-2 recall 0.44 vs 0.82).

### 9.4 Interpretation

1. **The leaky split overstated the task.** Balanced accuracy drops from 0.694 (leaky val, the paper's 69.6%) to
   0.54 on clean val with the same architecture, recipe and loss, and Mild NPDR recall from 0.52 (leaky test, all
   files) to 0.10–0.19, close to the 0.14–0.17 the leaky model reached on un-augmented images (§5). The clean
   estimate is consistent across cohorts: EAM test QWK 0.785 vs IDRiD 0.778 (leaky: 0.832 vs 0.765).
2. **Training on the clean data generalises better.** Run A vs the leaky-split model on IDRiD: QWK 0.778 vs
   0.765, referable sensitivity 0.910 vs 0.855 at specificity 0.907 vs 0.933, balanced accuracy 0.518 vs 0.492.
3. **Loss choice is a trade-off, not a win.** At the true 63:1 imbalance, weighted CE and focal loss trade
   grade-0 recall (0.97 → 0.94) for minority recall (Severe NPDR 0.32 → 0.43/0.47), +3.3 balanced-accuracy points
   and −3 kappa points; QWK does not separate them. Focal loss adds nothing over sqrt-weighted CE on EAM, is the
   least calibrated (T = 0.46) and shifts IDRiD Moderate→Mild, costing 14 points of referable sensitivity.
4. **Selection.** By the pre-registered rule (best val QWK) run A is selected; it is also the best calibrated.
   *(Superseded by A at 512 px, §11.)*
   If the deployment goal is minority-grade recall (balanced accuracy, Severe NPDR), B is the better choice:
   same QWK, +3.3 balanced accuracy, +1.4 referable sensitivity on EAM test, better IDRiD kappa/F1, at lower
   IDRiD referable specificity (0.78).
5. **Mild NPDR is the hard grade.** Recall 0.10–0.19 on EAM for every loss (0.24–0.64 on IDRiD): one-grade
   confusions with No DR dominate, which QWK penalises little and unweighted kappa fully.

## 10. Decision-rule tuning on run A (2026-12-06)

**Question.** Can run A (unweighted CE) reach run B's minority-grade recall by changing only how a grade is
read from its outputs, without retraining, and what does it cost?

**Method** (`src/decision.py`, `scripts/tune_decision.py`). Every rule was fitted on clean val only, then scored
once on clean test (2,000 bootstrap resamples of 4,660 patient groups) and IDRiD (516 images), paired against
A's and B's plain argmax.

| Rule | What it does | Fitted values |
|---|---|---|
| argmax | default: the most probable grade | — |
| logit adjustment, τ = 1 | add −log(train prior) to log-probabilities (Menon et al., 2021); Bayes rule for balanced accuracy | offsets 0 / 2.76 / 1.56 / 4.15 / 3.45 |
| offsets, max balanced accuracy | per-grade offsets maximising val balanced accuracy | 0 / 2.55 / 0 / 1.95 / 2.20 |
| offsets, balanced accuracy with kappa kept | as above, subject to val kappa ≥ argmax kappa − 0.01 | 0 / 0.85 / 0 / 0.55 / 1.00 |
| offsets, max kappa | per-grade offsets maximising val unweighted kappa | 0 / 0.05 / 0.20 / −0.20 / 0.20 |
| ordinal thresholds, max QWK | thresholds on the expected grade Σ k·p_k maximising val QWK | 0.40 / 1.30 / 2.07 / 3.09 |

**Clean test** (n = 8,871; differences vs A argmax with paired 95% CIs):

| Rule | QWK | Kappa | Balanced acc. | Accuracy | Ref. sens. / spec. | Recall grade 0–4 |
|---|---|---|---|---|---|---|
| A argmax | 0.785 | 0.631 | 0.538 | 0.869 | 0.751 / 0.972 | 0.97 / 0.10 / 0.68 / 0.32 / 0.62 |
| A logit adjustment τ = 1 | 0.740 (−0.045 [−0.059, −0.031]) | 0.412 (−0.219) | 0.602 (+0.065 [+0.041, +0.087]) | 0.702 | 0.739 / 0.962 | 0.75 / 0.47 / 0.54 / 0.59 / 0.66 |
| A offsets, max balanced | 0.757 (−0.028) | 0.436 (−0.195) | 0.592 (+0.054) | 0.732 | 0.649 / 0.986 | 0.81 / 0.48 / 0.46 / 0.51 / 0.69 |
| A offsets, kappa kept | 0.789 (+0.004 [−0.002, +0.010]) | 0.610 (−0.021 [−0.029, −0.012]) | 0.554 (+0.017 [+0.003, +0.030]) | 0.856 | 0.731 / 0.976 | 0.96 / 0.18 / 0.63 / 0.34 / 0.67 |
| A offsets, max kappa | 0.788 (+0.003) | 0.635 (+0.004 [−0.000, +0.008]) | 0.533 | 0.869 | 0.761 / 0.970 | 0.97 / 0.10 / 0.69 / 0.27 / 0.63 |
| A ordinal, max QWK | **0.809** (+0.024 [+0.016, +0.032]) | 0.540 (−0.091 [−0.105, −0.077]) | 0.573 (+0.035 [+0.008, +0.062]) | 0.817 | 0.730 / 0.977 | 0.93 / 0.21 / 0.50 / 0.59 / 0.63 |
| B argmax (reference) | 0.782 | 0.601 | 0.570 | 0.847 | 0.765 / 0.966 | 0.94 / 0.19 / 0.67 / 0.42 / 0.63 |

**IDRiD** (n = 516): ordinal max-QWK thresholds raise QWK from 0.778 to **0.821** (+0.043 [+0.026, +0.062]) and
referable sensitivity from 0.910 to 0.926 (specificity 0.907 → 0.876). Kappa-kept offsets give QWK 0.792
(+0.014 [+0.002, +0.027]) at unchanged sensitivity and higher specificity (0.928). Logit adjustment τ = 1 raises
balanced accuracy by 4.3 points [+0.4, +8.7]. Full numbers: `models/clean_v1_decision/decision_rules.json`.

**Findings**

1. **No free lunch.** Every rule moves A along a trade-off between agreement on the common grade (kappa,
   accuracy, No-DR recall) and recall of the rare grades. Logit adjustment buys +6.5 balanced-accuracy points by
   calling a quarter of the No-DR eyes Mild (No-DR recall 0.97 → 0.75), and loses 22 kappa points.
2. **A with tuned offsets is statistically indistinguishable from B.** The kappa-kept rule lands between A and
   B: vs B, kappa +0.010 [−0.004, +0.023] and balanced accuracy −0.016 [−0.038, +0.004]. Most of what the sqrt
   class weights did in training is reproducible after training, on the same trade-off curve; B keeps a small,
   significant edge in referable sensitivity (+0.034 [+0.020, +0.049]).
3. **QWK can be optimised directly, and the gain transfers to IDRiD** (+0.024 test, +0.043 IDRiD), but by
   pushing predictions toward the middle grades: accuracy 0.869 → 0.817, kappa −0.09, Moderate NPDR recall
   0.68 → 0.50. It is a better QWK, not a better classifier. Reported as a separate operating point, not as the
   headline number.
4. **Argmax is already kappa-optimal** (max-kappa offsets are within ±0.2 of zero and change nothing), which is
   consistent with A being well calibrated on EAM (T = 1.24, ECE 0.016).
5. **Mild NPDR is the limit.** Even the rule that maximises balanced accuracy only gets Mild recall to 0.48, at
   the cost of No-DR recall 0.81 and Moderate recall 0.46. The information is not in A's outputs. This supports
   the 512 px experiment (§8, step 2) rather than more threshold tuning.

**Decision.** Keep plain argmax as the reported default for A (pre-registered). Report the ordinal max-QWK rule as
a QWK-optimised operating point and the kappa-kept offsets as the balanced operating point, each labelled as
post-hoc. Rules were selected on val; test and IDRiD were scored once.

## 11. Run A at 512 px (2026-12-06)

**Run status (clean split v1, as of 2026-12-06).**

| Run | Epochs done | Best epoch | Val QWK | Test QWK | IDRiD QWK | Status |
|---|---|---|---|---|---|---|
| A, CE, 256 px | 15 / 15 | 13 | 0.797 | 0.785 | 0.778 | finished, evaluated |
| B, sqrt-weighted CE, 256 px | 15 / 15 | 13 | 0.792 | 0.783 | 0.781 | finished, evaluated |
| C, focal + sqrt, 256 px | 15 / 15 | 12 | 0.783 | 0.782 | 0.795 | finished, evaluated |
| **A, CE, 512 px** | 13 / 15 | 11 | **0.819** | **0.808** | **0.815** | interrupted in epoch 14, epoch 11 evaluated; **selected** |
| A, CE, 512 px, 30 epochs | 30 / 30 | 24 | 0.817 | 0.812 | 0.780 | finished, evaluated; not selected (§12) |

Val QWK as recomputed by `scripts/compare_runs.py` (fp32); the training log reports 0.821 for the 512 px
epoch 11 (bf16 autocast during validation). The two earlier runs on the leaky split (`swinv2_dr_ce`,
`swinv2_dr_ce_sqrt`) are not comparable and are left out.

**Setup.** Run A's recipe with `--image-size 512` (batch 32 × grad-accum 8, so the effective batch stays 256;
~11 min/epoch, peak 17.7 GB on the RTX 4090). Resolution is the only change. W&B: `clean-A-ce-512` (zi4vcm59) /
`clean-A-ce-512-eval` (gkjhqo9k).

**Interrupted run.** The run stopped 36% into epoch 14 of 15 (02:49; no error in the log, and the machine
had restarted by the next morning, so the process was killed rather than crashed). Epochs 1–13 completed; the best checkpoint is **epoch 11** (val QWK 0.821; epochs 12–13: 0.817, 0.819).
It was evaluated as is, not restarted: the checkpoint held only the weights (no optimizer, schedule or RNG
state), so a restart would have been a different run, and at epoch 12 of the cosine schedule the learning rate
is ~20% of its peak (run A gained 0.004 val QWK from epoch 11 to its best). The comparison is therefore
conservative for 512 px: 11 epochs vs A's 13. Training now saves a resumable state every epoch (`--resume`,
GPU guide §4).

**Clean test** (n = 8,871, 4,660 patient groups; 95% CIs from 2,000 group resamples; paired differences from
`scripts/compare_runs.py`, same resamples for both models):

| Metric | A 256 px | A 512 px | 512 − 256 (paired) |
|---|---|---|---|
| QWK | 0.785 [0.766, 0.802] | **0.808** [0.791, 0.825] | **+0.024** [+0.011, +0.036] |
| Cohen's kappa | 0.631 [0.610, 0.650] | **0.670** [0.650, 0.689] | **+0.039** [+0.025, +0.053] |
| Balanced accuracy | 0.538 [0.510, 0.566] | **0.562** [0.534, 0.591] | **+0.024** [+0.004, +0.045] |
| Macro F1 | 0.577 | **0.601** | **+0.024** [+0.001, +0.048] |
| Macro AUROC | 0.898 | **0.915** | |
| Accuracy | 0.869 | **0.879** | |
| Referable sensitivity | 0.751 [0.729, 0.774] | **0.813** [0.792, 0.833] | **+0.062** [+0.046, +0.078] |
| Referable specificity | **0.972** [0.968, 0.976] | 0.961 [0.956, 0.966] | |
| Referable AUROC | 0.945 | **0.956** | |
| ECE after scaling (T) | 0.016 (T = 1.24) | **0.013** (T = 1.05) | |
| Recall grade 0–4 | 0.97 / 0.10 / 0.68 / 0.32 / 0.62 | 0.97 / 0.11 / 0.76 / 0.35 / 0.62 | |

Validation (same comparison): QWK 0.797 → 0.819 (+0.021 [+0.010, +0.034]), kappa +0.032 [+0.019, +0.046],
balanced accuracy −0.007 [−0.025, +0.013]. Against B on test: QWK +0.026 [+0.013, +0.039], kappa +0.070
[+0.053, +0.084], balanced accuracy −0.008 [−0.032, +0.013]: on test, B's minority-recall advantage is gone,
but on val B keeps it (balanced accuracy −0.039 [−0.059, −0.017] for A at 512 px).

**IDRiD external** (n = 516): QWK 0.778 → **0.815** [0.780, 0.845] (+0.036 [+0.004, +0.074]); kappa 0.469 →
0.492; balanced accuracy 0.518 → 0.543; referable sensitivity 0.910 → 0.898 at specificity 0.907 → **0.943**;
referable AUROC 0.973 → 0.977; ECE after scaling 0.221 → 0.161. Recall grade 0–4: 0.77 / 0.52 / 0.80 / 0.22 / 0.40.

**Findings**

1. **Resolution is the largest single gain so far**, larger than any loss or decision rule, and it improves
   agreement and minority recall together instead of trading one for the other (§9.4, §10).
2. **The gain is not where it was expected.** Mild NPDR recall stays at 0.11 on EAM test; the improvement is in
   Moderate NPDR (0.68 → 0.76, mostly fewer Moderate → No DR errors) and referable sensitivity (+6 points). On
   IDRiD, whose photos are 4288 px, Mild recall moves 0.48 → 0.52 (within noise). Mild NPDR at ~600 px EAM
   source resolution may be near the limit of what the labels and images support.
3. **Better calibrated**: T = 1.05 (vs 1.24) and lower IDRiD ECE (0.161 vs 0.221). Cost: training is ~4.2×
   slower per epoch (654 s vs 156 s). Single-image inference p50 was 10.8 ms on the RTX 4090 (256 px model:
   14.7 ms in its own evaluation run); at batch size 1 the GPU is not saturated, so this is not a throughput
   comparison.
4. **Selection.** By the pre-registered rule (best val QWK), A at 512 px replaces A at 256 px. The 256 px
   runs are reported next to it, not replaced by it (the paper does not state an input resolution).

## 12. Run A at 512 px for 30 epochs (2026-12-06)

**Setup.** As `clean-A-ce-512` (§11) with `--epochs 30 --patience 0`; plan and decision rule in §8, step 3.
Ran uninterrupted in 5.5 h (14:59–20:29). W&B: `clean-A-ce-512-e30` (dy61zsne) / `clean-A-ce-512-e30-eval`
(jsdh179a).

**Learning curve.** Validation CE reached its minimum at epoch 13 (0.386) and rose to 0.561 by epoch 30 while
training CE fell from 0.38 to 0.15: the model overfits for the last 17 epochs. Validation QWK was noisy
(0.78–0.81) up to epoch 18, then flat at 0.809–0.816 for epochs 19–30, through the whole annealing phase. Best
checkpoint: epoch 24 (val QWK 0.816; 0.817 in fp32).

**Decision (pre-registered, clean val, paired patient-group bootstrap):** val QWK 30 − 15 epochs = **−0.002
[−0.014, +0.009]**, CI includes 0 → **15 epochs stays**; A at 512 px, 15 epochs (§11) remains the selected model.
Test and IDRiD were scored once, for the record:

| Metric | 512 px, 15 ep. (epoch 11) | 512 px, 30 ep. (epoch 24) | 30 − 15 (paired) |
|---|---|---|---|
| Val QWK | 0.819 | 0.817 | −0.002 [−0.014, +0.009] |
| Val balanced accuracy | 0.535 | 0.576 | **+0.041** [+0.018, +0.065] |
| Val kappa | 0.684 | 0.664 | **−0.020** [−0.033, −0.006] |
| Test QWK | 0.808 [0.791, 0.825] | 0.812 [0.796, 0.827] | +0.003 [−0.008, +0.015] |
| Test kappa | 0.670 | 0.653 | **−0.017** [−0.030, −0.003] |
| Test balanced accuracy | 0.562 | 0.578 | +0.016 [−0.008, +0.039] |
| Test referable sens. / spec. | 0.813 / 0.961 | 0.782 / 0.970 | sens. **−0.031** [−0.045, −0.017] |
| Test recall grade 0–4 | 0.97 / 0.11 / 0.76 / 0.35 / 0.62 | 0.97 / 0.16 / 0.68 / 0.42 / 0.66 | |
| Temperature / test ECE after scaling | 1.05 / 0.013 | 1.54 / 0.027 | |
| IDRiD QWK | 0.815 [0.780, 0.845] | 0.780 [0.735, 0.818] | **−0.035** [−0.071, −0.003] |
| IDRiD kappa | 0.492 | 0.442 | **−0.050** [−0.096, −0.005] |
| IDRiD referable sens. / spec. | 0.898 / 0.943 | 0.789 / 0.948 | sens. **−0.108** [−0.144, −0.076] |
| IDRiD recall grade 0–4 | 0.77 / 0.52 / 0.80 / 0.22 / 0.40 | 0.82 / 0.36 / 0.58 / 0.32 / 0.40 | |

**Findings**

1. **Not under-trained.** Doubling the schedule leaves QWK unchanged on val and test. The extra epochs fit the
   training set (CE 0.30 → 0.15) without improving ranking or agreement, so a 100-epoch run (the paper's
   setting) would not be expected to help, and on IDRiD it is likely to hurt.
2. **Longer training moves the operating point, like class weights did (§9).** Severe NPDR and Mild NPDR
   recall rise (test 0.35 → 0.42, 0.11 → 0.16) and Moderate NPDR recall falls (0.76 → 0.68), so balanced
   accuracy goes up while kappa and referable sensitivity go down. QWK does not separate the two.
3. **It generalises worse to the external cohort.** On IDRiD, Moderate NPDR recall drops from 0.80 to 0.58 and
   referable sensitivity by 11 points; calibration is also worse (T = 1.54, IDRiD ECE 0.224 vs 0.161).
   Overfitting to EAM's image characteristics shows up as domain-shift sensitivity.
4. Caveat: one seed per configuration; the val QWK difference is far inside seed noise, but the IDRiD
   referable-sensitivity loss is large (−11 points, CI excludes 0).

## 13. Paper recipe, 100 epochs (2026-12-07)

**Setup.** `--recipe paper` with no deviations (GPU guide, paper sanity checks, check 2): provided EAM
train/val folders, all 115,241 train files (incl. augmented copies), 256 px, no augmentation, unweighted CE,
AdamW 4e-4, wd 0.05, cosine with 10% warmup over 100 epochs, clip 1.0, effective batch 256, bf16, seed 42, no
early stopping, checkpoint = best val balanced accuracy. Check 1 (dataset version) passed 12/12 beforehand.
Ran uninterrupted in 7.0 h (~252 s/epoch). W&B: `paper-recipe-e100` (piq23cu7) / `paper-recipe-e100-eval`
(wq00ygug). Only the selected checkpoint (epoch 4) is saved; epochs 91 and 100 have validation metrics only.

**Learning curve (EAM val, all 14,227 files; "orig" = the 9,237 original photos).**

| Epochs | LR phase | Train CE | Val CE | Val bal. acc mean (SD) | Val bal. acc max | Val QWK | Orig bal. acc |
|---|---|---|---|---|---|---|---|
| 1–10 | warm-up | 0.90 → 0.24 | 0.57 (ep 2) → 0.83 | 0.679 (0.027) | **0.709** (ep 4) | 0.79–0.86 | 0.518 |
| 11–30 | peak, cosine | 0.22 → 0.06 | 0.8 → 1.2 | 0.664 (0.015) | 0.691 | 0.81–0.85 | 0.507 |
| 31–60 | cosine | 0.05 → 0.012 | 1.2 → 1.7 | 0.654 (0.014) | 0.677 | 0.83–0.85 | 0.504 |
| 61–100 | annealing | 0.012 → 0.0009 | 1.7 → 2.84 | 0.662 (0.010) | 0.679 (ep 91) | 0.84–0.86 | 0.506 |

Validation CE is lowest at epoch 2 and rises 5× while training accuracy reaches 99.97%: the full training
folder is memorised, as the 30k subset was (§4.2). Val QWK is flat (0.856 at epoch 2, 0.857 at epoch 100), and so
is originals-only balanced accuracy (~0.51). Only 3 of 100 epochs (3, 4, 6, all in warm-up) exceed the paper's
69.61%.

**Check 2: paper match (EAM val, all files, epoch chosen on val as in the paper).**

| Selection rule | Epoch | Val bal. acc | Gap to 69.61% | Val acc | Macro F1 | Macro AUROC | QWK | Orig bal. acc |
|---|---|---|---|---|---|---|---|---|
| Best balanced accuracy (saved checkpoint) | 4 | **70.88%** | +1.3 pp | 76.6% | 0.695 | 0.928 | 0.849 | 56.5% |
| Best standard accuracy | 91 | **67.86%** | −1.7 pp | 80.1% | 0.711 | 0.920 | 0.857 | 52.1% |
| Paper SwinV2-tiny | — | 69.61% | — | — | 0.702 | 0.920 | — | — |
| Leaky run 1 (30k subset, 15 ep., best QWK, §4) | 13 | 69.43% | −0.2 pp | 78.7% | 0.709 | 0.923 | 0.847 | 52.4% |

Both selection rules land within the ±2 pp tolerance, and the paper's 69.61% sits between them. The epoch-to-epoch
SD of val balanced accuracy (1.0–2.7 pp) is as large as the gap to the paper, so the best-epoch number depends
on which noisy epoch is picked; 4× more data and 6.7× more epochs did not move it beyond that noise.

**Check 3: shortcut test** (`scripts/shortcut_test.py`, balanced accuracy / QWK; recall grade 0–4).

| Subset | Paper recipe, epoch 4 | Leaky run 1 (§4) |
|---|---|---|
| Val, all (n = 14,227) | 0.708 / 0.848 · 0.88 / 0.65 / 0.68 / 0.79 / 0.55 | 0.694 / 0.847 · 0.95 / 0.65 / 0.60 / 0.55 / 0.72 |
| Val, originals (9,237) | 0.567 / 0.722 · 0.88 / **0.17** / 0.63 / 0.72 / 0.44 | 0.524 / 0.731 · 0.95 / 0.14 / 0.55 / 0.38 / 0.59 |
| Val, augmented copies (4,990) | 0.725 / 0.773 · — / 0.81 / 0.72 / 0.80 / 0.57 | 0.696 / 0.742 · — / 0.83 / 0.65 / 0.57 / 0.74 |
| Test, all (14,201) | 0.598 / 0.826 · 0.89 / 0.44 / 0.35 / 0.73 / 0.58 | 0.596 / 0.832 · 0.96 / 0.52 / 0.28 / 0.46 / 0.76 |
| Test, originals (9,252) | 0.560 / 0.728 · 0.89 / **0.14** / 0.66 / 0.65 / 0.47 | 0.525 / 0.729 · 0.96 / 0.17 / 0.52 / 0.35 / 0.62 |
| Test, augmented copies (4,949) | 0.482 / 0.690 · — / 0.54 / **0.03** / 0.75 / 0.61 | 0.485 / 0.709 · — / 0.64 / 0.04 / 0.47 / 0.79 |
| All → originals, val / test | −14.1 / −3.8 pp | −17.0 / −7.1 pp |

The shortcut is unchanged by the full recipe: augmented val copies score higher than originals (0.725 vs 0.567),
grade 0 is never augmented, and augmented Moderate NPDR test copies (`-HBF`, a grade-3 augmentation type in
train) are recognised 3% of the time. Mild NPDR on real photos stays at 0.14–0.17. Val and test agree only on
originals (0.567 vs 0.560); on all files val overstates test by 11 points.

**Held-out cohorts** (evaluate_model; 95% CIs from 2,000 image resamples; temperature fitted on provided val).
EAM test here is the provided folder, which leaks patients and photos from train (§1); the clean models are
scored on the clean test split, a different set. IDRiD is the only cohort common to all models.

| Metric | Leaky run 1 (30k, 15 ep.) | **Paper recipe (epoch 4)** | Clean A 256 px (§9) | Clean A 512 px, selected (§11) |
|---|---|---|---|---|
| EAM test QWK | 0.832 [0.825, 0.839] | 0.826 [0.820, 0.833] | 0.785 (clean test) | 0.808 (clean test) |
| EAM test balanced acc. | 0.596 | 0.598 [0.589, 0.608] | 0.538 | 0.562 |
| EAM test kappa | 0.559 | 0.527 [0.517, 0.537] | 0.631 | 0.670 |
| EAM test referable sens. / spec. | 0.680 / 0.949 | 0.809 / **0.878** | 0.751 / 0.972 | 0.813 / 0.961 |
| Temperature / EAM test ECE | 4.17 / 0.088 | 1.26 / 0.066 | 1.24 / 0.016 | 1.05 / 0.013 |
| **IDRiD QWK** | 0.765 [0.720, 0.803] | **0.716** [0.667, 0.756] | 0.778 [0.734, 0.815] | **0.815** [0.780, 0.845] |
| IDRiD balanced acc. | 0.492 | **0.427** [0.387, 0.468] | 0.518 | 0.543 |
| IDRiD kappa / macro F1 | 0.411 / 0.475 | 0.410 / 0.435 | 0.469 / 0.502 | 0.492 / 0.524 |
| IDRiD referable sens. / spec. | 0.855 / 0.933 | 0.923 / **0.777** | 0.910 / 0.907 | 0.898 / 0.943 |
| IDRiD referable AUROC | 0.954 | 0.961 | 0.973 | 0.977 |
| IDRiD recall grade 0–4 | 0.67 / 0.44 / 0.68 / 0.25 / 0.42 | 0.70 / **0.08** / 0.78 / 0.39 / 0.19 | 0.76 / 0.48 / 0.82 / 0.20 / 0.32 | 0.77 / 0.52 / 0.80 / 0.22 / 0.40 |

**Findings**

1. **Reproduction succeeded.** With the paper's data, recipe and metric (balanced accuracy), we land within
   ±2 pp of 69.61% under either selection rule (70.9% / 67.9%). Our pipeline is not the reason the clean-split
   numbers are lower.
2. **The published number holds on the provided validation folder, which contains the augmented copies.** The
   same checkpoint drops 11 points from val to the
   provided test folder (70.8% → 59.8%) and 14 points to the original photos of val (56.7%). Val and test agree
   only on originals. This is a property of the public dataset version (offline-augmented copies, 36% of files,
   whose augmentation type differs by grade and folder), not of the benchmark's method.
3. **The 100-epoch schedule adds nothing.** The best checkpoint is from the warm-up (epoch 4, LR at 40% of
   peak). Afterwards the model memorises the 115k training files and every EAM val metric is flat or slightly
   lower; this matches the 30-epoch result on the clean split (§12).
4. **Full data + 100 epochs vs the 30k / 15-epoch leaky run.** Same EAM QWK (test 0.826 vs 0.832), slightly
   higher balanced accuracy on originals (+3.5 pp test), lower kappa. Selecting on balanced accuracy picks the
   epoch tilted most towards minority grades (Severe NPDR recall 0.73 vs 0.46 on test; No DR 0.89 vs 0.96;
   referable specificity 0.949 → 0.878).
5. **Worst external generalisation of all models.** IDRiD QWK 0.716, 0.10 below the selected clean model
   (non-overlapping CIs), balanced accuracy 0.43 vs 0.54. Mild NPDR collapses to 0.08 (15 of 25 predicted No DR),
   PDR to 0.19 (48 of 62 predicted Moderate/Severe), and referable specificity falls to 0.78. The leaky,
   augmentation-shortcut training data does not transfer, regardless of how long it is trained.
6. **For the presentation:** the clean-split model at 512 px (§11) remains the selected model; this run is the
   evidence that (a) our implementation reproduces the paper and (b) the gap between 69.6% and our ~54–56%
   clean balanced accuracy comes from the data split and augmentation shortcut, not from the recipe.

**Caveats.** One seed. The epoch-4 checkpoint is selected on the same val set it is reported on (as in the
paper). The provided test folder leaks patients and source photos from train, so its numbers are optimistic
even on originals. Epoch-91/100 weights were not saved, so the best-accuracy epoch has no test/IDRiD numbers.

## Artefacts

| Item | Location |
|---|---|
| Checkpoints | `models/swinv2_dr_ce` (leaky split, selected), `models/swinv2_dr_ce_sqrt`; clean split: `models/clean_v1_A_ce`, `models/clean_v1_B_ce_sqrt`, `models/clean_v1_C_focal_sqrt`, `models/clean_v1_A_ce_512` (selected, epoch 11 of an interrupted 15-epoch run), `models/clean_v1_A_ce_512_e30` (30 epochs, not selected); paper recipe: `models/paper_recipe_e100` (epoch 4 of 100; `paper_match_summary.json`, `shortcut_test.json/.png`, `eval_summary.json`) |
| Evaluation summary | `models/swinv2_dr_ce/eval_summary.json`, `calibration.json`, confusion/reliability PNGs |
| Logs | `models/logs/` (`run1_ce.log`, `run2_ce_sqrt.log`, `eval_ce.log`, `clean_{A_ce,B_ce_sqrt,C_focal_sqrt}.log`, `clean_eval_*.log`, `paper_recipe_e100*.log`) |
| Paired comparison | `models/clean_v1_comparison/paired.json` (loss options), `models/clean_v1_resolution/paired.json` (A, B, A 512 px 15 and 30 epochs) (`scripts/compare_runs.py`) |
| Decision rules | `models/clean_v1_decision/decision_rules.json` (`scripts/tune_decision.py`) |
| W&B project `dr-grading-swinv2` | runs `ce-unweighted` (u1h21b9m), `ce-sqrt-weights` (ky6acpyp), `ce-unweighted-eval` (becfqzw1) |
| Decision log | `docs/llm_prompts_log.md` entries 012–021 |
