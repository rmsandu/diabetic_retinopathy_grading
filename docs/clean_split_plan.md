# Plan: Pre-processing for a Clean EAM Split

Status: **Steps 1–7 implemented** (`src/clean_split.py`, `scripts/build_clean_split.py`, frozen files in `data/splits/`, split v1 built 2026-12-05); Step 8 (training: `--loss focal`, `--split-manifest`, `src/losses.py`) implemented and runs A/B/C started 2026-12-05. Decided: 80/10/10 split, synthetic frozen IDs, three loss options (A/B/C). Numbers below come from the local EAM copy
(`data/eam/augmented_resized_V2`, 143,669 files). Background and the issues this fixes are in
[`results_summary.md`](results_summary.md) §1, §5 and §6.

## 1. Why

The provided EAM train/val/test folders cannot give trustworthy metrics:

| Problem | Evidence | Effect |
|---|---|---|
| Offline-augmented copies in every split | 51,318 of 143,669 files (36%) | Val/test count the same photo several times; CIs too narrow |
| Augmentation type depends on grade and split | Train grade 2 = `-ALL`; test grade 2 = `-HBF`, a grade-3 type in train | Shortcut learning: augmented grade-2 test recall 0.04 vs 0.52 on originals |
| Grade 0 never augmented | 0 augmented grade-0 files | "Looks augmented" ⇒ "not grade 0" |
| Same photo in several splits | 1,226 source photos (APTOS `GF` variants) | Direct train→test leakage |
| Same patient in several splits | 14,229 of 43,550 EyePACS patients | Fellow-eye leakage (eyes of one patient are correlated) |
| Split not stratified | Mild 16.0% train vs 12.9% val; PDR 8.2% vs 10.3% | Class mix differs between splits |
| 30k-file subsample used so far | 26% of training files, incl. augmented copies | Under-uses ~71k unique training photos |

## 2. Principles

1. **One image per photograph.** Evaluate and train on un-augmented originals only; augmentation happens on the
   fly during training, identically for every grade.
2. **Split by group, not by file.** A group is everything that must stay together: all versions of a photo,
   and for EyePACS both eyes of a patient.
3. **Stratify by grade** so every split has the same class mix.
4. **Deterministic and auditable.** The split is a versioned manifest (CSV) produced by a seeded script with
   tests; training and evaluation read the manifest instead of the folder layout.
5. **IDRiD stays external.** No EAM image that duplicates an IDRiD image may enter training.
6. **Frozen synthetic IDs.** Every photo gets a synthetic `image_id` and every patient a synthetic `patient_id`
   (APTOS included) exactly once; IDs are never renumbered or reused, and all splits refer to them.

## 3. Steps

### Step 1 — Inventory and filename parsing

Parse every file name with one regex:

```
^(?P<gf_prefix>GF-)?(?P<source_id>.+?)(?P<gf_suffix>-GF)?-600(?P<aug>(-[A-Za-z]+)*)\.jpg$
```

| Field | Meaning | Examples |
|---|---|---|
| `source_id` | Original photo id | `11182_left` (EyePACS), `d6e26fe51dce` (APTOS) |
| `gf` | Gaussian-filtered (Ben Graham) variant of the same photo | `GF-252305189b3a-600.jpg`, `d6e26fe51dce-GF-600-FA.jpg` |
| `aug` | Offline augmentation code(s); empty = original | `-FA`, `-HB`, `-ALL`, `-FS-HFA`, `-t`, `-T` (30+ forms) |
| `source` | `EyePACS` if `^\d+_(left\|right)$`, `APTOS` if 12 hex digits | |
| `patient_id`, `eye` | EyePACS only | `11182`, `left` |

Record per file: original split folder, grade, all parsed fields, file size, MD5, image size.

**Checks (fail loudly):** every file parses (dry run: 143,669/143,669); grade identical across all versions of a
`source_id` (dry run: 0 conflicts); all images 600×600 (dry run: 99-image sample, all 600×600).

### Step 2 — One canonical image per source photo

Per `source_id`, keep the un-augmented, non-GF file; fall back to the un-augmented GF file; drop ids that only
exist as augmented copies.

| | Count |
|---|---|
| Source photos | 88,763 |
| With a plain original | 88,709 |
| Only a GF original | 1 |
| Only augmented copies (dropped, logged) | 53 |
| **Canonical images** | **88,710** |
| Grades 0 / 1 / 2 / 3 / 4 | 67,148 / 4,258 / 14,124 / 1,057 / 2,123 (75.7 / 4.8 / 15.9 / 1.2 / 2.4%) |
| By source | EyePACS 85,049, APTOS 3,661 |

Why drop the GF variant: it is a preprocessing of the same photo, not new information; keeping both would put
the same photo twice in one split (or in two splits).

### Step 3 — Synthetic, frozen image and patient IDs

APTOS has no patient information, and the source names are inconsistent between datasets (`11182_left` vs
`d6e26fe51dce`). Every source photo therefore gets a synthetic **image ID**, and every patient a synthetic
**patient ID**, once. After that the IDs are frozen: every later step, every split version and every report
refers to images and patients only by these IDs.

**ID format**

| ID | Format | Assigned to | Count (dry run) |
|---|---|---|---|
| `image_id` | `EAM-I-000001` … (6 digits, zero-padded) | every source photo, including the ones dropped in Step 2 | 88,763 |
| `patient_id` | `EAM-P-000001` … | EyePACS: one per EyePACS patient number (both eyes share it). APTOS: one **synthetic patient per photo** | 47,211 = 43,550 EyePACS + 3,661 APTOS (47,202 have at least one active image) |

- **APTOS assumption:** each APTOS photo is treated as a different patient, because the true pairing is
  unknown. This is a documented limitation: if two APTOS photos are the same person's eyes they can still land
  in different splits. Step 4 reduces the risk for photos that are actual duplicates.
- **EyePACS:** `11182_left` and `11182_right` get two `image_id`s and one `patient_id`; `eye` is recorded
  (`left`/`right`); for APTOS `eye` = `unknown`.
- The IDs carry no information about source or grade, so they can be shown in the review UI and reports without
  revealing the source dataset.

**Assignment (one time only, at registry v1)**

Sort source photos by (source, then EyePACS patient number numerically and eye, or APTOS hex id) and number them
in that order. Patient IDs are numbered in order of first appearance in the same sort. The sort only matters
once: afterwards the registry file, not the sort, is the source of truth.

**Registry file** `data/splits/eam_id_registry.csv.gz` (committed to git):

| Column | Example |
|---|---|
| `image_id` | `EAM-I-000123` |
| `patient_id` | `EAM-P-000062` |
| `source` | `EyePACS` / `APTOS` |
| `source_key` | `11182_left` / `d6e26fe51dce` |
| `eye` | `left` / `right` / `unknown` |
| `grade` | `0`–`4` |
| `canonical_file` | relative path of the chosen file |
| `pixel_md5` | MD5 of the decoded canonical image |
| `status` | `active` or `excluded:<reason>` (e.g. `excluded:augmented_only`, `excluded:idrid_duplicate`) |
| `added_in` | registry version that created the row (`v1`) |

**Freezing rules (enforced by the build script and by tests)**

1. **Append-only.** The script loads the existing registry first. Known `source_key`s keep their IDs; only
   new source photos get new, higher numbers. Existing rows are never renumbered, deleted or reused.
2. **Exclusion is a status, not a deletion.** A dropped image keeps its `image_id` with `status=excluded:…`, so
   the number is never handed to another image.
3. **Integrity check on every run.** If the grade or `pixel_md5` of a known `source_key` changes (e.g. a
   re-downloaded dataset), the script stops with an error instead of silently reassigning.
4. **Pinned hash.** The SHA-256 of every frozen file is stored in `data/splits/SHA256SUMS` and checked by a
   test; changing the registry requires an explicit version bump (`v2`) and a prompt-log entry.
5. **Splits are frozen too.** A split file (`eam_clean_v1.csv.gz`) maps `image_id` → split and is never edited; a
   different split becomes `eam_clean_v2.csv.gz`.

### Step 4 — Content-based duplicate detection

Filenames do not catch duplicates that were renamed (e.g. the same photo in two source datasets; the public
APTOS-2019 and EyePACS sets contain known duplicates, and EAM's Messidor images are not identifiable by name).

1. **Exact duplicates:** MD5 of the decoded pixels. Found 106 pairs (99 groups), all APTOS photos stored under
   two or more ids (a known APTOS-2019 issue); 4 of these groups carry different grades.
2. **Near duplicates:** cosine similarity of a **vessel-pattern descriptor**: green channel, cropped to the fundus
   disc, 128×128, high-pass (minus Gaussian blur, σ = 3), rim eroded, clipped, 64×64, unit norm. Computed for all
   88,710 canonical images and compared all-against-all on the GPU (~1 min).
   - A 64-bit perceptual hash was tried first and rejected: fundus photos look alike at low frequency, so 3 million
     pairs fell within Hamming distance 6.
   - Thresholds chosen by visual inspection of pairs per similarity band: true duplicates score ≥ 0.99, re-shots
     of the same eye around 0.7–0.8, unrelated photos sharing camera artefacts (dust spots, flare) 0.6–0.8.
   - Link threshold **0.7**: at 0.6 the artefact pairs chain unrelated photos into groups of up to 468 images; at
     0.7 the largest group has 67 images. Linking too much only keeps a few unrelated photos in the same split,
     while linking too little leaks, so the lower of the two safe thresholds was chosen.
   - Result: 857 links (106 exact, 65 near ≥ 0.9, 686 probable 0.7–0.9); 284 linked pairs have different grades.
3. Links are recorded between `image_id`s in `data/splits/eam_duplicates.csv` (`image_id_a`, `image_id_b`, kind,
   similarity, grades, decision). Patient IDs are **not** rewritten; the links are merged into `group_id` in Step 5.
   Pairs with different grades stay in one group; the file doubles as the label-noise report.
4. **IDRiD:** the same descriptor for all 516 IDRiD images; EAM photos with similarity ≥ 0.9 to an IDRiD image would
   be marked `excluded:idrid_duplicate`. Result: **0 matches**; the most similar pair scores 0.644 and is visibly
   a different eye.

### Step 5 — Grouping

`group_id` = `patient_id`, then merged across duplicate links from Step 4 (union-find). So both eyes of an
EyePACS patient, and any photos that are duplicates of each other, always land in the same split.

- 41,508 EyePACS patients have both eyes; 4,038 of them have eyes with different grades (handled by
  group-aware stratification).
- Result: 47,202 patient groups before duplicate merging, **46,716** after; largest group 67 images.

### Step 6 — Stratified group split 80/10/10 (decided)

`sklearn.model_selection.StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` on the active images
(label = grade, group = `group_id`): fold 0 → test, fold 1 → val, folds 2–9 → train.

Split v1 (`data/splits/eam_clean_v1.csv.gz`, frozen):

| Split | Images | % | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|---|---|
| train | 70,968 | 80.0 | 53,718 | 3,406 | 11,300 | 845 | 1,699 |
| val | 8,871 | 10.0 | 6,715 | 426 | 1,412 | 106 | 212 |
| test | 8,871 | 10.0 | 6,715 | 426 | 1,412 | 106 | 212 |

Verified: 0 patients, 0 groups and 0 duplicate pairs span splits; a fresh rebuild is byte-identical
(`--verify`); the build refuses to overwrite v1.

80/10/10 was chosen to match the paper. Consequence: val and test each hold only ~105 Severe NPDR images, so
Severe NPDR recall has a 95% CI of roughly ±0.09. This is reported explicitly, and IDRiD (93 Severe NPDR images)
serves as a second check on the severe grade.

### Step 7 — Manifest and loaders

- Write `data/splits/eam_clean_v1.csv`: `image_id, patient_id, group_id, grade, split`. Paths and source names
  come from the registry, so the split file itself contains only synthetic IDs. Commit both files and their
  SHA-256 hashes; images stay git-ignored.
- Add `--split-manifest` to `scripts/train_swin.py` and `scripts/evaluate_model.py` (a manifest-backed Dataset
  that joins split file + registry and replaces `ImageFolder`); keep the folder mode for reproducing the
  paper's setup.
- Log manifest name, version and hash to the W&B config; predictions and failure-mode tables use `image_id`.

### Step 8 — Training on the clean split: three loss options

Shared settings for all three runs: full clean train split (70,967 images, no `--max-train-samples`), SwinV2-tiny,
AdamW lr 4e-4, wd 0.05, cosine with 10% warmup, effective batch 256, bf16, seed 42, 15 epochs with early-stopping
patience 5, on-the-fly augmentation for every grade (`--augment light`: flips, small rotation, mild colour
jitter), checkpoint selected on clean-val QWK. Each run ≈ 2.6 min/epoch, ≈ 40 min.

Class weights computed on the clean train split (scaled to mean 1), grades 0–4:

| Scheme | Weights | Grade 3 vs grade 0 |
|---|---|---|
| `sqrt` (inverse square-root frequency) | 0.24, 0.96, 0.53, 1.92, 1.36 | 8× |
| `balanced` (inverse frequency, reference only) | 0.04, 0.68, 0.20, 2.72, 1.36 | 64× |

| Option | Loss | Purpose |
|---|---|---|
| **A** | Cross-entropy, unweighted | Paper baseline |
| **B** | Cross-entropy with `sqrt` class weights | Corrects for class frequency |
| **C** | **Focal loss, γ = 2, α = `sqrt` class weights** | For the extreme imbalance (63:1; 846 Severe NPDR vs 53,718 No DR in train) |

**Focal loss (Lin et al., 2017).** For an image with true grade *y* and predicted probability *p_y*:

  FL = −α_y · (1 − p_y)^γ · log(p_y)

- The factor (1 − p_y)^γ shrinks the loss of images the model already gets right with high confidence. With
  γ = 2, an image predicted at p_y = 0.9 contributes 1% of its cross-entropy loss; one at p_y = 0.5 contributes
  25%. Most of the 53,718 grade-0 images become "easy" quickly, so the training signal concentrates on the
  minority grades and on the hard boundaries (0↔1, 2↔3).
- α_y handles class frequency. `sqrt` weights are used rather than `balanced` (64×), because α and γ both
  up-weight rare/hard images and the combination with `balanced` would over-correct and inflate false
  referrals.
- γ = 0 and α = 1 reduce focal loss exactly to cross-entropy (option A); γ = 0 with α = `sqrt` reduces it to
  option B. This makes the three options a clean ablation.
- Focal loss changes the confidence of the outputs (typically less overconfident); temperature scaling on clean
  val is applied to all three options before comparing calibration.

Implementation:
- `--loss {ce,focal}` and `--focal-gamma` (default 2.0) in `scripts/train_swin.py`; `--class-weights` supplies α.
- Compute in float32 from `log_softmax` (stable under bf16 autocast); mean over the batch, normalised like
  weighted cross-entropy (sum of per-image losses / sum of α_y).
- `val/loss` and `train/loss` stay plain cross-entropy for comparability; the focal objective is logged as
  `*/train_objective`.

Comparison: paired bootstrap on clean val (QWK, balanced accuracy, macro F1, per-grade recall, referable
sensitivity/specificity, ECE). The choice of final model is fixed on val; then all three are evaluated once on
clean test and IDRiD. Optional if time allows: γ ∈ {1, 2, 3} for option C.

### Step 9 — Tests

- Parser: every suffix form seen in the data (table of ~30 real names) → expected `source_id`, `gf`, `aug`.
- Canonical selection: plain original preferred over GF; augmented-only photos excluded (but keep an ID).
- ID registry:
  - IDs unique and match `^EAM-I-\d{6}$` / `^EAM-P-\d{6}$`;
  - both eyes of an EyePACS patient share one `patient_id`; each APTOS photo has its own;
  - rebuilding from the same data gives a byte-identical registry;
  - adding a new photo appends a new ID without changing any existing row;
  - a changed grade or `pixel_md5` for a known `source_key` raises an error;
  - excluded rows keep their IDs; the pinned SHA-256 matches.
- Split: no `group_id`, `patient_id` or duplicate pair in more than one split; class proportions per split within
  0.5 pt of the total; same seed → byte-identical split file.
- Focal loss: γ = 0 equals (weighted) cross-entropy; with α = 1, per-image focal loss ≤ cross-entropy; an easy example
  (p_y = 0.95) is down-weighted far more than a hard one (p_y = 0.3); finite values and gradients for extreme
  logits.
- Manifest Dataset returns the right grade and `image_id` for a sample of rows.

### Step 10 — Evaluation protocol

1. Model selection on clean val only.
2. Report clean test once per model, with bootstrap CIs resampling **patients** (`patient_id`), not images.
3. Report IDRiD as the external cohort.
4. For the paper comparison, also evaluate the final model on the paper's provided val folder with balanced
   accuracy, macro F1, macro AUROC and unweighted kappa, clearly labelled as "paper protocol".

### Step 11 — Documentation

Update `results_summary.md`, the GPU guide (new commands), and `docs/llm_prompts_log.md`.

## 4. Order of work and effort

| # | Task | Estimate |
|---|---|---|
| 1 | `scripts/build_clean_split.py`: Steps 1–3 (parsing, canonical images, frozen ID registry) + tests | 2–3 h |
| 2 | Step 4 hashing (EAM + IDRiD) and duplicate report | 1–2 h (+ ~10 min compute) |
| 3 | Steps 5–7: grouping, 80/10/10 split file, manifest-backed loading in train/eval + tests | 2 h |
| 4 | Focal loss (`--loss focal`) + tests | 1 h |
| 5 | Runs A, B, C on the clean split (15 epochs each) | ~2 h GPU |
| 6 | Evaluation (clean val comparison, clean test, IDRiD, paper protocol) and write-up | 1–2 h |

## 5. Open questions

- Messidor images cannot be identified by name; the hash check (Step 4) will show whether they duplicate
  EyePACS/APTOS images.
- Should the 4,038 EyePACS patients with discordant eye grades be flagged for the label-noise analysis?
- If option C wins on val, is a γ sweep worth the extra ~2 h of GPU time?
