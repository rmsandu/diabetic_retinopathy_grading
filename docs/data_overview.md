# Data Overview: EAM and IDRiD distributions, demographics and image quality (2026-12-07)

Figures in [`reports/data_overview/`](../reports/data_overview/), reproduced by:

```bash
.venv/bin/python scripts/image_quality_scan.py      # ~1 min, 20 workers -> image_quality.csv.gz
.venv/bin/python scripts/data_overview.py           # ~20 s, figures + summary.json + flagged_images.csv
```

"Best model" = `models/clean_v1_A_ce_512` (run A, unweighted CE, 512 px, 15 epochs, clean split v1), the
model selected in [`results_summary.md`](results_summary.md) §11–12. The 30-epoch run
(`clean_v1_A_ce_512_e30`) uses exactly the same data.

---

## 1. EAM as provided: original vs augmented

![](../reports/data_overview/01_eam_provided_original_vs_augmented.png)

| Split | Files | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|---|
| train: originals | 73,862 | 55,162 | 3,700 | 12,100 | 995 | 1,905 |
| train: augmented | 41,379 | 0 | 14,770 | 12,098 | 6,941 | 7,570 |
| train: **all files** | **115,241** | 55,162 | 18,470 | 24,198 | 7,936 | 9,475 |
| val: originals | 9,237 | 6,895 | 462 | 1,510 | 125 | 245 |
| val: augmented | 4,990 | 0 | 1,378 | 1,514 | 875 | 1,223 |
| val: **all files** | **14,227** | 6,895 | 1,840 | 3,024 | 1,000 | 1,468 |
| test: originals | 9,252 | 6,896 | 465 | 1,513 | 127 | 251 |
| test: augmented | 4,949 | 0 | 1,397 | 1,486 | 851 | 1,215 |
| test: **all files** | **14,201** | 6,896 | 1,862 | 2,999 | 978 | 1,466 |
| **all: originals** | **92,351** | 68,953 | 4,627 | 15,123 | 1,247 | 2,401 |
| **all: augmented** | **51,318** | 0 | 17,545 | 15,098 | 8,667 | 10,008 |
| **all files** | **143,669** | 68,953 | 22,172 | 30,221 | 9,914 | 12,409 |

Note: "Originals" includes 8,487 un-augmented Gaussian-filtered
(`GF`) copies, as in the rest of the docs; the clean split keeps one image per photograph.

- Grade 0 is never augmented. Augmented copies per original: ×4–5 Mild, ×2 Moderate, ×8 Severe, ×5–6 PDR.
- The augmentation **type** depends on grade and split (figure 2): Moderate uses `ALL` in train/val but `HBF`
  in test, and `HBF` occurs in train only for Severe. This is the shortcut documented in `results_summary.md`.
- File-level imbalance 7:1 (No DR : rarest grade); photograph-level imbalance 55:1 (originals) to 64:1 (clean).

![](../reports/data_overview/02_eam_augmentation_types_by_grade_and_split.png)
![](../reports/data_overview/10_example_offline_augmentations.png)

## 2. EAM clean split v1: the best model's data

![](../reports/data_overview/04_eam_clean_split_best_model.png)

| Split | Images | Patients | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | EyePACS | APTOS |
|---|---|---|---|---|---|---|---|---|---|
| train | 70,968 | 37,761 | 53,718 (75.7%) | 3,406 (4.8%) | 11,300 (15.9%) | 845 (1.2%) | 1,699 (2.4%) | 68,047 | 2,921 |
| val | 8,871 | 4,720 | 6,715 | 426 | 1,412 | 106 | 212 | 8,486 | 385 |
| test | 8,871 | 4,721 | 6,715 | 426 | 1,412 | 106 | 212 | 8,516 | 355 |
| **total** | **88,710** | **47,202** | 67,148 | 4,258 | 14,124 | 1,057 | 2,123 | 85,049 | 3,661 |

Grade mix by source: EyePACS 77% / 5% / 15% / 1% / 2%; APTOS 49% / 10% / 27% / 5% / 8% (APTOS has more disease).

![](../reports/data_overview/05_eam_clean_sources_laterality_patients.png)
![](../reports/data_overview/03_grade_mix_across_cohorts.png)

## 3. IDRiD: external test set (all 516 images)

All 516 IDRiD Disease Grading images are used as the external test set; none is used for training or tuning.
IDRiD's own train/test folder split is therefore irrelevant here and is not reported.

**IDRiD has duplicates.** 6 pairs of files are byte-identical, so the 516 entries are 510 distinct
photos; 3 pairs carry different grades. One more pair (a.IDRiD_013 grade 3 / a.IDRiD_397 grade 2) is the
same eye and field with different exposure (descriptor similarity 0.90). The reported IDRiD metrics count
all 516 entries, so each duplicate photo is scored twice, once against each label.

| Kept (first) | Duplicate | Grades |
|---|---|---|
| a.IDRiD_021 | a.IDRiD_391 | 1 vs **2** |
| a.IDRiD_028 | a.IDRiD_327 | 4 vs **3** |
| a.IDRiD_045 | a.IDRiD_333 | 2 vs 2 (DME 0 vs 1) |
| a.IDRiD_073 | a.IDRiD_375 | 2 vs 2 |
| a.IDRiD_079 | a.IDRiD_279 | 1 vs 1 |
| a.IDRiD_118 | b.IDRiD_064 | 0 vs **3** |

![](../reports/data_overview/06_idrid_grade_and_dme.png)

| Images | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|
| **516** | 168 (32.6%) | 25 (4.8%) | 168 (32.6%) | 93 (18.0%) | 62 (12.0%) |

| DR grade ↓ / DME risk → | DME 0 | DME 1 | DME 2 | Total |
|---|---|---|---|---|
| 0 No DR | 168 | 0 | 0 | 168 |
| 1 Mild | 25 | 0 | 0 | 25 |
| 2 Moderate | 16 | 36 | 116 | 168 |
| 3 Severe | 6 | 7 | 80 | 93 |
| 4 PDR | 7 | 8 | 47 | 62 |
| **Total** | **222 (43.0%)** | **51 (9.9%)** | **243 (47.1%)** | **516** |

DME = risk of macular edema (0: no hard exudates, 1: exudates more than one disc diameter from the macula
centre, 2: within one disc diameter). IDRiD is enriched for referable DR (63% grade ≥ 2 vs 20% in EAM clean
test); Mild NPDR has only 25 images, so Mild recall on IDRiD has a wide confidence interval.

![](../reports/data_overview/11_example_images_per_grade.png)

## 4. Patient age and other demographics: not available

No age statistics can be produced, for either dataset:

| Dataset | Age | Sex | Ethnicity | Patient id | What is known |
|---|---|---|---|---|---|
| EyePACS (in EAM) | no | no | no | yes (in file name: `<patient>_<left/right>`) | US screening programme, many cameras; laterality |
| APTOS 2019 (in EAM) | no | no | no | no | Aravind Eye Hospital, India |
| IDRiD | no | no | no | no | One clinic in Nanded, India; one camera (4288×2848) |

The public releases contain only the image, the grade (and for IDRiD the DME grade). Any age chart would have to
be invented, so none was made. The demographic-like fields that exist are shown in figure 5: source dataset
per split, laterality (42,525 left / 42,524 right EyePACS images), and patients with one or both eyes (41,508
EyePACS patients with both eyes, 2,033 with one). If age matters for the presentation, it is a stated
limitation of the data, shared with the reference paper.

### 4.1 IDRiD metadata table (synthetic patient id and age)

`data/splits/idrid/idrid_metadata_synthetic_v1.csv` (516 rows, frozen with `SHA256SUMS`), built by
`scripts/build_idrid_metadata.py` (`--verify` rebuilds it and checks it byte for byte):

| Column | Source | Notes |
|---|---|---|
| `image_id` | assigned | `IDRID-I-0001`…`0516`, sorted by folder then file name; needed because file names repeat across the two folders |
| `patient_id` | **synthetic** | `IDRID-P-0001`…; one patient per image, since the true pairing is unknown |
| `eye` | **derived from the image** | optic-disc side (right of the image = right eye), cross-checked with the macula; all 516 reviewed on contact sheets, 4 detector errors corrected by hand (`eye_method = manual_review`). 265 left / 251 right |
| `age` | **synthetic** | Normal(55, 10) clipped to 25–80, seed 42, independent of grade (mean 54.8, median 55) |
| `source_folder`, `source_image` | IDRiD | mapping back to the original file |
| `dr_grade`, `dme_risk` | IDRiD | ground truth |
| `patient_id_synthetic`, `age_synthetic` | flags | always `True`, so the synthetic columns cannot be mistaken for data |

The synthetic ages are for demos and pipeline tests only; they are not IDRiD demographics and must not be
reported or analysed as such.

## 5. Unusable and poor-quality images

**Correction:** the "black" and "noise" images mentioned earlier were not dataset images. They are the two
synthetic sanity probes in `scripts/evaluate_model.py` (an all-black 256×256 image and Gaussian noise), used to
check that the model reports low confidence on out-of-distribution input. The scan below is the first check of
the real images.

**Method** (`scripts/image_quality_scan.py`). Every EAM clean-split image (88,710) and every IDRiD image (516) is
cropped to the fundus, resized to 512 px, and measured: mean brightness of the disc, green-channel contrast,
share of saturated pixels, sharpness (Laplacian variance) and pixel noise (Immerkaer estimate). Thresholds were
set by viewing contact sheets of the images sorted by each measure.

**These are the app's quality gate.** Measures and rules live in one module, `src/quality_gate.py`. The API and
the batch scorer run it **before the model**, and this report applies the same rules to the dataset. The gate is
deliberately lenient. Only two kinds of image are **refused**: the model does not run, and no grade or
probabilities are returned. Every other flag only adds a warning to a normal grade.

| Tier | Flag | Rule | Meaning |
|---|---|---|---|
| **unusable** (refused) | black | mean brightness < 18 or green std < 1.5 | black / near-black frame, no retina visible |
| **unusable** (refused) | noisy | pixel noise ≥ 8 at 512 px | photo buried in noise, no retinal detail readable |
| poor (graded) | noisy_warning | pixel noise 3–8 at 512 px | grainy; the model already grades such photos too low (no real photo reaches 3) |
| poor (graded) | washed_out | ≥ 60% of the disc saturated | white or flare-filled frame |
| poor (graded) | very_dark | mean brightness 18–22 | retina barely visible; some could be graded after brightening |
| poor (graded) | overexposed | 25–60% of the disc saturated | part of the retina hidden by flare |
| poor (graded) | blurry | Laplacian variance < 16 | out of focus or hazy (media opacity) |

These are heuristics, not a validated gradability model. The black tier was checked image by image; the "poor"
tier includes borderline images that an ophthalmologist might still grade. Washed-out frames were "unusable"
in the first version of this report. They are now graded, with a warning, to keep the demo gate as lenient as
possible.

**Why a noise threshold of 8.** No real photo comes close: the noisiest of all 89,226 images scores 2.8 (median
0.4 EAM, 0.9 IDRiD; figure 7, right). To check what the model does with noisy input, Gaussian noise was added to
80 IDRiD photos (16 per grade, resized to 1024 px, JPEG):

| Added noise σ | 0 | 10 | 20 | 30 | 40 | 60 | 80 | 150 |
|---|---|---|---|---|---|---|---|---|
| Measured noise (median) | 0.5 | 3.5 | 6.7 | 9.8 | 12.8 | 17.8 | 21.9 | 30.4 |
| Same grade as without noise | 100% | 70% | 61% | 53% | 40% | 26% | 23% | 23% |
| Mean predicted grade | 1.69 | 1.56 | 1.33 | 1.10 | 0.75 | 0.08 | 0 | 0 |
| Median confidence | 74% | 83% | 83% | 87% | 89% | 96% | 98% | 98% |

The model does not become unsure as the image degrades. It drifts towards No DR and becomes **more** confident:
from noise ≈ 14 upward every photo, PDR included, is called No DR at 96–98%. The threshold of 8 sits at about 3×
the noisiest real photo. Below it, all images are graded; from noise 3 they carry a `noisy_warning`.
The full test on all 510 distinct IDRiD photos, with per-grade results, hypotheses and options, and the same
test for blur and darkening, is in [`docs/noise_failure_mode.md`](noise_failure_mode.md).

![](../reports/data_overview/08_unusable_images_per_cohort.png)

| Cohort | n | Unusable | Poor | Total flagged |
|---|---|---|---|---|
| EAM clean train | 70,968 | 21 (black) | 195 (incl. 15 washed out) | 216 (0.30%) |
| EAM clean val | 8,871 | 4 (black) | 22 (incl. 2 washed out) | 26 (0.29%) |
| **EAM clean test** | **8,871** | **2** (black) | **19** (10 very dark, 4 over-exposed, 5 blurry) | **21 (0.24%)** |
| **IDRiD (all, external test)** | **516** | **0** | **0** | **0** |

Per-image list with measures, label and the best model's prediction: `reports/data_overview/flagged_images.csv`.

**EAM clean test (21 images)** — all shown in figure 12:

| Flag | Image ids (label) |
|---|---|
| unusable · black | EAM-I-006636 (0), EAM-I-013687 (0) |
| poor · very dark | EAM-I-006477 (2), EAM-I-012756 (0), EAM-I-033028 (2), EAM-I-034411 (3), EAM-I-044895 (0), EAM-I-048397 (2), EAM-I-055277 (2), EAM-I-074053 (0), EAM-I-078744 (0), EAM-I-078745 (0) |
| poor · over-exposed | EAM-I-005690 (0), EAM-I-006902 (0), EAM-I-038948 (0), EAM-I-045210 (0) |
| poor · blurry | EAM-I-001310 (2), EAM-I-001695 (2), EAM-I-005669 (0), EAM-I-013943 (2), EAM-I-075110 (4) |

![](../reports/data_overview/12_flagged_eam_test.png)

**IDRiD: no unusable or poor images.** Its darkest image of all 516 (brightness 36)
and least sharp (Laplacian variance 48) are well clear of every threshold, and visually gradable (figure 14).

![](../reports/data_overview/14_idrid_lowest_quality.png)

**What this means for the model**

1. The effect on metrics is negligible: 21 of 8,871 test images (0.24%), 2 truly unusable. No image in any
   cohort is flagged noisy.
2. The labels on unusable images are noise. Of the 27 black EAM frames, 4 carry a disease grade (3 Moderate,
   1 PDR); 4 of the 17 washed-out frames are labelled Moderate. See figure 9.
3. **The model does not say "I cannot see".** On all 27 black frames the best model predicts No DR, with median
   confidence 78%; only 3 fall under the app's uncertainty rule (top-1 < 65% or margin < 15%). It also calls all
   17 washed-out frames No DR. This matches the synthetic probes in this model's `eval_summary.json`: the black
   image gets No DR at 71% and the noise image No DR at 98%, neither flagged as uncertain. This is why the app
   checks quality first: a black or noise-buried photo is returned as "ungradable, retake the photo" without
   reaching the model, instead of a silent No DR.

**Demo examples.** To show the gate in the app, 4 refused images are uploaded next to the IDRiD photos (rows with
`dataset = 'quality-example'`, no reference grade; `src/quality_examples.py`,
`data/splits/quality_examples/quality_examples_v1.csv`):

| Id | Source | Gate | Model without the gate |
|---|---|---|---|
| QC-BLACK-01 | EAM-I-072270 (EyePACS 35762_left, val), black frame | refused · black | No DR 67% |
| QC-BLACK-02 | EAM-I-010395 (EyePACS 3517_left, val), black frame | refused · black | No DR 74% |
| QC-NOISE-01 | IDRiD b.IDRiD_001 (PDR) + Gaussian noise σ 150, 1024 px | refused · noisy (27.8) | No DR 98% |
| QC-NOISE-02 | IDRiD b.IDRiD_002 (PDR) + Gaussian noise σ 150, 1024 px | refused · noisy (28.8) | No DR 98% |

All 516 IDRiD images pass the gate, both the originals and the 1024-px copies stored for serving (highest
noise 1.5).

![](../reports/data_overview/09_flagged_images_by_grade.png)
![](../reports/data_overview/13_unusable_eam_all_splits.png)

![](../reports/data_overview/07_image_quality_distributions.png)

## 6. Files

| File | Content |
|---|---|
| `reports/data_overview/01…14_*.png` | Figures above (160 dpi) |
| `reports/data_overview/summary.json` | All counts behind the figures (provided, clean v1, IDRiD, quality flags, augmentation codes) |
| `reports/data_overview/flagged_images.csv` | 263 flagged images: measures, tier, flag, label, best-model probabilities |
| `reports/data_overview/image_quality.csv.gz` | Quality measures for all 89,226 scanned images |
| `scripts/image_quality_scan.py`, `scripts/data_overview.py` | Scan and figure scripts |
