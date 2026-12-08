# Notes: noisy (and blurry) photos are graded "No DR", with high confidence

Model: `clean_v1_A_ce_512` (SwinV2-tiny, 512 px, temperature T = 1.048), the model the API serves.
Written 2026-12-08. Experiment: `scripts/corruption_robustness.py`; raw results in `reports/robustness/`.
Sections 1–9 are about noise. Section 10 repeats the test with blur and with darkening.

## 1. Summary

- **What happens.** When a fundus photo carries more and more pixel noise, the model does not
  become unsure. It moves its answer towards **No DR (grade 0)** and becomes **more** confident while
  doing so.
- **At the extreme.** From a measured noise of about 14 upward, it calls every photo No DR, PDR
  included, at 96–98% confidence. On 510 IDRiD photos with heavy noise, referable-DR sensitivity
  falls from 0.90 to 0.00, while specificity rises to 1.00.
- **Our safety nets don't catch it.**
  - The app's uncertainty rule (top-1 < 65% or margin < 15%) fires *less* as noise grows: 25% of
    clean photos are flagged, none of the very noisy ones.
  - Temperature scaling was fitted on clean validation images and does not help.
- **What the quality gate does.** It refuses photos with noise ≥ 8 before the model runs
  (`src/quality_gate.py`). Between noise 3 and 8 the model is already measurably worse (sensitivity
  0.86 → 0.74, QWK 0.79 → 0.57) and still answers, so those photos are graded **with a warning**
  (`noisy_warning`, added after this test). No real photo reaches noise 3.
- **Even small amounts of noise move grades.** Noise inside the range of real photos (σ 5 added,
  measured 1.5) changes 10% of grades and lowers sensitivity from 0.90 to 0.85.
- **Blur does the same; darkness much less** (section 10). Blurred photos drift to confident No DR
  too, and the `blurry` warning (sharpness < 16) starts after sensitivity has already dropped from
  0.90 to 0.71. Darkened photos hold up until they are nearly black, where the gate already warns
  and refuses.
- **Why it matters clinically.** In screening, the costly error is a missed referable case. Here
  that error arrives with a confident No DR, and the uncertainty flag stays silent: a *silent false
  negative*.

![](../reports/robustness/noise/model_vs_noise.png)

## 2. How it showed up

1. **Sanity probe during evaluation.** `scripts/evaluate_model.py` feeds the model a 256×256
   uniform-noise image (`eval_summary.json` → `ood_probes.gaussian_noise`). Result: No DR, max
   probability 0.983, normalised entropy 0.06, `is_uncertain: false`. The all-black probe behaves
   the same way (No DR, 71%).
2. **Real black frames in EAM.** All 27 black frames in the clean split are called No DR (median
   confidence 78%); 4 of them carry a disease label (`docs/data_overview.md` section 5).
3. **The demo examples.** `QC-NOISE-01` and `QC-NOISE-02` are IDRiD grade-4 (PDR) photos with
   Gaussian noise σ 150. Without the quality gate the model calls both **No DR at 98%**. With the
   gate they are refused (`noisy`, measured noise 27.8 / 28.8).
4. **The experiment below**, run to measure how the failure grows with the amount of noise and
   whether the gate threshold is in the right place.

## 3. Experiment

| Item | Setting |
|---|---|
| Images | The 510 distinct IDRiD photos (all 516 minus the 6 byte-identical copies). Grades 0–4: 168 / 24 / 165 / 91 / 62. |
| Pipeline | Same as serving: original → 1024 px (LANCZOS) → + noise → JPEG q92 → decoded → model. |
| Noise | Gaussian N(0, σ) per pixel and channel, added at 1024 px, clipped to 0–255. σ ∈ {0, 5, 10, 15, 20, 30, 40, 60, 80, 110, 150}. Seed = image index × 1000 + σ. |
| Noise measure | The gate's `noise_sigma`: Immerkaer (1996) estimate on the green channel of the fundus crop resized to 512 px, the size the model sees. |
| Model | `clean_v1_A_ce_512`, quality gate **off**, calibrated softmax (T = 1.048). |
| Metrics | Against IDRiD reference grades: QWK, accuracy, referable (grade ≥ 2) sensitivity / specificity with the served rule (argmax ≥ 2); share of grades unchanged from σ 0; share called No DR; median top-1 confidence; the app's uncertainty flag; share the gate refuses. |

Run: `.venv/bin/python scripts/corruption_robustness.py noise` (about 1 min on the 4090;
`--figure-only` redraws the figure).

## 4. Results

### 4.1 Per noise level (510 photos each)

| σ added | Measured noise (median, range) | Gate refuses | QWK | Same grade as σ 0 | Referable sens. | Referable spec. | Called No DR | Diseased (grade ≥ 1) called No DR | Median confidence | App "uncertain" |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.53 (0.38–1.03) | 0% | 0.814 | 100% | 0.899 | 0.943 | 28% | 4% | 81% | 25% |
| 5 | 1.51 (1.36–1.85) | 0% | 0.808 | 90% | 0.852 | 0.969 | 31% | 6% | 80% | 24% |
| 10 | 3.53 (2.79–3.76) | 0% | 0.791 | 81% | 0.859 | 0.974 | 38% | 12% | 85% | 25% |
| 15 | 5.13 (4.84–5.30) | 0% | 0.691 | 71% | 0.824 | 0.927 | 44% | 21% | 83% | 28% |
| 20 | 6.72 (6.11–6.92) | 0% | 0.574 | 62% | 0.742 | 0.906 | 50% | 30% | 85% | 22% |
| 30 | 9.83 (8.31–10.00) | 100% | 0.388 | 50% | 0.500 | 0.964 | 67% | 53% | 90% | 20% |
| 40 | 12.7 (10.5–13.2) | 100% | 0.158 | 42% | 0.270 | 0.984 | 83% | 75% | 93% | 11% |
| 60 | 17.8 (14.5–18.8) | 100% | 0.023 | 30% | 0.035 | 1.000 | 98% | 97% | 97% | 2% |
| 80 | 21.9 (18.3–23.3) | 100% | 0.003 | 29% | 0.006 | 1.000 | 99.6% | 99.4% | 98% | 0% |
| 110 | 26.4 (23.0–27.6) | 100% | 0.000 | 28% | 0.000 | 1.000 | 100% | 100% | 98% | 0% |
| 150 | 30.3 (27.6–31.2) | 100% | 0.000 | 28% | 0.000 | 1.000 | 100% | 100% | 98% | 0% |

For scale:
- **Real photos:** the noisiest of all 88,710 EAM clean-split images and 516 IDRiD originals scores
  2.8 (median 0.4 EAM, 0.9 IDRiD). The 1024-px serving copies of IDRiD score at most 1.03.
- **The gate's cut:** it falls cleanly between σ 20 (max measured 6.9: nothing refused) and σ 30
  (min 8.3: everything refused).

### 4.2 Share called No DR, by reference grade

| σ added (measured) | 0 No DR (n=168) | 1 Mild (24) | 2 Moderate (165) | 3 Severe (91) | 4 PDR (62) |
|---|---|---|---|---|---|
| 0 (0.5) | 77% | 33% | 4% | 1% | 0% |
| 5 (1.5) | 81% | 42% | 5% | 1% | 0% |
| 10 (3.5) | 90% | **79%** | 12% | 1% | 3% |
| 15 (5.1) | 91% | 88% | 25% | 1% | 15% |
| 20 (6.7) | 92% | 79% | 36% | 9% | 24% |
| 30 (9.8) | 96% | 96% | 61% | 36% | 42% |
| 40 (12.7) | 98% | 100% | 78% | 64% | 74% |
| 60 (17.8) | 100% | 100% | 99% | 92% | 97% |
| ≥ 80 (≥ 22) | 100% | 100% | 99–100% | 99–100% | 100% |

(Mild has only 24 photos, so its percentages move in steps of about 4 points.)

## 5. Reading the results

1. **No DR is where the model ends up.** As noise grows, every grade moves towards 0, never
   upwards. The mean predicted grade falls monotonically: 1.50 → 1.36 (σ 10) → 0.77 (σ 30) → 0.04
   (σ 60) → 0.00. The model never "sees disease" in noise.
2. **Confidence rises as the evidence disappears.** Median top-1 confidence goes from 81% to 98%.
   When the model answers No DR, it does so at 93–98% at every level.
3. **The uncertainty flag works backwards.** The app flags 25% of clean photos as uncertain; that
   drops to 11% at σ 40 and 0% from σ 80. The photos that most need a human look are the ones the
   flag passes. Calibration can't fix this: the temperature was fitted on clean in-distribution
   validation images.
4. **Specificity looks better as the model gets worse.** It rises to 1.00 because nothing is called
   referable. Accuracy bottoms out at 33%, the share of grade-0 photos. **Accuracy and specificity
   on their own would hide this failure**; referable sensitivity and the share of diseased photos
   called No DR show it.
5. **Mild DR goes first.** At σ 10, still close to real photos (measured 3.5), 79% of Mild photos are
   called No DR (33% clean). Moderate follows (12% → 36% by σ 20). Severe holds up longest; PDR
   breaks earlier than Severe at σ 15–20 (15–24%). Mild is defined by microaneurysms, a few pixels
   wide at 512 px, the first structures noise hides. The PDR-vs-Severe order is unexplained (see
   hypothesis H5).
6. **Small amounts of noise already change grades.** σ 5 adds a measured noise of 1.5, inside the
   range of real photos, and changes 10% of grades (sensitivity 0.90 → 0.85). So the model is
   sensitive to noise well below anything a quality gate could reasonably refuse. That is a
   robustness problem of the model, not only of input quality.
7. **The gate threshold trades safety for leniency, on purpose.** At 8, no real photo is refused
   (the user's requirement: all of IDRiD must pass; the noisiest real photo is 2.8). But it also
   lets through photos where the model is clearly degraded: noise 5–7 means QWK 0.57–0.69 and 21–30%
   of diseased photos called No DR. A threshold of about 4 would still refuse no real photo (0 of
   89,226 ≥ 3) and would cut off the worst of that band.

## 6. Why this probably happens (hypotheses, not yet tested)

| # | Hypothesis | Evidence for it | How to test |
|---|---|---|---|
| H1 | **"No visible lesion" = No DR.** DR grades are defined by lesions (microaneurysms, haemorrhages, exudates, IRMA, new vessels), mostly small and high-frequency. Noise hides them first, and an image with no visible lesion looks like grade 0 to the model. | Mild (microaneurysms only) breaks first; the drift is always downward. | Blur and low-contrast corruptions, which also hide small lesions, should drift the same way. Saliency maps on clean vs noisy copies of the same photo. |
| H2 | **The class prior pulls towards 0.** 75.7% of the training set is grade 0 (53,718 / 70,968). With unweighted cross-entropy, a model that finds no evidence falls back on the majority class. | Collapse is to 0 specifically, not to an even spread over the grades. | Compare a class-balanced or ordinal-loss run (e.g. a run with a weighted/ordinal loss, if trained) with this script. |
| H3 | **Out of distribution.** Training images never contain noise like this: the noisiest real image is 2.8. Training augmentation was "light": flip, ±15° rotation, mild colour jitter; no noise, no blur. | Degradation starts just above the real range (σ 10 → 3.5). | Fine-tune with noise / blur / JPEG augmentation; re-run this script; sensitivity at σ 10–20 should hold. |
| H4 | **Softmax confidence is not an uncertainty measure under shift.** Calibration on clean validation data doesn't carry over to shifted inputs; corrupted inputs often get *more* confident predictions (Ovadia et al., NeurIPS 2019, "Can you trust your model's uncertainty?"; Hendrycks & Dietterich, ICLR 2019, ImageNet-C, where Gaussian noise is one of the corruptions). | Confidence rises with noise; the entropy of the noise probe is 0.06. | Reliability diagram per noise level from `noise_predictions.csv.gz` (it holds all five probabilities). |
| H5 | PDR breaking before Severe may come from what marks PDR in IDRiD: fine new vessels and fibrous tissue, which noise hides, versus the larger haemorrhages typical of Severe NPDR. Speculative. | Section 4.2. | Look at the PDR photos that flip at σ 15–20 against the Severe photos that don't. |

## 7. What the app does about it now

- **Quality gate before the model** (`src/quality_gate.py`): noise ≥ 8 → "ungradable"; the model is
  not run, and no grade or probabilities are returned. All 516 IDRiD photos pass.
- **Warning band:** noise 3–8 → graded, tier "poor", flag `noisy_warning`. The reply's
  `quality.reason` says: "Reduced image quality: the photo is grainy; on grainy photos the model
  tends to grade too low (towards No DR) without flagging itself as uncertain. A grade is given, but
  check it by eye and retake the photo if you can." In the test above, σ 10–20 (measured 3.5–6.9)
  are all warned (one σ-10 photo measured 2.8 is not), σ ≤ 5 none. No real photo gets it (0 of
  89,226 reach 3).
- **Every "poor" flag now has a reason text** (blurry, very dark, over-exposed, washed out); the
  blurry and very-dark texts also say the model tends to grade too low (section 10).
- **The demo shows it:** the import adds `QC-NOISE-01/02` as cases (`dataset = 'quality-example'`).
  Their AI score is stored as "ungradable", with no grade and the reason "the image is buried in
  noise, no retinal detail is readable".
- **The serving guide** explains the gate and the ungradable scores (`docs/serving_guide.md`,
  "Quality gate").
- **Still not covered:** a warning is only text. The grade, `referable` and `uncertain` are
  unchanged, so anything that reads only those fields still sees a confident No DR.

## 8. Options, not done (decisions for later)

1. ~~Warning band for noise 3–8.~~ **Done** (section 7).
2. **Lower the refusal threshold to about 4.** Still refuses no real photo; removes most of the
   degraded band. It does tighten the gate, which goes against the lenient choice for the demo, so
   it is a decision, not a fix.
3. ~~Same test for blur and darkness.~~ **Done** (section 10): blur drifts to No DR like noise,
   darkness only near black. Over-exposure and JPEG compression are still untested; each needs one
   more corruption function in `scripts/corruption_robustness.py`.
   - **Move the blur warning earlier.** Sensitivity is 0.79 at sharpness ~21 and 0.71 at ~17, both
     above the warning threshold of 16. A warning from sharpness < 25 would add 563 more of the
     89,199 non-black real photos (677 in total, 0.8%, all EAM; IDRiD's least sharp is 48). Not
     done: it is a policy choice.
   - **Mark warned photos as "uncertain"**, so clients that read only `uncertain` also see it.
4. **Train for robustness.**
   - Add noise / blur / JPEG / brightness augmentation and re-run this script as a robustness
     metric. Target: sensitivity at σ 10–20 close to clean.
   - Check that clean IDRiD QWK does not drop.
5. **A real "I don't know" signal**, instead of the softmax-based rule:
   - candidates: energy or Mahalanobis out-of-distribution scores on the backbone features;
     test-time-augmentation agreement; a small ensemble;
   - judge each by whether it flags the σ ≥ 10 photos without flagging clean ones.
6. **Report robustness with the model.** Put sensitivity at σ 0 / 10 / 20 next to the clean metrics
   in the evaluation summary, so a new model that is better on clean data but more fragile is not
   picked by mistake.
7. **Denoising before the model.** Not recommended without care: a denoiser can remove
   microaneurysms just as well as noise, turning the same failure into a quieter one.

## 9. Caveats

- **Synthetic noise.** Additive Gaussian noise, independent per pixel and channel, is not
  real camera noise. Real low-light or high-ISO noise is signal-dependent (Poisson), correlated
  across channels after demosaicing, and usually followed by JPEG compression. The direction of the
  effect is likely the same; the exact thresholds are not transferable.
- **One camera.** IDRiD comes from one camera and one site; EAM was not tested here.
- **One pipeline.** The 1024-px JPEG pipeline was used. Noise added to the 4288-px originals would
  be averaged down more before the model sees it; the measured noise at 512 px is what counts, and
  that is what the table reports.
- **Thin cells.** The per-grade cells are small for Mild (24 photos).
- **Fixed seeds.** A different seed changes individual predictions, not the trend.

## 10. The same test with blur and with darkening

Same 510 photos and pipeline as section 3. Only the corruption differs:
- **blur:** Gaussian blur at 1024 px (PIL `GaussianBlur`, radius 0.5–12 px). Measured with the
  gate's sharpness (Laplacian variance); the `blurry` warning applies below 16.
- **dark:** every pixel multiplied by a factor 0.8–0.1, like an under-exposed photo. Measured with
  the gate's mean brightness; warning `very_dark` below 22, refused as `black` below 18.

Run: `.venv/bin/python scripts/corruption_robustness.py blur dark`. The clean level reproduces the
noise baseline exactly (QWK 0.814, sensitivity 0.899).

### 10.1 Blur

| Blur radius | Sharpness (median) | Gate | QWK | Referable sens. | Called No DR | Diseased called No DR | Graded too low | Median confidence | App "uncertain" |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 163 | ok | 0.814 | 0.899 | 28% | 4% | 27% | 81% | 25% |
| 1 | 87 | ok | 0.791 | 0.874 | 28% | 4% | 30% | 82% | 25% |
| 2 | 33 | ok | 0.744 | 0.827 | 32% | 8% | 36% | 83% | 22% |
| 3 | 21 | 4% warned | 0.715 | 0.786 | 38% | 14% | 41% | 87% | 19% |
| 4 | 17 | 27% warned | 0.644 | 0.711 | 45% | 21% | 47% | 91% | 17% |
| 6 | 14 | 94% warned | 0.435 | 0.494 | 59% | 40% | 55% | 95% | 17% |
| 8 | 13 | 100% warned | 0.285 | 0.311 | 71% | 57% | 59% | 96% | 16% |
| 12 | 12 | 100% warned | 0.107 | 0.182 | 84% | 78% | 59% | 86% | 18% |

Called No DR by reference grade:
- Mild: 33% clean, 54% at radius 2, 79% at 3, 96% at 4;
- Moderate: 4% clean, 15% at radius 3, 45% at 6;
- Severe: 1% clean, 19% at radius 6, 75% at 12;
- PDR: 0% clean, 32% at radius 6, 73% at 12.

- **Same failure as noise.** The drift is towards No DR, and confidence *rises* (81% → 96%) while
  the uncertainty flag fires less (25% → 16%). This supports H1: hiding small lesions, by noise or
  by blur, makes a photo look healthy to the model.
- **Mild goes first again.** At radius 3, a blur the gate barely warns about, 79% of Mild photos
  are called No DR.
- **The warning comes late.** Sensitivity is already 0.71–0.79 at sharpness 17–21, just above the
  threshold of 16 (section 8, option 3).
- **Unlike noise, nothing is refused.** Under the lenient gate, blur never makes a photo
  "unusable". At radius 12 the photo is still graded, with a warning, and 78% of diseased photos
  are called No DR.

![](../reports/robustness/blur/model_vs_blur.png)

### 10.2 Darkening

| Brightness factor | Mean brightness (median) | Gate | QWK | Referable sens. | Called No DR | Diseased called No DR | Median confidence | App "uncertain" |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 97 | ok | 0.814 | 0.899 | 28% | 4% | 81% | 25% |
| 0.6 | 58 | ok | 0.775 | 0.846 | 30% | 6% | 82% | 25% |
| 0.4 | 39 | 3% warned | 0.768 | 0.846 | 35% | 9% | 85% | 23% |
| 0.3 | 29 | 18% warned, 0.4% refused | 0.752 | 0.837 | 40% | 13% | 87% | 22% |
| 0.25 | 24 | 45% warned, 2% refused | 0.719 | 0.837 | 43% | 17% | 88% | 21% |
| 0.2 | 20.5 | 84% warned, 6% refused | 0.652 | 0.802 | 49% | 24% | 89% | 19% |
| 0.15 | 18.3 | 63% warned, 37% refused | 0.517 | 0.673 | 58% | 37% | 88% | 16% |
| 0.1 | 17.0 | 12% warned, 88% refused | 0.283 | 0.431 | 73% | 60% | 86% | 14% |

- **Much more robust than noise or blur.** A photo at 40% of its brightness (mean 39, darker than
  any IDRiD photo) still gets sensitivity 0.85. Brightness is largely normalised away by the
  model's preprocessing, and the lesions stay visible.
- **The drift goes the same way, towards No DR**, but it only becomes large near black. There the
  gate already warns (`very_dark`, and often `blurry`, because darkening lowers the Laplacian
  variance) or refuses (`black`).
- **The thresholds sit in the right place.** Sensitivity drops below 0.80 only past brightness ~20,
  and that band is warned or refused. No change proposed.

![](../reports/robustness/dark/model_vs_dark.png)

### 10.3 What changes in the app

- The `blurry` and `very_dark` warning texts now say that the model tends to grade such photos too
  low.
- No blur or darkness threshold was changed (lenient policy). The blur threshold is the one worth
  revisiting (section 8, option 3).

## 11. Files

| File | Content |
|---|---|
| `scripts/corruption_robustness.py` | The experiment for noise, blur and darkness (reproducible, seeded) |
| `reports/robustness/<noise, blur, dark>/predictions.csv.gz` | One row per image and level: gate measures and decision, probabilities, prediction, uncertainty flag |
| `reports/robustness/<…>/summary.json` | Per-level metrics and the share called No DR per reference grade |
| `reports/robustness/<…>/model_vs_<…>.png` | The figures above |
| `src/quality_gate.py` | Gate rules, thresholds and warning texts |
| `docs/data_overview.md` section 5 | Gate rules and the first, 80-photo version of the noise test |
