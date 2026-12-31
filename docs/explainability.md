# Heatmaps for the SwinV2 DR grader: Grad-CAM and occlusion

**Status: future work.** The code works and is tested on a randomly initialised SwinV2 with
the published model's layout. It has **not** been run on the published weights, the maps have
**not** been checked against expert lesion masks, and nothing here is shown in the workbench.
This branch (`heatmaps-gradcam`) builds on `heatmaps-occlusion` and adds Grad-CAM.

The method needs only the published checkpoint (see "Run it" in the README for `hf download`)
and the images. No retraining, and no new dependency: it uses torch, transformers, scipy and
matplotlib, which are already in `pyproject.toml`. Checking the maps against expert lesions
needs one extra public download: IDRiD "A. Segmentation" (81 images with lesion masks).

## Which method, and why

| Method | Fits SwinV2? | Cost per image (512 px) | Here |
|---|---|---|---|
| **Grad-CAM** on the last block of a stage | Yes: tokens `(B, H*W, C)` reshape to a `(C, H, W)` grid; the classifier averages the final grid, as in a CNN | 1 forward + 1 backward pass (well under 1 s on a GPU) | default, stages 4 and 3 |
| **Occlusion** (grey patch, measure the probability drop) | Yes, model-agnostic | 225 forward passes (64 px patch, stride 32): about 2 s on an RTX 4090, about 1 min on CPU | default, cross-check (`--no-occlusion` to skip) |
| Attention rollout | Poor fit: shifted local windows, no CLS token to roll out from | | no |
| Integrated gradients / SmoothGrad | Works, but pixel-level maps are noisy on fundus photos | 50+ backward passes | no |

Grad-CAM is fast enough for a live panel, but it depends on the layer picked and on gradients,
which can be confidently wrong. Occlusion asks the model directly: "if this patch were grey, how
much less sure would you be?". When the two agree, the map is easier to defend.

Resolution: at 512 px input, Grad-CAM stage 4 gives a 16x16 map (one cell = 32 px) and stage 3 a
32x32 map (16 px). A 64 px occlusion patch at 512 px input covers about 1.8 mm of retina, and a microaneurysm is
about 3 px wide after an IDRiD photo is squashed to 512x512. So the map shows *the region* that
drove the grade, never a single lesion.

![Grad-CAM cell size vs lesion size](figs/heatmap_resolution.png)

A smaller occlusion patch (`--occlusion-patch 32 --occlusion-stride
16`) gives a finer map at four times the cost.

### What a map explains (`--target`)

* `pred` (default): the predicted grade. For a "No DR" prediction the map shows evidence *for*
  No DR, which is hard to read clinically.
* `referable`: grade >= 2 vs < 2, i.e. "what pushes this eye towards referral" (Grad-CAM uses the
  log-odds, occlusion the probability). Use this for the lesion comparison and for No-DR cases.
* `0`..`4`: one specific grade.

## Checks built into the script

1. **Rim focus** (Zhang et al. 2025 saw SwinV2 attention on the bright fundus rim in mild DR).
   `rim_enrichment` = share of heatmap mass in the outer 10% of the disc radius, divided by that
   band's share of the disc area. 1 = even spread.
2. **Expert lesions** (IDRiD segmentation set): for microaneurysms (MA), haemorrhages (HE), hard
   exudates (EX), soft exudates (SE) and their union: share of heatmap mass on lesions,
   *enrichment* over lesion area, and the *pointing game* (does the map's peak land within 8 px
   of a lesion). The optic-disc mass share flags an optic-disc shortcut.
3. **Randomisation check** (Adebayo et al. 2018): re-initialise stage 4 + classifier and recompute
   every map. A rank correlation near 0 means the map depends on what the model learned; near 1
   means it only shows image structure (edges, vessels) and should not be trusted.

The model never saw IDRiD in training (EAM only), so all IDRiD images, including the
segmentation set, are external.

## Commands

From the repo root, with the weights in `models/clean_v1_A_ce_512`:

```bash
# 1) The 12 IDRiD example cases (default --cases): Grad-CAM s4 + s3, occlusion, randomisation check
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-dir data/idrid --randomisation-check --out-dir reports/heatmaps/A512_cases

# Same cases, explaining "referable" instead of the predicted grade
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-dir data/idrid --target referable --out-dir reports/heatmaps/A512_cases_referable

# 2) Lesion comparison: download IDRiD segmentation once (public Zenodo, MD5-checked)
uv run python scripts/download_data.py --dataset idrid-seg --data-dir data
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-seg-dir data/idrid_seg --target referable --randomisation-check \
    --out-dir reports/heatmaps/A512_lesions
```

Outputs in `--out-dir`: `panels/<case>.png` (input | Grad-CAM s4 | Grad-CAM s3 | occlusion, with expert lesions outlined in
cyan when known), `contact_sheet.png` (first 16 cases), `heatmap_metrics.csv` (one row per
image) and `heatmap_summary.json` (means and medians).

## How to read the numbers (what would be a red flag)

* `gradcam_s4.rim_enrichment` or `occlusion.rim_enrichment` mean > 1.5, or many single cases > 2: rim shortcut.
* `any_lesion.enrichment` close to 1 and a pointing-game hit rate near the lesion-area share: the
  maps do not follow lesions. Hit rates are lower for microaneurysms by construction (tiny lesion,
  coarse map).
* `optic_disc.mass_frac` much larger than the disc's area share (about 2-3%): optic-disc shortcut.
* `randomised_rank_corr` > 0.5: the maps fail the randomisation check.
* Grad-CAM and occlusion disagreeing on most cases: trust neither until it is understood.
* `outside_fundus_mass_frac` > 0.25: the model uses the black border or camera artefacts.

## Still to do before showing maps to clinicians

1. Run the three commands above on the published weights and commit the summaries (not the
   panels' source photos).
2. Decide from the lesion and randomisation numbers whether the maps are trustworthy.
3. Only then add a panel to the workbench, shown after the clinician's own grade, like the AI
   score (blind-first).

A heatmap that "looks right" does not prove the grade is right, and Grad-CAM can be confidently
wrong. Present maps as a review aid
next to the probabilities and the uncertainty flag, not as evidence.
