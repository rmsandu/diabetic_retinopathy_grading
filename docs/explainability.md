# Heatmaps for the SwinV2 DR grader

**Short answer:** yes, the trained checkpoints are enough. Grad-CAM needs only the
`save_pretrained` folder (e.g. `models/clean_v1_A_ce_512`) and the images. No retraining, no
extra download, no new dependency (it uses torch, transformers, scipy, matplotlib, already in
`pyproject.toml`). Checking the maps against expert lesions needs one extra public download:
IDRiD "A. Segmentation" (81 images with lesion masks).

## Which method, and why

| Method | Fits SwinV2? | Cost per image (512 px) | Used here |
|---|---|---|---|
| **Grad-CAM** on the last block of a stage | Yes. Tokens `(B, H*W, C)` reshape to a `(C, H, W)` grid; the classifier averages the final grid, as in a CNN | 1 forward + 1 backward (well under 1 s on 4090 or M5) | default, stages 4 and 3 |
| **Occlusion** (grey patch, measure probability drop) | Yes, model-agnostic | 225 forwards (64 px patch, stride 32): ~2 s on 4090, ~1 min on CPU | `--occlusion`, cross-check |
| Attention rollout | Poor fit: shifted local windows, no CLS token to roll out from | | no |
| Integrated gradients / SmoothGrad | Works, but pixel-level maps are noisy on fundus photos | 50+ backward passes | no (could add) |

Resolution matters: at 512 px input, stage 4 gives a 16x16 map (one cell = 32 px) and stage 3
a 32x32 map (16 px). A microaneurysm is about 3 px wide after squashing an IDRiD image to
512x512. So the maps can show *the region* that drove the grade, never a single lesion.

![Grad-CAM cell size vs lesion size](figs/heatmap_resolution.png)

### What a map explains (`--target`)

* `pred` (default): the predicted grade. For a "No DR" prediction the map shows evidence *for*
  No DR, which is hard to read clinically.
* `referable`: log-odds of grade >= 2 vs < 2, i.e. "what pushes this eye towards referral".
  Use this for the lesion comparison and for No-DR cases.
* `0`..`4`: one specific grade (e.g. why grade 3 and not 2).

## Checks built into the script

1. **Rim focus** (Zhang et al. 2025 saw SwinV2 attention on the bright fundus rim in mild DR).
   `rim_enrichment` = share of heatmap mass in the outer 10% of the disc radius, divided by that
   band's share of the disc area. 1 = even spread; above ~1.5 the app shows a warning.
2. **Expert lesions** (IDRiD segmentation set): for microaneurysms (MA), haemorrhages (HE), hard
   exudates (EX), soft exudates (SE) and their union: share of heatmap mass on lesions,
   *enrichment* over lesion area, and the *pointing game* (does the map's peak land within 8 px
   of a lesion). Optic-disc mass share flags an optic-disc shortcut.
3. **Randomisation check** (Adebayo et al. 2018): re-initialise stage 4 + classifier and recompute
   Grad-CAM. A rank correlation near 0 means the map depends on what the model learned; near 1
   means it only shows image structure (edges, vessels) and should not be trusted.

These model images were never used for training (EAM only), so all IDRiD images, including the
segmentation set, are external.

## Commands

All from the repo root, as modules (`python -m scripts.<name>`).

### On the RTX 4090 (WSL): batch figures and metrics

```bash
cd ~/develop/diabetic_retinopathy_grading        # your WSL clone
git fetch origin && git checkout claude/project-thread-dn7voi

# 1) The 12 IDRiD example cases picked for the talk (default --cases), all three methods
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-dir data/idrid --occlusion --randomisation-check \
    --out-dir reports/heatmaps/A512_cases

# Same cases, explaining "referable" instead of the predicted grade
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-dir data/idrid --target referable --out-dir reports/heatmaps/A512_cases_referable

# 2) Lesion comparison: download IDRiD segmentation once (public Zenodo, MD5-checked)
uv run python scripts/download_data.py --dataset idrid-seg --data-dir data
uv run python -m scripts.explain_heatmaps --model-dir models/clean_v1_A_ce_512 \
    --idrid-seg-dir data/idrid_seg --target referable --occlusion --randomisation-check \
    --out-dir reports/heatmaps/A512_lesions
```

Outputs in `--out-dir`: `panels/<case>.png` (input | Grad-CAM s4 | Grad-CAM s3 | occlusion, expert
lesions outlined in cyan when known), `contact_sheet.png` (first 16 cases, for a slide),
`heatmap_metrics.csv` (one row per image) and `heatmap_summary.json` (means/medians).

### On the Mac (demo): interactive viewer

Copy the checkpoint folder from the 4090 to the Mac first (`models/clean_v1_A_ce_512`, ~110 MB),
then:

```bash
cd ~/develop/retina_DR
git fetch origin && git checkout claude/project-thread-dn7voi
uv run streamlit run app/heatmap_viewer.py -- --model-dir models/clean_v1_A_ce_512 --image-dir data/idrid
```

The viewer uses MPS automatically. Grad-CAM is interactive; occlusion takes a few seconds per
image on MPS. To add the panel to the clinical review app:

```python
from app.heatmap_viewer import render_heatmap_panel
render_heatmap_panel(model, processor, temperature, pil_image, device, model_id=model_dir)
```

## How to read the numbers (what would be a red flag)

* `gradcam_s4.rim_enrichment` mean > 1.5, or many single cases > 2: rim shortcut.
* `any_lesion.enrichment` close to 1 and pointing-game hit rate near the lesion-area share: maps
  do not follow lesions. Hit rates are lower for microaneurysms by construction (tiny, coarse map).
* `optic_disc.mass_frac` much larger than the disc's area share (~2-3%): optic-disc shortcut.
* `randomised_rank_corr` > 0.5: the maps fail the randomisation check.
* `outside_fundus_mass_frac` > 0.25: the model uses the black border or camera artefacts.

Caveat for the talk: a heatmap that "looks right" does not prove the grade is right, and Grad-CAM
can be confidently wrong. Present maps as a review aid next to the probabilities and the
uncertainty flag, not as evidence.
