---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: image-classification
base_model: microsoft/swinv2-tiny-patch4-window8-256
tags:
  - medical-imaging
  - ophthalmology
  - diabetic-retinopathy
  - fundus
  - swinv2
metrics:
  - cohen_kappa
model-index:
  - name: clean_v1_A_ce_512
    results:
      - task:
          type: image-classification
          name: Diabetic retinopathy grading (ICDR 0-4)
        dataset:
          type: idrid
          name: IDRiD Disease Grading (external test, 516 images)
        metrics:
          - type: cohen_kappa
            name: Quadratic weighted kappa
            value: 0.815
---

# SwinV2-tiny for diabetic retinopathy grading (`clean_v1_A_ce_512`)

The model of the [diabetic retinopathy grading workbench](https://github.com/rmsandu/diabetic_retinopathy_grading):
it grades colour fundus photographs on the 5-stage ICDR scale (0 No DR, 1 Mild NPDR, 2 Moderate
NPDR, 3 Severe NPDR, 4 Proliferative DR). In the workbench, a clinician grades each photo first and
sees the AI grade only afterwards.

> Research and teaching prototype. Not a medical device, not validated prospectively, not for
> diagnosis or referral.

| | |
|---|---|
| Architecture | SwinV2-tiny, 27.6 M parameters, fine-tuned at 512 × 512 px from [`microsoft/swinv2-tiny-patch4-window8-256`](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256) (ImageNet-1k, Apache-2.0) |
| Training data | EAM (EyePACS + APTOS 2019 + Messidor, [Kaggle](https://www.kaggle.com/datasets/ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy)), original photos only, patient-grouped split 70,968 / 8,871 / 8,871 |
| Calibration | Temperature scaling, T = 1.048 (`calibration.json`, fitted on EAM validation) |
| Weights | `model.safetensors`, SHA-256 starts with `9baa4e3ef565` (the workbench records this in every AI score) |

## Results (scored once, after model selection)

| Cohort | n | QWK [95% CI] | Referable sensitivity | Referable specificity |
|---|---|---|---|---|
| EAM clean test | 8,871 | **0.808** [0.791, 0.825] | 0.813 | 0.961 |
| IDRiD external | 516 | **0.815** [0.780, 0.845] | 0.898 | 0.943 |

Referable = grade 2 or higher, at the argmax operating point. Weak spots: Mild NPDR recall 0.11
(EAM), Severe NPDR recall 0.35 (EAM) and 0.22 (IDRiD), and over-confidence on IDRiD (ECE 0.16 vs
0.013 on EAM). Full model card with the training recipe, data audit and limitations:
[`docs/model_card.md`](https://github.com/rmsandu/diabetic_retinopathy_grading/blob/main/docs/model_card.md).

## Use

The workbench expects the files in `models/clean_v1_A_ce_512/`:

```bash
git clone https://github.com/rmsandu/diabetic_retinopathy_grading && cd diabetic_retinopathy_grading
hf download rmsandu/dr-grading-swinv2-tiny-512 --local-dir models/clean_v1_A_ce_512
```

Then run the workbench with `docker compose up` (see the repository README). The preprocessing
(resize, crop, normalisation), temperature scaling and the quality gate that refuses black or
noise-buried photos are in [`src/inference.py`](https://github.com/rmsandu/diabetic_retinopathy_grading/blob/main/src/inference.py);
use it rather than a bare `pipeline("image-classification")`, which would skip them.

## Licence

The weights are released under **CC BY-NC 4.0** (attribution, non-commercial). The training
photos come from EyePACS (Kaggle competition rules), APTOS 2019 (non-commercial research and
education) and Messidor (research and education), whose terms limit use to non-commercial
research; check them before any other use. The code is Apache-2.0.

## Citation

If you use this model, please cite:

```bibtex
@software{sandu_dr_grading_2026,
  author  = {Sandu, Raluca M.},
  title   = {Diabetic retinopathy grading: a blind-first clinical review workbench with a SwinV2-tiny model},
  year    = {2026},
  url     = {https://github.com/rmsandu/diabetic_retinopathy_grading},
  license = {Apache-2.0}
}
```

and the benchmark it builds on: Isztl D, Spitznagel T, Somfai GM, Santos R. *Compact vision models
match domain-specific foundation models for several retinal imaging classification tasks: A
systematic benchmark.* PLOS One 21(8): e0356202, 2026. https://doi.org/10.1371/journal.pone.0356202
