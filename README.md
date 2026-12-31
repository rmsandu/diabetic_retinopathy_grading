# Diabetic retinopathy grading: a clinical review prototype

A working prototype that grades **diabetic retinopathy (DR)** on colour fundus photographs on the
5-step ICDR scale (0 No DR, 1 Mild NPDR, 2 Moderate NPDR, 3 Severe NPDR, 4 Proliferative DR) and
puts the model next to a clinician in a **blind-first review workbench**: the clinician grades the
photo first, and only then sees the AI grade, its calibrated confidence and whether it is referable.

It covers the whole path: data audit, a leakage-free re-split, fine-tuning on an RTX 4090,
evaluation with confidence intervals and an external test set, a quality gate, and a FastAPI +
PostgreSQL backend with a React UI that runs on a laptop, a hospital server or Google Cloud Run.

- **Live demo:** <https://rmsandu.github.io/diabetic_retinopathy_grading/>. No account needed: grade a
  photo, then see the AI result and the IDRiD reference grade. Static and free, see [below](#github-pages-demo).
- **Weights:** [`rmsandu/dr-grading-swinv2-tiny-512`](https://huggingface.co/rmsandu/dr-grading-swinv2-tiny-512) on Hugging Face (CC BY-NC 4.0)
- **Model card:** [`docs/model_card.md`](docs/model_card.md)
- **Full results write-up:** [`docs/results_summary.md`](docs/results_summary.md)

> Research and teaching prototype. Not a medical device, not validated prospectively, not for diagnosis.

---

## At a glance

| | |
|---|---|
| Model | SwinV2-tiny (27.6 M parameters), ImageNet-1k checkpoint [`microsoft/swinv2-tiny-patch4-window8-256`](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256), fine-tuned at **512 × 512 px** |
| Selected run | `clean_v1_A_ce_512`: unweighted cross-entropy, 15 epochs planned, best validation QWK at epoch 11, temperature scaling T = 1.048 |
| Training data | EAM (EyePACS + APTOS + Messidor, [Kaggle](https://www.kaggle.com/datasets/ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy)), original photos only, patient-grouped split 70,968 / 8,871 / 8,871 |
| External test | IDRiD Disease Grading ([Porwal et al. 2018](https://doi.org/10.3390/data3030025)), 516 images, never used for training, calibration or selection |
| Starting point | The SwinV2-tiny DR benchmark in Isztl, Spitznagel, Somfai, Santos, *PLOS One* 2026 ([e0356202](https://doi.org/10.1371/journal.pone.0356202)) |
| Training cost | 2.4 GPU-hours on one RTX 4090 for the selected run; 17.6 GPU-hours for all runs |
| Inference | 10.8 ms per image on the RTX 4090; 150–430 ms on cloud CPU (4 to 1 threads); about 0.5–0.7 s end to end in the container |

### Headline results (selected model, scored once after selection)

Referable DR = grade 2 or higher, read at the model's operating point (argmax grade). 95% CIs are
percentile bootstrap, 2,000 resamples (by patient on EAM, by image on IDRiD).

| Cohort | n | QWK [95% CI] | Referable sensitivity | Referable specificity |
|---|---|---|---|---|
| EAM clean test | 8,871 | **0.808** [0.791, 0.825] | 0.813 | 0.961 |
| IDRiD external | 516 | **0.815** [0.780, 0.845] | 0.898 | 0.943 |

QWK (quadratically weighted kappa) and sensitivity/specificity at a fixed operating point are the
headline numbers because they are what a screening programme acts on. Referable AUROC (0.956 EAM,
0.977 IDRiD) is reported in the model card but differs little between runs; most differences between
runs come from where the operating point sits, not from ranking.

Where it is weak, in plain numbers: Mild NPDR recall is 0.11 on EAM, Severe NPDR recall 0.35 (EAM) and
0.22 (IDRiD), and the model is over-confident on IDRiD (ECE 0.16 vs 0.013 on EAM). On the EAM test set it
misses 324 of 1,730 referable eyes. See [Limitations](#limitations).

---

## Why the data was re-split

The public EAM download is a convenient, large collection, and it ships with offline-augmented copies
(**51,318 files, 36%**) next to the original photos. That is a property of this dataset version, not of
the benchmark's method, but it matters for evaluation:

- the augmentation *type* differs by grade and by folder, so a model can learn the augmentation as a
  shortcut for the grade;
- both eyes of 14,229 EyePACS patients, and 1,226 source photos, appear in more than one folder, so
  validation and test share patients with training.

So before choosing any model we built **clean split v1** ([`docs/clean_split_plan.md`](docs/clean_split_plan.md),
`data/splits/eam_clean_v1.csv.gz`): one original photo per source image, near-duplicates linked by a
vessel-pattern descriptor, both eyes of a patient kept together, 80/10/10 with `StratifiedGroupKFold`
(seed 42), frozen with SHA-256 checksums. No IDRiD photo matches an EAM photo.

![EAM clean split v1](reports/data_overview/04_eam_clean_split_best_model.png)

We also re-ran the benchmark recipe unchanged (all 115,241 provided training files, 100 epochs) and
reached a best validation balanced accuracy of 70.9% against the published 69.6%, so the pipeline
matches before anything was changed. On original photos and on IDRiD that same checkpoint scores lower,
which is what the clean split is for. Details: [`docs/results_summary.md` §13](docs/results_summary.md#13-paper-recipe-100-epochs-2026-12-07).

A note on resolution: the paper describes its preprocessing as "resize, center crop, normalization" and
does not state an input size (the EAM files are 600 × 600; the checkpoint is pre-trained at 256 px). We
trained at 256 px (runs A, B, C) and 512 px and report both.

## All runs

| Run | Data | Input | Loss | EAM test QWK | EAM ref. sens / spec | IDRiD QWK | IDRiD ref. sens / spec |
|---|---|---|---|---|---|---|---|
| Benchmark recipe, 100 ep (`paper_recipe_e100`) | provided folders | 256 | CE | 0.826* | 0.809 / 0.878* | 0.716 | 0.923 / 0.777 |
| Run 1, reduced recipe (`swinv2_dr_ce`) | provided folders, 30k | 256 | CE | 0.832* | 0.680 / 0.949* | 0.765 | 0.854 / 0.933 |
| A (`clean_v1_A_ce`) | clean v1 | 256 | CE | 0.785 | 0.751 / 0.972 | 0.778 | 0.910 / 0.907 |
| B (`clean_v1_B_ce_sqrt`) | clean v1 | 256 | CE, √ class weights | 0.782 | 0.765 / 0.966 | 0.781 | 0.929 / 0.777 |
| C (`clean_v1_C_focal_sqrt`) | clean v1 | 256 | focal, √ weights | 0.781 | 0.763 / 0.965 | 0.795 | 0.768 / 0.984 |
| **A-512 (`clean_v1_A_ce_512`), selected** | clean v1 | 512 | CE | **0.808** | 0.813 / 0.961 | **0.815** | 0.898 / 0.943 |
| A-512, 30 ep (`clean_v1_A_ce_512_e30`) | clean v1 | 512 | CE | 0.812 | 0.782 / 0.970 | 0.780 | 0.789 / 0.948 |

\* scored on the provided test folder (14,201 files, shares patients with training), so not comparable
with the clean-split rows. IDRiD is the common yardstick.

Selection followed a rule fixed in advance: best **validation** QWK on the clean split, paired bootstrap
for every change. 512 px beat 256 px (CIs exclude 0); 30 epochs did not beat 15 on validation, so 15
stayed. Run B is the documented alternative when rare-grade recall matters more than specificity. Per-run
outputs (config, history, eval summary, calibration, confusion matrices, reliability diagrams) are in
`models/<run>/`, training and evaluation logs in `models/logs/`. Weights are not in git.

---

## How the workbench works

```mermaid
flowchart LR
    B[Browser] -->|"/  (React UI, built into web/)"| API
    B -->|"/api/*  Bearer token"| API[FastAPI service<br/>api/ + src/inference.py]
    API --> Q{Quality gate}
    Q -->|ungradable| U[stored as ungradable]
    Q -->|gradable| M[SwinV2-tiny 512 px<br/>+ temperature scaling]
    API --> DB[(PostgreSQL<br/>users, cases, grades,<br/>grade history, AI scores)]
    API --> IMG[(Image folder / bucket)]
```

- **Blind-first:** the API returns an AI score only after the clinician has saved their own grade for that
  photo. Every grade change is appended to an audit table with user, e-mail, model version and time.
- **Quality gate** (`src/quality_gate.py`): black and very noisy photos are refused as ungradable; blur,
  darkness and over-exposure produce a warning. Without it, random noise was graded "No DR" at 98%
  confidence ([`docs/noise_failure_mode.md`](docs/noise_failure_mode.md)).
- **Confidence** shown in the UI is the calibrated top-class probability for that image, not a CI.
- **AI scores are computed in advance** when photos are imported (`scripts/import_idrid_to_db.py --score`),
  so grading is instant.
- **Sign-in:** Google (ID token verified by the API) with e-mail + password as an offline fallback.
- IDRiD patient IDs and ages in the demo are **synthetic** and flagged as such; the eye is derived from the
  optic-disc position.

## GitHub Pages demo

The [live demo](https://rmsandu.github.io/diabetic_retinopathy_grading/) is the same UI with no server
behind it, so it costs nothing to host. There is no database and no model running:

- `frontend/static-demo/demo.json` holds the 512 demo photos' metadata, their AI scores and the IDRiD
  reference grades. The scores were computed once with the same model and pipeline as the workbench
  (`scripts/build_pages_demo.py --score`).
- The photos are rebuilt from the IDRiD download (Zenodo, CC BY 4.0) on every deploy, and the build checks
  that they are byte for byte the ones the scores were computed on (`deploy/build_pages.sh`,
  `.github/workflows/pages.yml`).
- Each visitor is a guest clinician. Their grades are kept in their own browser (localStorage) and never
  leave it. The AI grade and the reference grade appear only after they save their own grade, but in the
  demo the browser hides them, not a server, so the blinding is a teaching aid there.
- The 2 black quality-gate examples are left out: they come from EAM, which may not be redistributed.

## Run it

### 1. Locally with Docker (Mac, hospital server, any VM)

Needs Docker, the trained weights (≈110 MB, not in git) and the IDRiD photos (≈200 MB). Both downloads
are free, and after them nothing leaves the machine:

```bash
hf download rmsandu/dr-grading-swinv2-tiny-512 --local-dir models/clean_v1_A_ce_512   # pip install huggingface_hub
python scripts/download_data.py --dataset idrid --data-dir data   # IDRiD from Zenodo, checksum-verified
cp .env.example .env                 # set SECRET_KEY and POSTGRES_PASSWORD
docker compose up -d --build         # PostgreSQL + API + UI on http://localhost:8080 (API docs at /docs)
docker compose run --rm api python scripts/import_idrid_to_db.py --idrid-dir /idrid --score
```

There is no database to download. The import builds it from the photos: cases, IDRiD reference grades
(admin-only) and an AI score for every photo, computed on your CPU in a few minutes. It prints the AI
agreement with the IDRiD labels, which should match the offline evaluation (QWK 0.815). The first account
you create becomes admin. Google sign-in is optional and needs an OAuth client and internet; e-mail and
password work offline. Full guide, including a no-Docker SQLite mode:
[`docs/local_stack_guide.md`](docs/local_stack_guide.md). The EAM training data (Kaggle) is only needed to
retrain or re-evaluate the model (step 3).

### 2. Google Cloud (Cloud Run + Cloud SQL)

Not deployed at the moment. The scripts are kept so it can be brought back with two commands:

```bash
cp deploy/deploy.env.example deploy/deploy.env   # project id, OAuth client, admin e-mails
bash deploy/gcp_deploy.sh                        # build, push, deploy Cloud Run + Cloud SQL + bucket
bash deploy/gcp_import.sh                        # upload IDRiD and score it with a Cloud Run job
bash deploy/gcp_teardown.sh                      # delete everything afterwards
```

Step by step: [`docs/serving_guide.md`](docs/serving_guide.md). Estimated cost for the demo set-up is about
USD 10 per month, almost all of it the always-on database. The code takes any PostgreSQL `DATABASE_URL`,
so another hosted PostgreSQL can replace Cloud SQL.

### 3. Train and evaluate (GPU)

```bash
uv sync --managed-python --extra train --extra dev
uv run python scripts/download_data.py --dataset all --data-dir data   # EAM (Kaggle) + IDRiD (Zenodo, checksum-verified)
uv run python -m scripts.train_swin --split-manifest data/splits/eam_clean_v1.csv.gz --augment light \
  --epochs 15 --patience 5 --lr 4e-4 --loss ce --class-weights none --image-size 512 \
  --batch-size 32 --grad-accum 8 --output-dir models/clean_v1_A_ce_512 --wandb-run-name clean-A-ce-512
uv run python -m scripts.evaluate_model --model-dir models/clean_v1_A_ce_512 \
  --split-manifest data/splits/eam_clean_v1.csv.gz
uv run python -m scripts.compare_runs --out models/clean_v1_resolution \
  A=models/clean_v1_A_ce A512=models/clean_v1_A_ce_512   # paired patient-group bootstrap
```

Peak VRAM 17.7 GB on an RTX 4090. Environment, W&B, resuming, the benchmark recipe and the shortcut
test: [`docs/gpu_training_guide.md`](docs/gpu_training_guide.md).

### 4. Tests

```bash
uv run pytest -q                                   # backend, metrics, split, serving (tiny random model)
cd frontend && bun install && bunx vitest run && bunx tsc --noEmit -p .
```

CI (`.github/workflows/ci.yml`) runs the backend tests on SQLite and PostgreSQL 16, the UI tests, checks
that the committed `web/` build matches `frontend/`, and builds and smoke-tests the Docker image.
`.github/workflows/pages.yml` builds and publishes the GitHub Pages demo from `main`.
Tests marked `real_model` need the trained weights and IDRiD and are skipped elsewhere.

---

## Repository layout

```
api/            FastAPI service: auth, workbench data, grades + audit, images, scoring
src/            model inference, quality gate, metrics, calibration, losses, clean split, decision rules
scripts/        data download, split building, training, evaluation, run comparison, robustness, import
frontend/       React UI source (TanStack Router, Vite); built into web/ by deploy/build_web.sh
web/            built UI served by the API at /
deploy/         GitHub Pages demo build; Cloud Run / Cloud SQL deploy, import and teardown scripts
data/splits/    frozen clean split, ID registry, IDRiD metadata (synthetic IDs), checksums
models/         per-run configs, histories, eval summaries, figures; logs/ (weights are git-ignored)
reports/        data overview figures, corruption robustness, dataset version check
docs/           model card, results, guides, decision log
tests/          pytest suite (tiny random-weights model for CI)
```

## Documentation

| Document | What it covers |
|---|---|
| [`docs/model_card.md`](docs/model_card.md) | Model, data, recipe, results with CIs, latency, cost, limitations |
| [`docs/results_summary.md`](docs/results_summary.md) | Every run, metric definitions, paired comparisons, decision rules |
| [`docs/data_overview.md`](docs/data_overview.md) | EAM and IDRiD audit with figures |
| [`docs/clean_split_plan.md`](docs/clean_split_plan.md) | How and why the leakage-free split was built |
| [`docs/noise_failure_mode.md`](docs/noise_failure_mode.md) | Noise, blur and darkness robustness; why the quality gate exists |
| [`docs/explainability.md`](docs/explainability.md) | Grad-CAM and occlusion heatmaps and the checks on them (future work) |
| [`docs/gpu_training_guide.md`](docs/gpu_training_guide.md) | Training on the RTX 4090 (WSL2), W&B, resuming |
| [`docs/local_stack_guide.md`](docs/local_stack_guide.md) | Running the full stack locally |
| [`docs/serving_guide.md`](docs/serving_guide.md) | Google Cloud deployment, step by step |
| [`docs/llm_prompts_log.md`](docs/llm_prompts_log.md) | Decision log: every significant LLM-assisted step, with what was adopted, modified or discarded |

## Limitations

- **One seed per configuration.** Differences under about one QWK point are not claimed.
- **Rare grades are hard.** Mild NPDR (microaneurysms only a few pixels wide) and Severe NPDR have low
  recall; Severe and PDR are often graded one step too low, which stays referable but understates urgency.
- **Calibration does not transfer.** Well calibrated on EAM, over-confident on IDRiD: a new camera or
  population needs local recalibration (refit T on local data).
- **Label noise.** Single graders per source dataset; 284 near-identical EAM photo pairs carry different
  grades, and IDRiD has 6 byte-identical pairs, 3 with different grades.
- **Out-of-distribution input** is caught by a rule-based quality gate, not by the model itself.
- **Saliency maps:** Grad-CAM and occlusion heatmaps are implemented ([`docs/explainability.md`](docs/explainability.md))
  but not yet run on the published weights or checked against lesion masks, so they are not shown to
  clinicians.
- **Not validated in a clinical workflow**: no prospective study, no reader study, synthetic demographics
  in the demo data.

## Licence and citation

- **Code:** [Apache-2.0](LICENSE). Redistributions must keep the [`NOTICE`](NOTICE) file.
- **Weights:** [CC BY-NC 4.0](https://huggingface.co/rmsandu/dr-grading-swinv2-tiny-512). The training photos'
  terms (EyePACS, APTOS 2019, Messidor) limit their use to non-commercial research.
- **Demo photos:** IDRiD, CC BY 4.0 (Porwal et al., 2018).

If you use the code, the demo or the model, please cite it. GitHub's "Cite this repository" button
reads [`CITATION.cff`](CITATION.cff):

```bibtex
@software{sandu_dr_grading_2026,
  author  = {Sandu, R.M.},
  title   = {Diabetic retinopathy grading: a blind-first clinical review workbench with a SwinV2-tiny model},
  year    = {2026},
  url     = {https://github.com/rmsandu/diabetic_retinopathy_grading},
  license = {Apache-2.0}
}
```

## Acknowledgements and licences

- SwinV2: Liu et al., CVPR 2022; checkpoint by Microsoft (Apache-2.0).
- EAM: EyePACS, APTOS 2019 and Messidor, unified on Kaggle by ascanipek; use under the source datasets' terms.
- IDRiD: Porwal et al., *Data* 2018 (CC BY 4.0, Zenodo copy 17219542).
- Benchmark: Isztl D, Spitznagel T, Somfai GM, Santos R. *Compact vision models match domain-specific
  foundation models for several retinal imaging classification tasks: A systematic benchmark.*
  PLOS One 21(8): e0356202, 2026.
