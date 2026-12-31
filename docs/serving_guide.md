# Serving guide: deploy the workbench on Google Cloud from the 4090

Result: one HTTPS link (Cloud Run) where doctors click "Sign in with Google" and grade IDRiD
images, blinded to the AI score until they save their own grade. Everything runs from **the 4090**,
because that is where the trained model (`models/clean_v1_A_ce_512/model.safetensors`) and the
IDRiD download (`data/idrid/`) live.

```
SHIP  4090: gcloud builds submit --> Cloud Build --> Artifact Registry --> Cloud Run
RUN   browser --HTTPS--> Cloud Run "dr-workbench" (web UI + FastAPI + model, own service account)
                           |--> Cloud SQL for PostgreSQL 16   cases, grades, edit history, AI scores
                           |--> Cloud Storage bucket          fundus images (mounted at /data/images)
                           |--> Secret Manager                database URL, token signing key
                           '--> Google sign-in                ID token verified by the API
```

What the 4090 does **not** need: Docker (Cloud Build builds the image in Google Cloud), bun
(the built web UI is committed in `web/`; its source is in `frontend/`), a GPU for the cloud part
(the cloud runs on CPU; the GPU is only used for the optional local check in step 3).

**Status (31 Dec 2026): not deployed.** Everything this guide creates was exported and deleted
to stop the charges (about USD 10 a month, mostly Cloud SQL). The public demo now runs for free on
GitHub Pages (README, "GitHub Pages demo"). The scripts are unchanged: follow this guide to bring
the workbench back. On a machine other than the 4090, get the weights first with
`hf download rmsandu/dr-grading-swinv2-tiny-512 --local-dir models/clean_v1_A_ce_512`.

Status (8 Dec): CI tests every push, including the Cloud Run Docker image against PostgreSQL 16
(random-weights model, mocked Google token). The real weights pass `tests/test_real_model.py` on
the 4090 (all 516 IDRiD photos graded, metrics match the offline evaluation). Not yet run against a
real Google Cloud project or a real Google sign-in: that is what this guide does.

---

## Step 0. Update the 4090

Deploy from **gpu-swin-training** (it is the working main branch; `main` is still the initial
commit). Merge any open pull request into it first and check that its CI run is green
(GitHub → Actions). Then, on the 4090:

```bash
cd <your repo folder on the 4090>
git checkout gpu-swin-training
git pull
git status                                       # must be clean: Cloud Build uploads this folder
ls models/clean_v1_A_ce_512/model.safetensors   # must exist (~110 MB)
ls data/idrid                                    # the IDRiD "B. Disease Grading" download
ls web/_shell.html                               # the built web UI (comes with the merge)
```

If `data/idrid` is somewhere else, pass that path in steps 3 and 7.

## Step 1. Install and log in to the gcloud CLI (once)

Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install (Linux: the
"Debian/Ubuntu" or "Linux" tarball instructions; on Windows use it inside WSL, where the repo is).

If the 4090 has no browser (you reach it over SSH), use `--no-browser`:

```bash
gcloud auth login --no-browser          # prints a command to run on a machine with a browser
gcloud projects list                    # check that you see your project
```

You need a Google Cloud project **with billing enabled** and the Owner role on it (you have that
on your own project). If you do not have a project yet: console.cloud.google.com → project picker →
New project, then Billing → link a billing account.

## Step 2. Create the Google sign-in client (console, ~5 min)

1. https://console.cloud.google.com → select your project → **APIs & Services → OAuth consent
   screen** (also shown as *Google Auth Platform*). Click *Get started*:
   - App name: `DR grading workbench`; support email: yours.
   - Audience: **External**.
   - Contact email: yours. Accept and *Create*.
2. **Audience** page → *Test users* → *Add users*: your own Gmail and each doctor's Google
   address. While the app is in "Testing", only these accounts can sign in. (You can also click
   *Publish app*; it only asks for name and email, so no Google review is needed.)
3. **Clients** (or *Credentials → Create credentials → OAuth client ID*):
   - Application type: **Web application**, name `dr-workbench`.
   - Authorized JavaScript origins: add `http://localhost:8080` for now. The Cloud Run URL is
     added in step 6, once it exists.
   - Authorized redirect URIs: leave empty.
   - *Create*, then copy the **Client ID** (`1234...-abc.apps.googleusercontent.com`). It is not a
     secret; there is no client secret to keep.

## Step 3. Local check on the 4090 (recommended, ~5 min, free)

Runs the exact import + scoring that the cloud job will run, but into a throw-away SQLite file on
the GPU. It confirms the real weights and the IDRiD files before you pay for anything.

```bash
pip install -r requirements-serve.txt   # in the training env (torch is already there)
pytest tests/test_real_model.py -q      # ~1 min: the served model on all 516 IDRiD photos
DATABASE_URL=sqlite:////tmp/dr_check.db IMAGE_DIR=/tmp/dr_check_images \
  python scripts/import_idrid_to_db.py --idrid-dir data/idrid --score --device cuda
```

Expected output: `510 unique IDRiD photos; 6 byte-identical copies left out`, then the 4
quality-gate examples, each `ungradable (black)` or `ungradable (noisy)`, then the agreement
with the IDRiD labels. It should be close to the offline evaluation (QWK 0.815, referable
sensitivity/specificity 0.898/0.943 on all 516 entries; 510 photos here, so small differences are
expected). **If it is far off, stop and send me the output.**

Optional: look at the app locally first (same code as the cloud):

```bash
SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))") \
DATABASE_URL=sqlite:////tmp/dr_check.db IMAGE_DIR=/tmp/dr_check_images \
GOOGLE_CLIENT_ID=<client id from step 2> ADMIN_EMAILS=you@gmail.com \
  uvicorn api.main:app --port 8080
# over SSH from the Mac: ssh -L 8080:localhost:8080 <4090>  then open http://localhost:8080
```

## Step 4. Deploy (one script, ~15–20 min the first time)

Put the settings in `deploy/deploy.env` once (git-ignored, never uploaded); every deploy script
reads it. `PROJECT_ID` may stay empty if `gcloud config get-value project` is already right.

```bash
cp deploy/deploy.env.example deploy/deploy.env
nano deploy/deploy.env      # PROJECT_ID, GOOGLE_CLIENT_ID, ADMIN_EMAILS, ALLOWED_EMAILS (real addresses only)
bash deploy/gcp_deploy.sh
```

Exported shell variables still work, but values in `deploy/deploy.env` win over them.

What it does, in order (safe to re-run; it reuses what already exists):

| # | Creates | Name |
|---|---|---|
| 1 | Enables APIs | Cloud Run, Cloud Build, Artifact Registry, Cloud SQL Admin, Secret Manager, Storage |
| 2 | Service account the app runs as | `dr-workbench@PROJECT.iam.gserviceaccount.com` |
| 3 | Private image bucket | `PROJECT-dr-images` |
| 4 | Cloud SQL PostgreSQL 16, smallest tier (takes ~10 min) | instance `dr-pg`, database `dr` |
| 5 | Secrets (random DB password, token key) | `dr-database-url`, `dr-secret-key` |
| 6 | Docker repo | Artifact Registry `dr` |
| 7 | Builds the image in Cloud Build (uploads ~150 MB, mostly the model) | `dr-workbench:<timestamp>` |
| 8 | Deploys the web app (2 CPU, 2 GiB, 0–2 instances, public URL, Google sign-in) | Cloud Run service `dr-workbench` |
| 9 | Deploys the import job (not run yet) | Cloud Run job `dr-import` |
| 10 | Smoke test of the new service (`scripts/smoke_test.py`, waits for the model to load) | prints `[ok]` / `[FAIL]` lines |

At the end it prints `Deployed: https://dr-workbench-....run.app`. Note that URL. The smoke test
needs no data and no sign-in; every line should be `[ok]`. Before step 6, "Google sign-in is
configured" is `[ok]` too (it only checks the client ID is set, not the origin).

Re-running step 4 (for example after a code change) sets the service's environment variables to
the values in `deploy/deploy.env` (or exported), so keep that file up to date. The database and
the secrets are kept.

The model is not reachable from outside: it runs only inside the service, in the import job
(step 5) and when a signed-in user clicks *Score new photos* (`POST /api/score`; it fills in
missing AI scores and reveals nothing, so blinding holds). There is no public
"photo in, grade out" route. See "When the model runs" below.

## Step 5. Load IDRiD into the cloud (~10–20 min)

```bash
bash deploy/gcp_import.sh data/idrid          # reads deploy/deploy.env
```

This uploads to the bucket (`idrid-raw/`) only the labelled IDRiD data, nothing else from the
download (no zip, no licence files):

| In the bucket | What |
|---|---|
| `idrid-raw/B. Disease Grading/1. Original Images/` | the 516 photos (`.jpg` only) |
| `idrid-raw/B. Disease Grading/2. Groundtruths/` | the 2 IDRiD label CSVs (DR grade, DME risk) |
| `idrid-raw/idrid_metadata_synthetic_v1.csv` | synthetic patient ID and age, eye (from `data/splits/idrid/`) |
| `eam-raw/` | the 2 black EAM example frames (from `data/eam/augmented_resized_V2`, or set `EAM_DIR`) |

If the script finds other files under `idrid-raw/` (left from an earlier upload), it lists them
with the `gcloud storage rm` command to delete them; the job ignores them.

Uploading scores nothing. The scoring happens afterwards, in the `dr-import` job on CPU, which
reads the photos and both CSVs from the bucket and, for each of the 510 unique photos (6
byte-identical copies are dropped): joins photo, label and synthetic metadata (it stops if a photo
has no metadata row or the grades disagree), writes a 1024 px copy to the bucket, writes the
`cases` and `ground_truth` rows to Cloud SQL, runs the model on the original photo and stores the
AI score. Then it adds the 4 quality-gate examples (below), which the quality gate marks
"ungradable" before the model runs. The script prints the command to read the job log. **Check the agreement line matches step 3.**

## Step 6. Allow Google sign-in on the Cloud Run URL

Console → Google Auth Platform → **Clients** → `dr-workbench` → Authorized JavaScript origins →
add the URL from step 4 exactly (`https://dr-workbench-....run.app`, no trailing slash) → Save.
It can take a few minutes to take effect.

## Step 7. First sign-in and smoke test

1. Open the URL → *Sign in with Google* with your `ADMIN_EMAILS` account. You are admin.
2. The case list shows 510 IDRiD cases (patient ID and age are **synthetic**, flagged in the data),
   plus the 4 quality-gate examples `QC-BLACK-01/02` and `QC-NOISE-01/02`.
3. Grade one case: the AI grade appears only after you save. Check the admin panel (ground
   truth, agreement). *Score new photos* on the dashboard should say all photos already have an
   AI score (the import job scored them); every signed-in user sees that button.
4. Ask one doctor to sign in from their phone or laptop; they become a clinician automatically.
   Anyone not on `ALLOWED_EMAILS` gets "not on the list of demo users".

Change who may sign in later (no rebuild):

```bash
gcloud run services update dr-workbench --region europe-west6 \
  --update-env-vars '^;^ALLOWED_EMAILS=a@gmail.com,b@gmail.com'
```

## Step 8. Demo day (9 Dec)

```bash
# morning: keep one instance warm (no cold start while you present)
gcloud run services update dr-workbench --region europe-west6 --min-instances 1
# after the talk
gcloud run services update dr-workbench --region europe-west6 --min-instances 0
```

Fallback if the network or Google fails: the Mac stack at http://localhost:8080 with email +
password (`docs/local_stack_guide.md`).

## Step 9. After the demo: keep the grades, then delete everything

```bash
# optional: export the database (grades, history) to the bucket, then download it
gcloud sql export sql dr-pg gs://<PROJECT>-dr-images/export/dr.sql.gz --database dr
gcloud storage cp gs://<PROJECT>-dr-images/export/dr.sql.gz .
# the export may first ask you to grant the Cloud SQL service account access to the bucket;
# gcloud prints the exact command.

bash deploy/gcp_teardown.sh   # reads deploy/deploy.env; asks before each delete
```

Cloud SQL is billed for every hour it exists, so do not forget this step. Cloud Run costs only
while it serves requests (unless min-instances is 1). Current prices: the
[Google Cloud pricing calculator](https://cloud.google.com/products/calculator). I have not
written numbers here because they change.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Google button: "origin is not allowed" / error 400 | Step 6 not done, or the URL differs (http vs https, trailing slash). Wait a few minutes after saving. |
| "Access blocked: app has not completed verification" | The account is not a test user (step 2.2) and the app is not published. |
| "x@gmail.com is not on the list of demo users" | Add it to `ALLOWED_EMAILS` (step 7). |
| Cloud Build fails with a permission error on a new project | New projects build with the Compute Engine default service account. Grant it the builder role: `gcloud projects add-iam-policy-binding $PROJECT_ID --member serviceAccount:$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')-compute@developer.gserviceaccount.com --role roles/cloudbuild.builds.builder`, then re-run step 4. |
| `--allow-unauthenticated` refused | An organization policy blocks public services (only on company/university accounts). Use a personal project. |
| New revision does not start; log says "SECRET_KEY must be set" | The service lost its secret binding (for example after a manual deploy without `--set-secrets`). Re-run step 4, which binds `dr-secret-key`. The previous revision keeps serving until then. |
| Smoke test `[FAIL]` after step 4 | Read the failing line; then the logs (next row). "sign-up is closed" failing means `ALLOW_SIGNUP` is not `0`. |
| Page loads, then "Cannot reach the backend" | Check logs: `gcloud run services logs read dr-workbench --region europe-west6 --limit 50`. |
| Import job failed | `gcloud run jobs executions list --job dr-import --region europe-west6`, then the logs command `gcp_import.sh` printed. Re-running is safe (it updates existing rows instead of adding duplicates). |
| First request after a pause is slow | Cold start (model load). Use min-instances 1 on demo day. |

## When the model runs: AI scores are computed in advance

Clicking *Submit grade & reveal AI score* does **not** run the model. Every AI score is computed
beforehand and stored in the `ai_scores` table; the button only unlocks the stored one:

1. The UI sends your grade to `PUT /api/grades/{image_id}` (`api/data.py`). It stores the grade and
   an edit-history entry; it does not touch the model.
2. The UI reloads `GET /api/workbench`. That route returns a stored AI score only for photos you
   have graded (admins see all). Your grade now exists, so this photo's score is included and shown.

Where the scores are computed: in Google Cloud, on CPU, but **not during deployment**.
`gcp_deploy.sh` builds and deploys and scores nothing; the scores come from the import job that
`gcp_import.sh` starts afterwards.

| | Runs on | What it does |
|---|---|---|
| `gcp_deploy.sh` (step 4) | Cloud Build, then Cloud Run | Builds the container image (code and model weights), deploys the website and defines the `dr-import` job without running it. **No scoring.** |
| `gcp_import.sh` (step 5) | **Cloud Run job `dr-import`**: Zurich, 2 CPU, 4 GiB, no GPU; runs once and stops | Reads the original photos from the bucket, runs the model on each, writes the scores to Cloud SQL and prints the agreement with the IDRiD labels. **All 514 stored scores come from here**: 510 IDRiD photos and the 4 quality-gate examples. |
| _Score new photos_ on the dashboard (`POST /api/score`) | **The website service `dr-workbench`** (Cloud Run, 2 CPU) | Any signed-in user. Scores up to 5 photos that have no AI score yet (for example photos an admin uploaded later), inside the running website. Returns only counts, never a grade. |

The job runs the same container image as the website, only with another command (the import
script instead of the web server), so the model and the preprocessing are exactly the ones the
website uses. The 4090 is used only for the optional local check in step 3, which writes to a
throw-away SQLite file in `/tmp` that is never uploaded: every score in the cloud database was
computed on CPU in Google Cloud.

The website itself only reads stored scores. A photo without one keeps showing "AI Score:
Blinded" after it is graded, until someone clicks _Score new photos_.

Why in advance rather than at each click:

- **Blinding is enforced by the server.** The browser never receives a score before the grade is
  saved, so nothing can leak through the UI.
- **Every clinician is compared with the same prediction**, not one recomputed per click.
- **The reveal is instant.** Cloud Run has 2 CPUs and may start from zero instances, so running
  the model at each click would make every reveal wait several seconds.
- **The scores are checked before the demo.** The import job compares all of them with the IDRiD
  labels and prints the agreement (QWK).

The cost: a new model version needs the photos scored again. `POST /api/score` only fills in
missing scores; it never replaces existing ones.

## Quality gate: what the AI does with unreadable photos

Before the model runs, every photo passes a lenient quality gate (`src/quality_gate.py`; rules in
`docs/data_overview.md` section 5). All 516 IDRiD photos pass.

- **Refused ("ungradable")**: black frames and photos buried in noise. The model is not run. The AI
  score is stored with `status = 'ungradable'`, **no grade, confidence or probabilities**, and the
  reason in `ai_scores.quality_reason`. Without the gate the model would call such photos No DR at
  70–98% confidence (`docs/noise_failure_mode.md`).
- **Graded with a warning** (tier `poor`): grainy (noise 3–8), blurry, very dark, over-exposed. The
  warning text is in `quality_reason`. On grainy and blurry photos the model tends to grade too low.
- **Demo examples:** 4 cases with `dataset = 'quality-example'` and no ground truth: 2 real black
  EyePACS frames and 2 IDRiD PDR photos buried in noise (`src/quality_examples.py`). The import adds
  them; `--no-examples` leaves them out.
- **In the UI:** `/api/workbench` returns refused photos under `aiUngradable`, not `aiScores`
  (a UI built before the gate expects a grade in every AI score). Blinding applies to both. After
  the clinician saves a grade, the viewer shows "AI grade: Ungradable · no AI grade" and the gate's
  reason. The case list shows "Ungradable · no AI grade" and agreement "Not assessed". Refused
  photos are left out of the agreement metrics, and the CSV export writes `ai_grade = ungradable`.
  A photo graded with a warning shows the warning text under its AI grade. The admin panel lists
  the refused photos with their reasons.
- **Older databases** get the nullable grade and the `quality_reason` column on the next start
  (`api/db.py upgrade_ai_scores`). On a SQLite file the `ai_scores` table is recreated, so re-run
  the scoring.

## Updating after a code change

Backend change: `git pull` on the 4090, then re-run step 4 (new revision, same data).
UI change (source in `frontend/`): rebuild the committed UI with `bash deploy/build_web.sh` (needs
bun), commit `frontend/` and `web/` together, re-run step 4.

## Tests and checks

- **CI** (`.github/workflows/ci.yml`, every push): backend tests on SQLite and the data API tests on
  PostgreSQL 16; UI type check and tests; a check that the committed `web/` matches a fresh build
  of `frontend/`; and the Cloud Run Docker image, built with a tiny random-weights model, started
  against PostgreSQL and checked with `scripts/smoke_test.py`. The image must also refuse to start
  without `SECRET_KEY`.
- **On the 4090** `pytest` also runs `tests/test_real_model.py`: the served model on all 516 IDRiD
  photos must reproduce `eval_summary.json` (QWK, accuracy, referable sensitivity/specificity within
  0.01; about a minute on the GPU). It is skipped where the weights or IDRiD are missing.
- **Backend and UI agree** on the `/api/workbench` response through
  `frontend/src/test/fixtures/workbench.json`: `tests/test_data_api.py` fails when the response
  changes shape, `frontend/src/test/backend-contract.test.tsx` when the UI no longer fits it.
  After an intended change: `UPDATE_CONTRACT_FIXTURE=1 pytest tests/test_data_api.py -k fixture`.
- **After deploying** `deploy/gcp_deploy.sh` runs `scripts/smoke_test.py` against the service URL
  (health, UI and assets, Google sign-in configured, sign-up closed, sign-in required). Run it by
  hand any time: `python3 scripts/smoke_test.py <URL> --signup closed --expect-google`.
- The service refuses to start on Cloud Run (or in the Docker image) without a `SECRET_KEY` of at
  least 32 characters, so tokens are never signed with the development key from the source code.

## Where the pieces are

- `deploy/gcp_deploy.sh`, `deploy/gcp_import.sh`, `deploy/gcp_teardown.sh`, `deploy/build_web.sh`
- `api/` (FastAPI: data routes under `/api`, Google sign-in, serves `web/`), `src/inference.py` (model)
- `scripts/import_idrid_to_db.py` (validated IDRiD import + scoring), `scripts/idrid_catalog.py`
  (joins IDRiD with the frozen metadata, drops the 6 byte-identical pairs)
- `frontend/` UI source (React + Vite; moved here from the `rmsandu/retina-review` repo with its
  history), `web/` its committed build (see `web/BUILD_INFO`)
- Local / hospital setup: `docs/local_stack_guide.md`

The earlier Supabase/Lovable Cloud path (upload and scoring scripts, `/predict/storage`,
`supabase/schema.sql`) and the public model route `POST /predict` (left from that path; the
workbench never called it) were removed; they live only in the git history.
