# Serving guide: IDRiD in Supabase, model API on Cloud Run, Lovable UI

This is the end-to-end path from images to a grade on screen. Everything here was tested in a
cloud container with a **random-weights** copy of the model and a **fake Supabase client**
(`tests/test_serving.py`, plus a Docker build and run). Nothing has touched your real Supabase,
GCP or Lovable yet: the steps below are the ones you run yourself.

## 1. The picture

```mermaid
flowchart LR
    subgraph GPU["4090 (has data/idrid + model.safetensors)"]
        U["upload_idrid_to_supabase.py<br/>resize to 1024 px + metadata CSV"]
        S["score_supabase.py<br/>grades all 516, writes back"]
        B["docker build / gcloud run deploy"]
    end
    subgraph SB["Supabase"]
        ST[("Storage bucket<br/>fundus-images")]
        DB[("Postgres<br/>fundus_images, reviews")]
    end
    subgraph GCP["Google Cloud Run (CPU)"]
        API["FastAPI<br/>/predict, /predict/storage"]
    end
    L["Lovable UI<br/>list, filter, accept/override"]

    U -->|images| ST
    U -->|rows| DB
    S -->|predictions| DB
    B -->|container with weights| API
    L -->|read rows, write reviews<br/>anon key| DB
    L -->|show images| ST
    L -->|new image or re-score| API
    API -->|read image| ST
    API -->|optional write-back| DB
```

```
Demo flow for one image
  Lovable list (rows from Postgres, already scored) -> click image
     -> shows stored grade + probabilities + quality
     -> "Re-run model" button -> POST /predict/storage -> fresh result (+ saved if asked)
     -> doctor clicks Accept or Override + comment -> INSERT into reviews (timestamp automatic)
```

**Why predictions are stored, not only computed live:** the brief asks to filter the list by two
or more criteria. Filtering by predicted grade (or "referable", or "uncertain") is one SQL query
if the grade is a column. The API is still there for live scoring of a new upload.

## 2. Your question: does this run on the 4090?

Yes, for the steps that need the weights. `model.safetensors` is git-ignored (`*.safetensors` in
`.gitignore`), so it lives only on the 4090 under `models/clean_v1_A_ce_512/`. Anything that loads
the model or bakes it into a container runs there, or wherever you copy that folder.

| Step | Where | Why |
|---|---|---|
| Run `supabase/schema.sql` | Supabase dashboard (browser) | one-off |
| Upload IDRiD | 4090 or Mac (wherever `data/idrid` is) | needs the images, not the model |
| Score all rows | 4090 | needs weights; GPU makes 516 images quick |
| Build + deploy container | 4090 (x86, like Cloud Run) | needs weights; a Mac build has to emulate amd64 |
| Paste API URL into Lovable | browser | |
| Local fallback for the demo | Mac | copy the model folder (~110 MB) to the Mac once |

## 3. Steps

### 3.0 One-off setup

```bash
git fetch && git checkout <this branch>
uv pip install -r requirements-serve.txt        # adds fastapi, uvicorn, supabase, opencv
export SUPABASE_URL=https://<project-ref>.supabase.co
export SUPABASE_SERVICE_ROLE_KEY=<service role key>   # Settings > API. Never in git or in Lovable.
```

### 3.1 Create the tables

Supabase dashboard > SQL Editor > paste `supabase/schema.sql` > Run. If Lovable already made a
reviews table, delete block 2 before running. The RLS policies at the bottom are **demo-only**
(open data, no login).

The schema adds a duplicate guard: unique indexes on the IDRiD file (`dataset, source_folder,
source_image`), on the photo content (`source_sha256`) and on `image_path`. Creating them fails if
the table already holds duplicates, so on an existing table run `--check` (3.2) first.

### 3.2 Upload IDRiD (510 unique images)

```bash
python scripts/upload_idrid_to_supabase.py --dry-run           # no network: checks the join + resize
python scripts/upload_idrid_to_supabase.py --check             # read-only: duplicates already in Supabase?
python scripts/upload_idrid_to_supabase.py --remove-duplicates # delete duplicate objects it found, upload
python scripts/upload_idrid_to_supabase.py --public-bucket     # upload (stops if duplicates are found)
```

**Duplicates.** Images uploaded by hand (dashboard, other paths or names, resized or not) are found
by `--check`: every object outside `idrid/<image_id>.jpg` is downloaded and matched to the IDRiD
originals by SHA-256 and by the vessel-pattern descriptor (cosine >= 0.9; a 1024-px re-encoded
copy scores ~0.99; two different IDRiD photos score at most 0.48, apart from one re-exposed
shot of the same eye at 0.90). The upload stops while
duplicates exist. `--remove-duplicates` deletes only the duplicate **storage objects** and prints
each path; duplicate **rows** are reported with a ready `delete` statement but never deleted by
the script, because deleting a row also deletes its reviews. Objects that match no IDRiD image are
listed and left alone. Re-running is idempotent: images already uploaded with the same content are
skipped (`--overwrite` to redo).

**IDRiD contains 6 byte-identical file pairs** (3 with different grades, e.g. a.IDRiD_118 grade 0
= b.IDRiD_064 grade 3). The script keeps the first `image_id` of each pair and uploads 510 photos;
it prints the 6 it leaves out.

- `--public-bucket`: simplest for Lovable (plain image URLs). Fine here because IDRiD is open data
  (CC BY 4.0). For patient data you would keep the bucket private and use signed URLs (uncomment
  block 4 of the schema).
- **Metadata comes from the committed table** `data/splits/idrid/idrid_metadata_synthetic_v1.csv`
  (`scripts/build_idrid_metadata.py`): `image_id` IDRID-I-0001..0516, `patient_id` and `age`
  **synthetic** (flagged per row), `eye` **derived** from the optic-disc side (`eye_method`). The
  script joins it to the image files and stops if a file is missing or a grade disagrees. Show
  the synthetic flags in the UI and say it in the talk.
- All 516 are our external test set; `source_folder` only records which IDRiD folder the file
  came from (IDRiD reuses file names across its two folders).
- Re-running is safe: unchanged images are skipped, and rows keep any predictions already written.
- The committed CSV is also the brief's "CSV is fine" fallback if Supabase is down.

### 3.3 Score all rows (writes predictions back)

```bash
python scripts/score_supabase.py --source local    # original IDRiD files = validated pipeline
python scripts/score_supabase.py --source storage --dry-run   # 1024-px copies, compare only
```

The script prints QWK and referable sensitivity/specificity against IDRiD's grades. With
`--source local` it should come out at the `eval_summary.json` numbers for this model (IDRiD QWK
0.815, referable sens/spec 0.898/0.943). **If it does not, stop and tell me**: it would mean the
serving path differs from the evaluated one. The `--source storage --dry-run` line tells you how
much the 1024-px copies (what the UI shows and the API scores) change the result. Not measured yet.

### 3.4 Build and deploy to Cloud Run (from the 4090)

```bash
gcloud auth login && gcloud config set project <PROJECT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Optional: test the container locally first
docker build -t dr-api . && docker run --rm -p 8080:8080 dr-api
curl localhost:8080/health
curl -F file=@data/idrid/<some image>.jpg localhost:8080/predict

# Store the service-role key as a secret (only needed for /predict/storage)
printf '%s' "$SUPABASE_SERVICE_ROLE_KEY" | gcloud secrets create supabase-service-role --data-file=-

gcloud run deploy dr-api \
  --source . \
  --region <REGION, e.g. europe-west6> \
  --memory 2Gi --cpu 2 \
  --min-instances 0 --max-instances 2 \
  --allow-unauthenticated \
  --set-env-vars SUPABASE_URL=$SUPABASE_URL \
  --set-secrets SUPABASE_SERVICE_ROLE_KEY=supabase-service-role:latest
```

- `--source .` sends the folder to Cloud Build, which uses the `Dockerfile`. `.gcloudignore` makes
  sure `model.safetensors` is uploaded (your `.gitignore` would otherwise exclude it).
- The service account Cloud Run uses needs "Secret Manager Secret Accessor" on that secret; the
  deploy command tells you if it is missing.
- On demo day set `--min-instances 1` (`gcloud run services update dr-api --min-instances 1
  --region ...`) so the first click does not wait for a cold start; set it back to 0 afterwards,
  because an always-on instance is billed while idle.
- The deploy prints the service URL, `https://dr-api-....run.app`. That is what Lovable needs.

What I measured here (container limited to 2 CPUs, random weights, same architecture): startup
about 7 s, about 0.5-0.7 s per 1024-px image after the first request, about 620 MB RAM. Cloud
Run timings will differ; check `/health` and one `/predict` after deploying.

### 3.5 Connect Lovable

CORS already allows `*.lovable.app`, `*.lovableproject.com`, `*.lovable.dev` and localhost. If the
browser console still shows a CORS error, add the exact origin it names:
`gcloud run services update dr-api --update-env-vars CORS_ORIGINS=https://<your-app>.lovable.app`.

A prompt you can paste into Lovable:

> Add a "Run model" button to the image detail page. It sends
> `POST {API_URL}/predict/storage` with JSON `{"image_path": row.image_path, "image_id": row.image_id, "save": true}`
> where API_URL is `https://dr-api-....run.app`. Show `pred_label`, `confidence`, a bar chart of
> `probabilities`, `p_referable` as "Referable DR probability", a warning badge if `uncertain`
> is true (show `uncertainty_reason`), and if `status` is "ungradable" show "Image quality
> insufficient" instead of a grade. Always show the `disclaimer` text. Also add an "Upload new
> image" option that sends the file as multipart form field `file` to `POST {API_URL}/predict`.

Response shape (abridged):

```json
{"status": "graded", "pred_grade": 2, "pred_label": "Moderate NPDR", "confidence": 0.71,
 "probabilities": {"No DR": 0.05, "Mild NPDR": 0.12, "Moderate NPDR": 0.71, "Severe NPDR": 0.09, "Proliferative DR": 0.03},
 "p_referable": 0.83, "referable": true, "uncertain": false, "uncertainty_reason": null,
 "quality": {"tier": "ok", "flags": [], "measures": {...}},
 "model_version": "clean_v1_A_ce_512@<sha>", "grade_description": "...", "disclaimer": "..."}
```

(Numbers above are made up to show the format.)

**Supabase Edge Function, optional.** Instead of the browser calling Cloud Run, Lovable can call a
Supabase Edge Function that calls Cloud Run. Worth it only if you set `API_KEY` on the service
(the key then stays server-side, not in browser code) or want the function to write the review
and the prediction in one transaction. For the demo, the direct call is simpler and has one less
moving part.

## 4. Demo fallback on the Mac (no internet needed except for Supabase)

Copy `models/clean_v1_A_ce_512/` from the 4090 to the Mac once (it has `model.safetensors`). Then:

```bash
# Option A: no Docker, uses the Mac GPU (MPS)
uv pip install -r requirements-serve.txt
MODEL_DIR=models/clean_v1_A_ce_512 uv run uvicorn api.main:app --port 8080

# Option B: the same container as Cloud Run (arm64 build, runs natively on the M5)
docker build -t dr-api . && docker run --rm -p 8080:8080 dr-api
```

Point Lovable's API_URL at `http://localhost:8080` (CORS already allows localhost; an `https`
Lovable page may block calls to plain `http://localhost` in some browsers, so test this before the
talk). The brief also allows Streamlit/Gradio, so the existing app on the Mac is the last fallback.

## 5. What the API does to an image, and its limits

```
bytes -> RGB -> quality gate (black / washed out -> "ungradable", no grade)
      -> resize 512x512 bicubic + ImageNet normalisation  (preprocessor_config.json)
      -> SwinV2-tiny -> logits -> softmax(logits / T), T = 1.048 (calibration.json)
      -> grade = argmax, referable = grade >= 2, P(referable) = P(2)+P(3)+P(4)
      -> uncertain if top-1 < 65% or top-1 minus top-2 < 15%
```

Same steps as `scripts/evaluate_model.py`, so the validated numbers apply. Limits to say out loud:

- **Quality gate is a heuristic** (thresholds from `docs/data_overview.md`). It catches black and
  washed-out frames, but a random-noise image passed it in my test (tier "ok"), and the model gives
  noise a confident "No DR" (eval sanity check). It is not an out-of-distribution detector.
- **Referable = argmax grade >= 2**, the rule behind the reported sens/spec. A threshold on
  P(referable) tuned on clean val would be better (see results page) but is not fitted for this
  model yet, so the API reports the probability and keeps the validated rule.
- **1024-px storage copies** are resized twice (4288 -> 1024 -> 512). Step 3.3 measures whether
  that matters.
- **Open endpoints**: `--allow-unauthenticated` plus demo RLS means anyone with the URL can call
  it. Fine for open data and a demo; a hospital deployment needs auth, private storage, audit
  logging and no PHI leaving the network.
