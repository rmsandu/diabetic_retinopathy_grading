# Serving guide: model API on Cloud Run, data and UI in Lovable Cloud

Your app runs on **Lovable Cloud**. It is built on Supabase, but there is no Supabase dashboard,
no SQL editor and no login of your own, and nothing to install locally. Everything a Supabase
dashboard would do happens inside Lovable:

| What | Where in Lovable |
|---|---|
| Tables and data (cases, grades, edit history, AI scores, IDRiD labels) | Backend view > Database |
| Fundus images | Backend view > Storage |
| User accounts and roles | Backend view > Users |
| Access rules (RLS) | Database > Manage > Policies |
| API keys and other secrets | More > Secrets |
| Schema changes | ask Lovable in the chat (it writes the migration) |

**The one consequence that changes the design:** the database's service-role key
(`SUPABASE_SERVICE_ROLE_KEY`) exists, but it is write-only and only Lovable's **edge functions** can
read it ([Lovable docs: secrets](https://docs.lovable.dev/features/secrets)). So scripts on your
4090 cannot write to the database, and the model server should not try. Instead, an edge function
inside Lovable does the database work and calls the model server.

Tested so far (cloud container): the model API with a random-weights copy of the model, the
container build and run, the export and check scripts. **Not tested:** your Lovable project, GCP,
the real weights, and `lovable/grade-image/index.ts` (it has to be adapted to your table names).

## 1. The picture

```mermaid
flowchart LR
    subgraph GPU["4090 (has data/idrid + model.safetensors)"]
        E["upload_idrid_to_supabase.py --dry-run --export-dir<br/>510 resized JPEGs + idrid_cases.csv"]
        B["gcloud run deploy"]
        C["check_ai_scores.py<br/>QWK vs IDRiD labels"]
    end
    subgraph LC["Lovable Cloud"]
        UI["App: list, filter,<br/>Run model, accept/override"]
        F["Edge function grade-image<br/>(has DB key + DR_API_KEY)"]
        ST[("Storage<br/>fundus images")]
        DB[("Database<br/>cases, ai_scores, reviews")]
    end
    subgraph GCP["Google Cloud Run (CPU)"]
        API["FastAPI /predict<br/>needs X-API-Key"]
    end

    E -->|drag into Storage| ST
    E -->|CSV to Lovable chat| DB
    B -->|container with weights| API
    UI -->|Run model / Score all| F
    F -->|download image| ST
    F -->|image + key| API
    API -->|grade, probabilities| F
    F -->|insert AI score| DB
    UI -->|read, write reviews| DB
    DB -->|Export CSV| C
```

```
Demo flow for one case
  Lovable list (cases + latest AI score) -> click a case
     -> "Run model" -> edge function grade-image -> Cloud Run /predict -> AI score saved + shown
     -> doctor clicks Accept or Override + comment -> saved with timestamp
```

Why the AI score is stored and not only shown: the brief asks to filter the list by two or more
criteria. "Referable" or "AI grade = 3" is then an ordinary filter on a column.

## 2. What runs where

| Step | Where | Why |
|---|---|---|
| Export resized IDRiD images + metadata CSV | 4090 or Mac (wherever `data/idrid` is) | needs the images |
| Images into Storage, CSV into the database | Lovable (browser) | only Lovable can write there |
| Build + deploy the model container | 4090 (x86, like Cloud Run) | needs `model.safetensors` (git-ignored, only on the 4090) |
| Secrets, edge function, buttons | Lovable (browser + chat) | |
| Check AI scores against IDRiD labels | anywhere with this repo | needs only the exported CSV |
| Local fallback for the demo | Mac | copy the model folder (~110 MB) to the Mac once |

## 3. Steps

### 3.1 Images and metadata into Lovable (skip what is already there)

If the IDRiD images and their labels are already in your Lovable Storage and tables, skip to 3.2.
Otherwise, on the machine with `data/idrid`:

```bash
uv pip install -r requirements-serve.txt
python scripts/upload_idrid_to_supabase.py --dry-run --export-dir export/
```

This needs no credentials. It writes `export/idrid/IDRID-I-xxxx.jpg` (510 photos, longest side
1024 px; 6 byte-identical IDRiD pairs are dropped and listed) and `export/idrid_cases.csv` with
`image_id`, `patient_id`, `eye`, `age`, the synthetic flags, `true_grade`, `dme_grade` and
`image_path`. Then in Lovable:

1. Backend > Storage: drag the `export/idrid/` folder into your fundus-image bucket, so the files
   end up at the `image_path` the CSV names (`idrid/IDRID-I-0001.jpg`, ...). I have not seen
   Lovable's Storage view, so I don't know if it takes a whole folder at once; if not, ask the
   Lovable chat for an admin page that uploads many files into `idrid/`.
2. In the Lovable chat, attach `idrid_cases.csv` and paste:

> Import the attached CSV into the cases table, one row per line, keyed on image_id. Map columns
> to the existing ones (true_grade is the IDRiD reference grade, image_path is the object path in
> the fundus bucket). Keep patient_id_synthetic and age_synthetic as boolean columns and show a
> "synthetic" badge next to patient ID and age in the case list. Do not create duplicates if a
> row with the same image_id exists.

The metadata comes from the frozen `data/splits/idrid/idrid_metadata_synthetic_v1.csv`:
`patient_id` and `age` are **synthetic**, `eye` is **derived** from the optic-disc side. Say so in
the talk. All 516 IDRiD images are our external test set; `source_folder` only records which
IDRiD folder a file came from.

### 3.2 Deploy the model API to Cloud Run (from the 4090)

```bash
gcloud auth login && gcloud config set project <PROJECT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# A random key that only Cloud Run and the Lovable edge function will know
export DR_API_KEY=$(openssl rand -hex 32); echo "$DR_API_KEY"   # copy it for step 3.3

# Optional: test the container locally first
docker build -t dr-api . && docker run --rm -p 8080:8080 -e API_KEY=$DR_API_KEY dr-api
curl localhost:8080/health
curl -H "X-API-Key: $DR_API_KEY" -F file=@<path to an IDRiD .jpg> localhost:8080/predict

gcloud run deploy dr-api \
  --source . \
  --region <REGION, e.g. europe-west6> \
  --memory 2Gi --cpu 2 \
  --min-instances 0 --max-instances 2 \
  --allow-unauthenticated \
  --set-env-vars API_KEY=$DR_API_KEY
```

- No database settings: the model server never touches Lovable's database.
- `--allow-unauthenticated` lets the edge function reach the URL; `/predict` still answers 401
  without the right `X-API-Key`. `/health` stays open so you can check the service.
- `--source .` sends the folder to Cloud Build, which uses the `Dockerfile`. `.gcloudignore`
  makes sure `model.safetensors` is uploaded (`.gitignore` would otherwise exclude it).
- On demo day: `gcloud run services update dr-api --min-instances 1 --region ...` so the first
  click does not wait for a cold start; set it back to 0 afterwards (an always-on instance is
  billed while idle).
- The deploy prints the URL, `https://dr-api-....run.app`.

Measured in my test container (2 CPUs, random weights, same architecture): startup about 7 s,
about 0.5-0.7 s per 1024-px image after the first request, about 620 MB RAM. Cloud Run will
differ; check `/health` and one `/predict` after deploying.

### 3.3 Two secrets in Lovable

More > Secrets > Add secret:

| Name | Value |
|---|---|
| `DR_API_URL` | the Cloud Run URL, no trailing slash |
| `DR_API_KEY` | the key from step 3.2 |

### 3.4 Edge function and buttons (Lovable chat)

`lovable/grade-image/index.ts` in this repo is reference code for the edge function. Its SCHEMA
block at the top names the tables (`cases`, `ai_scores`, ...); adapt them, or let Lovable do it.
Paste the file into the Lovable chat with:

> Create an edge function called grade-image from the attached code. Adapt the table and column
> names in the SCHEMA block to our existing tables: the cases table, the bucket with the fundus
> images, and the AI scores table (create the AI scores table if it does not exist, with the
> columns the insert uses, one row per model run, and a created_at timestamp). It reads the
> secrets DR_API_URL and DR_API_KEY. Then:
> 1. On the case detail page add a "Run model" button that calls
>    supabase.functions.invoke("grade-image", { body: { case_id } }) and shows: pred_label,
>    confidence, a bar chart of probabilities, p_referable as "Referable DR probability", a
>    warning badge with uncertainty_reason if uncertain is true, "Image quality insufficient"
>    instead of a grade if status is "ungradable", the model_version, and always the disclaimer.
> 2. In the case list show the latest AI score per case and allow filtering by AI grade,
>    referable, eye and age range.
> 3. Add an admin-only "Score all unscored cases" button that calls grade-image for each case
>    without an AI score, three at a time, with a progress bar.

The function checks that the caller is signed in, so the buttons work only for logged-in users.

Response shape (abridged):

```json
{"status": "graded", "pred_grade": 2, "pred_label": "Moderate NPDR", "confidence": 0.71,
 "probabilities": {"No DR": 0.05, "Mild NPDR": 0.12, "Moderate NPDR": 0.71, "Severe NPDR": 0.09, "Proliferative DR": 0.03},
 "p_referable": 0.83, "referable": true, "uncertain": false, "uncertainty_reason": null,
 "quality": {"tier": "ok", "flags": [], "measures": {...}},
 "model_version": "clean_v1_A_ce_512@<sha>", "grade_description": "...", "disclaimer": "..."}
```

(Numbers above are made up to show the format.)

### 3.5 Score everything

Click "Score all unscored cases" once. 510 images at roughly a second each is several minutes
on Cloud Run (estimate, not measured).

### 3.6 Check the stored AI scores against IDRiD

Backend > Database > the AI-scores table (or a view that joins it with the cases' true grade) >
Export CSV. Then, anywhere with this repo:

```bash
python scripts/check_ai_scores.py ai_scores.csv --true-col true_grade --pred-col pred_grade
```

It prints accuracy, QWK, referable sensitivity/specificity and the confusion matrix next to the
offline evaluation (IDRiD QWK 0.815, sens/spec 0.898/0.943 on all 516 originals). Expect small
differences (510 vs 516 images, 1024-px copies). **A large gap means something in the served path
is wrong** (for example images matched to the wrong case): tell me before the demo.

## 4. Demo fallback on the Mac

The edge function runs in Lovable's cloud, so it **cannot** reach `localhost` on your Mac. Two
fallbacks, both need the model folder copied from the 4090 once:

```bash
# Run the API on the Mac (MPS GPU, no Docker)
uv pip install -r requirements-serve.txt
MODEL_DIR=models/clean_v1_A_ce_512 API_KEY=$DR_API_KEY uv run uvicorn api.main:app --port 8080
```

- **A. Keep Lovable, tunnel to the Mac.** A tunnel such as `cloudflared tunnel --url
  http://localhost:8080` prints a public https URL; put it into the `DR_API_URL` secret. Not
  tested here; try it before the talk if you want this option.
- **B. Leave Lovable out.** The AI scores are already stored, so the list, filters and reviews keep
  working even if Cloud Run is down; only "Run model" fails. The brief also allows
  Streamlit/Gradio, so the existing Streamlit app on the Mac is the last fallback.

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
- **1024-px storage copies** are resized twice (4288 -> 1024 -> 512). Step 3.6 measures whether
  that matters.
- **Open endpoint, key-protected**: Cloud Run is `--allow-unauthenticated`, so the URL is public,
  but `/predict` needs the `X-API-Key` only the edge function knows. Fine for open data and a demo; a hospital deployment needs auth, private storage, audit
  logging and no PHI leaving the network.

## Appendix: only for a self-managed Supabase project

Not usable on Lovable Cloud (it needs the service-role key outside Lovable). Kept for a later move
to your own Supabase project: `supabase/schema.sql`, `upload_idrid_to_supabase.py` without
`--dry-run` (uploads with a duplicate guard), `scripts/score_supabase.py` (scores and writes back),
and the API's `/predict/storage` endpoint (needs `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`).

### Upload IDRiD to your own Supabase (510 unique images)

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
  block 4 of `supabase/schema.sql`).
- **Metadata comes from the committed table** `data/splits/idrid/idrid_metadata_synthetic_v1.csv`
  (`scripts/build_idrid_metadata.py`): `image_id` IDRID-I-0001..0516, `patient_id` and `age`
  **synthetic** (flagged per row), `eye` **derived** from the optic-disc side (`eye_method`). The
  script joins it to the image files and stops if a file is missing or a grade disagrees. Show
  the synthetic flags in the UI and say it in the talk.
- All 516 are our external test set; `source_folder` only records which IDRiD folder the file
  came from (IDRiD reuses file names across its two folders).
- Re-running is safe: unchanged images are skipped, and rows keep any predictions already written.
- The committed CSV is also the brief's "CSV is fine" fallback if Supabase is down.

### Score all rows and write back (own Supabase only)

```bash
python scripts/score_supabase.py --source local    # original IDRiD files = validated pipeline
python scripts/score_supabase.py --source storage --dry-run   # 1024-px copies, compare only
```

The script prints QWK and referable sensitivity/specificity against IDRiD's grades. With
`--source local` it should come out at the `eval_summary.json` numbers for this model (IDRiD QWK
0.815, referable sens/spec 0.898/0.943). **If it does not, stop and tell me**: it would mean the
serving path differs from the evaluated one. The `--source storage --dry-run` line tells you how
much the 1024-px copies (what the UI shows and the API scores) change the result. Not measured yet.

