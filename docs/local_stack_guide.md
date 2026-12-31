# Own SQL backend: run the workbench on your Mac, a hospital server or the cloud

The workbench no longer depends on Lovable Cloud. The data lives in **PostgreSQL** (plain SQL,
any SQL client works), the API and the model run in **one FastAPI service**, and the frontend
(source in `frontend/`) talks only to that API. The same setup runs:

| Where | How |
|---|---|
| MacBook (demo + fallback) | `docker compose up` (Postgres + API), or no Docker at all with SQLite |
| Hospital server next to the PACS | the same `docker compose up`; nothing leaves the machine |
| Cloud (link for the doctors) | the same container on Cloud Run + Cloud SQL, Google sign-in: `docs/serving_guide.md` |

```
 Browser ──► one URL (http://localhost:8080 or the Cloud Run URL)
               │  /        the web UI (frontend/, built into ./web)
               │  /api/*   fetch + Bearer token
               ▼
            FastAPI  (this repo, api/)        all data routes below live under /api
              ├── /auth/*          Google sign-in or email + password, 12 h tokens
              ├── /workbench       cases, own grades + history, AI scores (blinded)
              ├── /grades/{id}     save grade + append to edit history
              ├── /ground-truth    IDRiD labels (admin only)
              ├── /images/{id}     signed, expiring image links
              ├── /admin/images    upload images (admin)
              └── /score           run the model on unscored images (any signed-in user)
              │
              ├──► PostgreSQL: users, cases, grades, grade_modifications, ai_scores, ground_truth
              └──► image folder (IMAGE_DIR): idrid/IDRID-I-0001.jpg ...
```

What Supabase's row-level security did is now enforced in the API and covered by tests
(`tests/test_data_api.py`): a clinician sees an AI score only after saving their own grade,
ground truth and uploads are admin-only, and every grade save adds a row to
`grade_modifications` (audit trail).

## 1. On the Mac with Docker (recommended fallback)

You need: Docker Desktop, this repo, the model folder `models/clean_v1_A_ce_512/` (it has
`model.safetensors`, ~110 MB) and the IDRiD download in `data/idrid/`. Both are free downloads:

```bash
hf download rmsandu/dr-grading-swinv2-tiny-512 --local-dir models/clean_v1_A_ce_512   # pip install huggingface_hub
python scripts/download_data.py --dataset idrid --data-dir data                       # Zenodo, checksum-verified
```

```bash
cd ~/develop/retina_DR            # this repo
cp .env.example .env              # set SECRET_KEY and POSTGRES_PASSWORD (command is in the file)
docker compose up -d --build      # Postgres + API on http://localhost:8080 (API docs: /docs)

# Load IDRiD: 510 images + synthetic/derived metadata + labels + AI scores (validated pipeline)
docker compose run --rm api python scripts/import_idrid_to_db.py --idrid-dir /idrid --score
```

The import prints the AI agreement with IDRiD. It should be close to the offline evaluation
(QWK 0.815, referable sens/spec 0.898/0.943 on all 516). A large gap means something is wrong.

It also adds the 4 quality-gate demo examples (`QC-…`, stored as "ungradable"; see the "Quality
gate" section of `docs/serving_guide.md`). Inside the container `data/eam` is not mounted, so only
the 2 noisy examples are added. Add `--eam-dir <folder>` with the EAM images mounted to get the 2
black frames as well, or `--no-examples` to skip all 4.

**The web UI is served by the same container**, so there is one address. The built UI is
committed in `web/`; rebuild it only after changing `frontend/` (needs [bun](https://bun.sh)):

```bash
bash deploy/build_web.sh                     # frontend/ -> ./web, baked into the image
docker compose up -d --build
docker compose exec api python -m api.manage create-user --email you@example.org --role admin
```

Open http://localhost:8080 and sign in. Accounts: either create them from the terminal as above
(`--role clinician` for doctors), or use the page's "Create one" while `ALLOW_SIGNUP=1` (the
default in `.env.example`; **the first account becomes admin**) and set it to `0` afterwards.
Google sign-in also works locally if you set `GOOGLE_CLIENT_ID` in `.env` and add
`http://localhost:8080` to the OAuth client's origins; without internet, email + password still works.

For UI development with hot reload instead: `VITE_API_URL=http://localhost:8080/api bunx vite dev --port 5173`
in `frontend/` (port 5173 because the API has 8080).

**SQL access.** Postgres listens on `127.0.0.1:5432` (only this machine). Connect with any client:
`psql postgresql://dr:<POSTGRES_PASSWORD>@localhost:5432/dr`, DBeaver, TablePlus, or pandas.
Backup: `docker compose exec db pg_dump -U dr dr > backup.sql`.

## 2. On the Mac without Docker (last-resort fallback, SQLite)

```bash
cd ~/develop/retina_DR
uv pip install -r requirements-serve.txt
export SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))") ALLOW_SIGNUP=1
# DATABASE_URL unset -> SQLite file data/workbench.db; IMAGE_DIR defaults to data/images
python scripts/import_idrid_to_db.py --score          # uses the Mac GPU (MPS) for scoring
MODEL_DIR=models/clean_v1_A_ce_512 uvicorn api.main:app --port 8080   # serves ./web too, if built
```

UI as in section 1 (`deploy/build_web.sh` once, then http://localhost:8080). SQLite is still SQL (`sqlite3 data/workbench.db`), just a single file.

## 3. Hospital server (next to the PACS)

Same as section 1 on a Linux server. Things to change for real patient data, not done here:
- put the API and the frontend behind the hospital's reverse proxy with HTTPS;
- replace Google / email sign-in with the hospital's single sign-on (OIDC/SAML);
- image import from the PACS via DICOM (e.g. a DICOM router or Orthanc) instead of IDRiD files;
- backups, audit-log retention, and access reviews per hospital policy.

## 4. Cloud (link for the doctors)

See `docs/serving_guide.md`: the same container on Cloud Run, Cloud SQL for PostgreSQL, images
in a Cloud Storage bucket, secrets in Secret Manager, Google sign-in. Three scripts in `deploy/`.

## 5. What was tested

Automated, on every push: see "Tests and checks" in `docs/serving_guide.md` (backend tests on
SQLite and PostgreSQL 16, UI tests, the Docker image with a smoke test, and on the 4090 the real
weights on all 516 IDRiD photos). The container refuses to start without a `SECRET_KEY` of at
least 32 characters; `.env` must set one.

By hand on 7 Dec:
- `docker compose` stack built and run with a **random-weights** model and 5 synthetic test images:
  import, sign-up, workbench, image loading, saving a grade (row + history in Postgres), AI
  score revealed after the grade, all through the real frontend in a headless browser.
- One-URL mode (UI + `/api` from one uvicorn process): login page with the real Google button,
  email fallback, workbench, signed image links honour `X-Forwarded-Proto: https`.
- **Not tested:** the Mac itself, the cloud path, a real Google sign-in (needs your OAuth client).

## 6. Relation to Lovable

Lovable is no longer needed to run anything. The UI code lives in `frontend/` (moved from
`retina-review`, which Lovable was connected to) and is served from our own container. The old
Lovable Cloud tables were not migrated (they only held sample cases).
