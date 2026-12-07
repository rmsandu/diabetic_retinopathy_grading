# Own SQL backend: run the workbench on your Mac, a hospital server or the cloud

The workbench no longer depends on Lovable Cloud. The data lives in **PostgreSQL** (plain SQL,
any SQL client works), the API and the model run in **one FastAPI service**, and the frontend
(repo `retina-review`) talks only to that API. The same setup runs:

| Where | How |
|---|---|
| MacBook (demo + fallback) | `docker compose up` (Postgres + API), or no Docker at all with SQLite |
| Hospital server next to the PACS | the same `docker compose up`; nothing leaves the machine |
| Cloud | the same container on Cloud Run + Cloud SQL for PostgreSQL (not tested yet) |

```
 Browser ──► Frontend (retina-review, Vite/React)
               │  fetch + Bearer token
               ▼
            FastAPI  (this repo, api/)
              ├── /auth/*          email + password, 12 h tokens
              ├── /workbench       cases, own grades + history, AI scores (blinded)
              ├── /grades/{id}     save grade + append to edit history
              ├── /ground-truth    IDRiD labels (admin only)
              ├── /images/{id}     signed, expiring image links
              ├── /admin/images    upload images (admin)
              ├── /admin/score     run the model on unscored images (admin)
              └── /predict         model only (image in, grade out)
              │
              ├──► PostgreSQL: users, cases, grades, grade_modifications, ai_scores, ground_truth
              └──► image folder (IMAGE_DIR): idrid/IDRID-I-0001.jpg ...
```

What Supabase's row-level security did is now enforced in the API and covered by tests
(`tests/test_data_api.py`): a clinician sees an AI score only after saving their own grade,
ground truth and scoring are admin-only, and every grade save adds a row to
`grade_modifications` (audit trail).

## 1. On the Mac with Docker (recommended fallback)

You need: Docker Desktop, this repo, the model folder `models/clean_v1_A_ce_512/` copied from the
4090 (it has `model.safetensors`, ~110 MB), and the IDRiD download in `data/idrid/`.

```bash
cd ~/develop/retina_DR            # this repo
cp .env.example .env              # set SECRET_KEY and POSTGRES_PASSWORD (command is in the file)
docker compose up -d --build      # Postgres + API on http://localhost:8080 (API docs: /docs)

# Load IDRiD: 510 images + synthetic/derived metadata + labels + AI scores (validated pipeline)
docker compose run --rm api python scripts/import_idrid_to_db.py --idrid-dir /idrid --score
```

The import prints the AI agreement with IDRiD. It should be close to the offline evaluation
(QWK 0.815, referable sens/spec 0.898/0.943 on all 516). A large gap means something is wrong.

Then the frontend (repo `retina-review`, branch from the PR):

```bash
cd ~/develop/retina-review
bun install
VITE_API_URL=http://localhost:8080 bunx vite dev --port 5173
```

Open http://localhost:5173, click "No account yet? Create one". **The first account becomes
admin**; later accounts are clinicians. After you have created your accounts, set
`ALLOW_SIGNUP=0` in `.env` and `docker compose up -d` to close sign-up. Admins can also add users
from the terminal: `docker compose exec api python -m api.manage create-user --email ... --role clinician`.

Port note: Lovable's Vite config defaults to port 8080, which the API uses, hence `--port 5173`.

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
MODEL_DIR=models/clean_v1_A_ce_512 uvicorn api.main:app --port 8080
```

Frontend as in section 1. SQLite is still SQL (`sqlite3 data/workbench.db`), just a single file.

## 3. Hospital server (next to the PACS)

Same as section 1 on a Linux server. Things to change for real patient data, not done here:
- put the API and the frontend behind the hospital's reverse proxy with HTTPS;
- replace email/password with the hospital's single sign-on (OIDC/SAML);
- image import from the PACS via DICOM (e.g. a DICOM router or Orthanc) instead of IDRiD files;
- backups, audit-log retention, and access reviews per hospital policy.

## 4. Cloud (optional, not tested)

The API container is the same one as for Cloud Run before. For a cloud demo:
Cloud SQL for PostgreSQL (`DATABASE_URL=postgresql+psycopg://...` through the Cloud SQL
connector), images in a Cloud Storage bucket mounted at `/data/images` (Cloud Run volume mount),
`SECRET_KEY` from Secret Manager, `PUBLIC_API_URL` = the service URL. The frontend then needs
`VITE_API_URL` set to that URL when it is built.

## 5. What was tested (cloud container, 7 Dec)

- `tests/test_data_api.py` (8 tests) on SQLite **and on PostgreSQL 16**: sign-up/login, blinding,
  edit history, admin-only routes, signed image links, upload validation, scoring, import.
- `docker compose` stack built and run with a **random-weights** model and 5 synthetic test images:
  import, sign-up, workbench, image loading, saving a grade (row + history in Postgres), AI
  score revealed after the grade, all through the real frontend in a headless browser.
- **Not tested:** your real weights and IDRiD files, the Mac itself, the cloud path.

## 6. Relation to Lovable

The frontend code stays in `retina-review`, so you can keep editing the UI in Lovable. Its data no
longer goes to Lovable Cloud. Lovable's hosted preview only works if `VITE_API_URL` points to a
backend it can reach (not your laptop). For the demo, run the frontend locally as above.
The old Lovable Cloud tables are untouched; nothing is migrated out of them (they only held the
sample cases and anything you graded there).
