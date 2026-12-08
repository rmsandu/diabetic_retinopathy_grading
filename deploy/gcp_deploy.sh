#!/usr/bin/env bash
# One-command cloud deployment of the DR grading workbench on Google Cloud.
#
#   SHIP: this folder --gcloud builds submit--> Cloud Build --> Artifact Registry --> Cloud Run
#   RUN:  browser --HTTPS--> Cloud Run (FastAPI + web UI + model, own service account)
#                               |--> Cloud SQL for PostgreSQL   (cases, grades, history, AI scores)
#                               |--> Cloud Storage bucket       (fundus images, mounted at /data/images)
#                               '--> Secret Manager             (database URL, token signing key)
#
# Safe to re-run: existing resources are reused; each run builds and deploys a new revision.
# Before the first run: build the web UI into ./web (deploy/build_web.sh) and create the Google
# OAuth client (docs/serving_guide.md, step 2).
#
#   cp deploy/deploy.env.example deploy/deploy.env   # once; fill in PROJECT_ID, GOOGLE_CLIENT_ID, ...
#   bash deploy/gcp_deploy.sh
#
# Variables exported in the shell also work, e.g.
#   PROJECT_ID=my-project GOOGLE_CLIENT_ID=xxx.apps.googleusercontent.com \
#   ADMIN_EMAILS=you@gmail.com bash deploy/gcp_deploy.sh
set -euo pipefail
. "$(dirname "$0")/settings.sh"

PROJECT_ID=${PROJECT_ID:?set PROJECT_ID in deploy/deploy.env (or gcloud config set project)}
GOOGLE_CLIENT_ID=${GOOGLE_CLIENT_ID:?set GOOGLE_CLIENT_ID in deploy/deploy.env (OAuth client, see the guide)}
ADMIN_EMAILS=${ADMIN_EMAILS:?set ADMIN_EMAILS in deploy/deploy.env (your Google address; comma-separated for several)}
ALLOWED_EMAILS=${ALLOWED_EMAILS:-}      # optional allow-list of Google accounts
ALLOWED_DOMAINS=${ALLOWED_DOMAINS:-}    # optional, e.g. hospital.ch
REGION=${REGION:-europe-west6}          # Zurich
SERVICE=${SERVICE:-dr-workbench}
SQL_INSTANCE=${SQL_INSTANCE:-dr-pg}
SQL_TIER=${SQL_TIER:-db-f1-micro}       # smallest shared-core tier; enough for a demo
DB_NAME=dr
DB_USER=dr
BUCKET=${BUCKET:-${PROJECT_ID}-dr-images}
AR_REPO=${AR_REPO:-dr}
SA_NAME=dr-workbench
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

cd "$(dirname "$0")/.."
[ -f web/_shell.html ] || { echo "web/_shell.html missing: run deploy/build_web.sh first"; exit 1; }
[ -f models/clean_v1_A_ce_512/model.safetensors ] || { echo "model weights missing in models/clean_v1_A_ce_512/"; exit 1; }

gcloud config set project "$PROJECT_ID" >/dev/null
echo "== APIs"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  sqladmin.googleapis.com secretmanager.googleapis.com storage.googleapis.com

echo "== Service account $SA"
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SA_NAME" --display-name "DR workbench (Cloud Run)"
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$SA" \
  --role roles/cloudsql.client --condition=None >/dev/null

echo "== Bucket gs://$BUCKET (private)"
gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$BUCKET" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$SA" \
  --role roles/storage.objectUser >/dev/null

echo "== Cloud SQL $SQL_INSTANCE (PostgreSQL 16, $SQL_TIER); the first run takes ~10 minutes"
gcloud sql instances describe "$SQL_INSTANCE" >/dev/null 2>&1 ||
  gcloud sql instances create "$SQL_INSTANCE" --database-version POSTGRES_16 --edition ENTERPRISE \
    --tier "$SQL_TIER" --region "$REGION" --storage-size 10
gcloud sql databases describe "$DB_NAME" --instance "$SQL_INSTANCE" >/dev/null 2>&1 ||
  gcloud sql databases create "$DB_NAME" --instance "$SQL_INSTANCE"
CONN=$(gcloud sql instances describe "$SQL_INSTANCE" --format 'value(connectionName)')

ensure_secret() {  # name value  (creates once; never overwrites an existing value)
  if ! gcloud secrets describe "$1" >/dev/null 2>&1; then
    printf '%s' "$2" | gcloud secrets create "$1" --data-file=- --replication-policy automatic
  fi
  gcloud secrets add-iam-policy-binding "$1" --member "serviceAccount:$SA" \
    --role roles/secretmanager.secretAccessor >/dev/null
}

echo "== Secrets"
if ! gcloud secrets describe dr-database-url >/dev/null 2>&1; then
  DB_PASS=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')
  gcloud sql users create "$DB_USER" --instance "$SQL_INSTANCE" --password "$DB_PASS" 2>/dev/null ||
    gcloud sql users set-password "$DB_USER" --instance "$SQL_INSTANCE" --password "$DB_PASS"
  ensure_secret dr-database-url "postgresql+psycopg://${DB_USER}:${DB_PASS}@/${DB_NAME}?host=/cloudsql/${CONN}"
else
  ensure_secret dr-database-url unused
fi
ensure_secret dr-secret-key "$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

echo "== Artifact Registry $AR_REPO"
gcloud artifacts repositories describe "$AR_REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$AR_REPO" --location "$REGION" --repository-format docker
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"

echo "== Cloud Build -> $IMAGE (uploads ~150 MB, mostly the model)"
gcloud builds submit --tag "$IMAGE" --region "$REGION" .

COMMON=(--region "$REGION" --service-account "$SA"
  --add-volume "name=images,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount "volume=images,mount-path=/data/images"
  --set-secrets "DATABASE_URL=dr-database-url:latest,SECRET_KEY=dr-secret-key:latest")
ENV_VARS="^;^GOOGLE_CLIENT_ID=${GOOGLE_CLIENT_ID};ADMIN_EMAILS=${ADMIN_EMAILS};ALLOWED_EMAILS=${ALLOWED_EMAILS};ALLOWED_DOMAINS=${ALLOWED_DOMAINS};ALLOW_SIGNUP=0"

echo "== Cloud Run service $SERVICE"
gcloud run deploy "$SERVICE" --image "$IMAGE" "${COMMON[@]}" \
  --add-cloudsql-instances "$CONN" --execution-environment gen2 \
  --memory 2Gi --cpu 2 --min-instances 0 --max-instances 2 --allow-unauthenticated \
  --set-env-vars "$ENV_VARS"

echo "== Import job (loads IDRiD from gs://$BUCKET/idrid-raw, see deploy/gcp_import.sh)"
# Photos, label CSVs and the synthetic-ID metadata CSV all come from the bucket (gcp_import.sh
# uploads them together and passes the same --args when it runs the job).
gcloud run jobs deploy dr-import --image "$IMAGE" "${COMMON[@]}" \
  --set-cloudsql-instances "$CONN" --memory 4Gi --cpu 2 --task-timeout 3600 --max-retries 0 \
  --add-volume "name=raw,type=cloud-storage,bucket=${BUCKET},readonly=true" \
  --add-volume-mount "volume=raw,mount-path=/raw" \
  --command python --args "scripts/import_idrid_to_db.py,--idrid-dir,/raw/idrid-raw,--metadata-csv,/raw/idrid-raw/idrid_metadata_synthetic_v1.csv,--eam-dir,/raw/eam-raw,--score,--device,cpu"

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')
echo
echo "Deployed: $URL"
echo "Add $URL to 'Authorized JavaScript origins' of the OAuth client if it is not there yet."

echo "== Smoke test (first request waits for the model to load)"
python3 scripts/smoke_test.py "$URL" --wait 300 --signup closed --expect-google ||
  echo "Smoke test failed: see the [FAIL] lines above and 'gcloud run services logs read $SERVICE --region $REGION'."
