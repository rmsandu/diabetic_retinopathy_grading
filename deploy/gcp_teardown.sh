#!/usr/bin/env bash
# Delete everything gcp_deploy.sh created (after the demo, to stop all charges). Asks before each step.
set -euo pipefail
. "$(dirname "$0")/settings.sh"
PROJECT_ID=${PROJECT_ID:?set PROJECT_ID in deploy/deploy.env (or gcloud config set project)}
REGION=${REGION:-europe-west6}
BUCKET=${BUCKET:-${PROJECT_ID}-dr-images}
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud run services delete dr-workbench --region "$REGION"
gcloud run jobs delete dr-import --region "$REGION"
gcloud sql instances delete dr-pg          # deletes the database and all grades in it
gcloud storage rm --recursive "gs://$BUCKET"
gcloud secrets delete dr-database-url
gcloud secrets delete dr-secret-key
gcloud artifacts repositories delete dr --location "$REGION"
