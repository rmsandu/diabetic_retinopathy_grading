#!/usr/bin/env bash
# Load IDRiD into the cloud deployment: upload the original IDRiD folder to the bucket, then run
# the import job (510 photos -> resized copies in the bucket, rows in Cloud SQL, AI scores on CPU).
#
#   PROJECT_ID=my-project bash deploy/gcp_import.sh data/idrid
set -euo pipefail
PROJECT_ID=${PROJECT_ID:?set PROJECT_ID}
REGION=${REGION:-europe-west6}
BUCKET=${BUCKET:-${PROJECT_ID}-dr-images}
SRC=${1:-data/idrid}

[ -d "$SRC" ] || { echo "IDRiD folder $SRC not found"; exit 1; }
echo "== Upload $SRC -> gs://$BUCKET/idrid-raw/ (originals; skips files already there)"
gcloud storage rsync --recursive "$SRC" "gs://$BUCKET/idrid-raw" --project "$PROJECT_ID"
echo "== Run the import job and wait (scoring 510 images on CPU takes several minutes)"
gcloud run jobs execute dr-import --region "$REGION" --project "$PROJECT_ID" --wait
echo "Done. The job's log ends with the AI-vs-IDRiD agreement (QWK); check it:"
echo "  gcloud logging read 'resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"dr-import\"' --limit 20 --format 'value(textPayload)' --project $PROJECT_ID"
