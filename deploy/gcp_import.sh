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
# The 2 black EAM frames used as quality-gate demo examples (data/splits/quality_examples/).
# Without them the job adds only the 2 noisy examples.
EAM=${EAM_DIR:-data/eam/augmented_resized_V2}
if [ -d "$EAM" ]; then
  echo "== Upload the 2 black example frames -> gs://$BUCKET/eam-raw/"
  tail -n +2 data/splits/quality_examples/quality_examples_v1.csv | while IFS=, read -r _ kind _ folder image _; do
    if [ "$kind" = black ]; then
      gcloud storage cp --no-clobber "$EAM/$folder/$image.jpg" "gs://$BUCKET/eam-raw/$folder/$image.jpg" \
        --project "$PROJECT_ID"
    fi
  done
else
  echo "== $EAM not found: the black quality-gate examples are skipped (set EAM_DIR)"
fi
echo "== Run the import job and wait (scoring 510 images on CPU takes several minutes)"
gcloud run jobs execute dr-import --region "$REGION" --project "$PROJECT_ID" --wait
echo "Done. The job's log ends with the AI-vs-IDRiD agreement (QWK); check it:"
echo "  gcloud logging read 'resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"dr-import\"' --limit 20 --format 'value(textPayload)' --project $PROJECT_ID"
