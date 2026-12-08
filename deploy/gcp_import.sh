#!/usr/bin/env bash
# Load IDRiD into the cloud deployment: upload the labelled IDRiD photos to the bucket, then run
# the import job (510 photos -> resized copies in the bucket, rows in Cloud SQL, AI scores on CPU).
#
# Only three things go to gs://BUCKET/idrid-raw/, nothing else from the download (no zip, no
# licence files, no other IDRiD parts):
#   B. Disease Grading/1. Original Images/   the 516 fundus photos (.jpg)
#   B. Disease Grading/2. Groundtruths/      the 2 IDRiD label CSVs (DR grade, DME risk)
#   idrid_metadata_synthetic_v1.csv          synthetic patient ID / age, eye (from the repo)
# The job reads all three from the bucket; it refuses a photo without a metadata row or with a
# grade that disagrees with the label CSV (scripts/idrid_catalog.load_catalog).
#
#   bash deploy/gcp_import.sh data/idrid      # settings from deploy/deploy.env
set -euo pipefail
. "$(dirname "$0")/settings.sh"
PROJECT_ID=${PROJECT_ID:?set PROJECT_ID in deploy/deploy.env (or gcloud config set project)}
REGION=${REGION:-europe-west6}
BUCKET=${BUCKET:-${PROJECT_ID}-dr-images}
SRC=${1:-data/idrid}
META=data/splits/idrid/idrid_metadata_synthetic_v1.csv
DEST="gs://$BUCKET/idrid-raw"

# Accept the download folder (data/idrid) or its "B. Disease Grading" folder.
if [ -d "$SRC/B. Disease Grading" ]; then IDRID="$SRC/B. Disease Grading"; else IDRID="$SRC"; fi
IMAGES="$IDRID/1. Original Images"
LABELS="$IDRID/2. Groundtruths"
[ -d "$IMAGES" ] || { echo "$IMAGES not found (pass the IDRiD download folder)"; exit 1; }
[ -d "$LABELS" ] || { echo "$LABELS not found: the photos are only uploaded with their labels"; exit 1; }
LABEL_CSVS=("$LABELS"/*.csv)
[ -f "${LABEL_CSVS[0]}" ] || { echo "no label CSV in $LABELS"; exit 1; }
[ -f "$META" ] || { echo "$META not found"; exit 1; }

N_IMG=$(find "$IMAGES" -type f -iname '*.jpg' ! -name '._*' | wc -l)
echo "== Upload to $DEST: $N_IMG photos, ${#LABEL_CSVS[@]} label CSVs, the synthetic-ID metadata CSV"
gcloud storage rsync --recursive "$IMAGES" "$DEST/B. Disease Grading/1. Original Images" \
  --exclude '(?i)(?!.*\.jpe?g$)|.*(^|/)\._' --project "$PROJECT_ID"   # .jpg only, no macOS ._ files
gcloud storage cp "${LABEL_CSVS[@]}" "$DEST/B. Disease Grading/2. Groundtruths/" --project "$PROJECT_ID"
gcloud storage cp "$META" "$DEST/$(basename "$META")" --project "$PROJECT_ID"

# Anything else under idrid-raw/ is left from an earlier upload. The job ignores it; say so.
EXTRA=$(gcloud storage ls "$DEST/**" --project "$PROJECT_ID" |
  grep -iEv '/1\. Original Images/[^/]+/[^/]+\.jpe?g$|/2\. Groundtruths/[^/]+\.csv$|/idrid-raw/idrid_metadata_synthetic_v1\.csv$' || true)
if [ -n "$EXTRA" ]; then
  echo "!! Not part of this upload (left from an earlier one; the job ignores them). To delete:"
  echo "$EXTRA" | sed 's/^/     gcloud storage rm "/; s/$/"/'
fi

# The 2 black EAM frames used as quality-gate demo examples (data/splits/quality_examples/).
# They are not IDRiD cases: no ground truth, stored as "ungradable". Without them the job adds
# only the 2 noisy examples.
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

# Same arguments as the job definition in gcp_deploy.sh, passed again so that a job deployed by an
# older gcp_deploy.sh also reads the metadata CSV from the bucket.
ARGS="scripts/import_idrid_to_db.py,--idrid-dir,/raw/idrid-raw,--metadata-csv,/raw/idrid-raw/$(basename "$META")"
ARGS="$ARGS,--eam-dir,/raw/eam-raw,--score,--device,cpu"
echo "== Run the import job and wait (scoring 510 images on CPU takes several minutes)"
gcloud run jobs execute dr-import --region "$REGION" --project "$PROJECT_ID" --args "$ARGS" --wait
echo "Done. The job's log ends with the AI-vs-IDRiD agreement (QWK); check it:"
echo "  gcloud logging read 'resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"dr-import\"' --limit 20 --format 'value(textPayload)' --project $PROJECT_ID"
