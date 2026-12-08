# Sourced by the deploy scripts: load deploy/deploy.env if it exists (see deploy.env.example),
# then fall back to the gcloud default project for PROJECT_ID.
_settings="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/deploy.env"
if [ -f "$_settings" ]; then
  set -a; . "$_settings"; set +a
  echo "Settings: $_settings"
fi
PROJECT_ID=${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}
