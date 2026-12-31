#!/usr/bin/env bash
# Build the public demo for GitHub Pages into ./_site (run by .github/workflows/pages.yml).
#
#   browser --> https://<user>.github.io/<repo>/   static files only, no server and no database:
#                 the web UI built with VITE_STATIC_DEMO=1 (frontend/src/lib/static-demo.ts)
#                 demo/demo.json   AI scores + IDRiD reference grades (scripts/build_pages_demo.py --score)
#                 demo/images/     the IDRiD photos, resized, rebuilt here from the Zenodo download
#               the visitor's grades stay in their own browser (localStorage)
#
# Needs bun, Python with pandas, pillow, numpy and requests, and the IDRiD download (fetched from
# Zenodo if data/idrid is missing). Preview locally:
#   bash deploy/build_pages.sh
#   mkdir -p /tmp/pages && ln -sfn "$PWD/_site" /tmp/pages/diabetic_retinopathy_grading
#   python -m http.server -d /tmp/pages 8000   # http://localhost:8000/diabetic_retinopathy_grading/
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${DEMO_BASE:-/$(basename "$PWD")/}   # the Pages path: /<repo>/
SITE="$PWD/_site"
PYTHON=${PYTHON:-python3}

"$PYTHON" scripts/download_data.py --dataset idrid --data-dir data
( cd frontend && bun install --frozen-lockfile &&
  DEMO_BASE="$BASE" VITE_STATIC_DEMO=1 bunx vite build --config vite.static.config.ts )
rm -rf "$SITE" && cp -R frontend/dist/client "$SITE"
"$PYTHON" scripts/build_pages_demo.py --out "$SITE"
# The single-page app answers every path: index.html for /<repo>/, 404.html for deep links.
cp "$SITE/_shell.html" "$SITE/index.html"
cp "$SITE/_shell.html" "$SITE/404.html"
touch "$SITE/.nojekyll"
echo "GitHub Pages demo in $SITE ($(du -sh "$SITE" | cut -f1)), served under $BASE."
