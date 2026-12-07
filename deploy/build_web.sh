#!/usr/bin/env bash
# Build the web UI (repo rmsandu/retina-review) as a static single-page app into ./web, so the
# API container serves UI and API from one URL.
#   bash deploy/build_web.sh ../retina-review
set -euo pipefail
FRONTEND=${1:-../retina-review}
cd "$(dirname "$0")/.."
OUT="$PWD/web"
( cd "$FRONTEND" && bun install --frozen-lockfile && bunx vite build --config vite.static.config.ts )
rm -rf "$OUT" && mkdir -p "$OUT"
cp -R "$FRONTEND/dist/client/." "$OUT/"
touch "$OUT/.gitkeep"
printf "Built by deploy/build_web.sh from retina-review @ %s.\n" "$(git -C "$FRONTEND" rev-parse --short HEAD 2>/dev/null)" > "$OUT/BUILD_INFO"
echo "Web UI built into $OUT ($(du -sh "$OUT" | cut -f1))."
