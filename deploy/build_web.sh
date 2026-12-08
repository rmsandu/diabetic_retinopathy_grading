#!/usr/bin/env bash
# Build the web UI (source in ./frontend) as a static single-page app into ./web, so the
# API container serves UI and API from one URL. Needs bun (https://bun.sh).
#   bash deploy/build_web.sh
set -euo pipefail
FRONTEND=${1:-frontend}
cd "$(dirname "$0")/.."
OUT="$PWD/web"
( cd "$FRONTEND" && bun install --frozen-lockfile && bunx vite build --config vite.static.config.ts )
rm -rf "$OUT" && mkdir -p "$OUT"
cp -R "$FRONTEND/dist/client/." "$OUT/"
touch "$OUT/.gitkeep"
printf "Built by deploy/build_web.sh from %s @ %s (last commit touching it).\nRebuild after UI changes: bash deploy/build_web.sh\n" \
  "$FRONTEND" "$(git log -1 --format=%h -- "$FRONTEND" 2>/dev/null)" > "$OUT/BUILD_INFO"
echo "Web UI built into $OUT ($(du -sh "$OUT" | cut -f1))."
