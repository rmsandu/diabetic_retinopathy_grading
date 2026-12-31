# AI Assisted Workflow for Retina Diseases (web UI)

Web UI for clinicians to grade diabetic retinopathy on fundus photos and compare their grade
with a blinded AI score. Created in Lovable; now edited here directly (Lovable is no longer
connected).

Data, sign-in, images and the model come from the FastAPI backend in `../api/`
(`docs/local_stack_guide.md`).

```sh
# backend running on http://localhost:8080 (docker compose up, see the guide)
bun install
VITE_API_URL=http://localhost:8080/api bunx vite dev --port 5173   # 8080 is taken by the API
bunx vitest run && bunx tsc --noEmit -p .
```

**Deployed build:** `bash deploy/build_web.sh` (from the repo root) builds the UI as a static
single-page app into `../web/`, which the API serves at `/` next to the API at `/api`. Commit
`frontend/` and `web/` together.

Sign-in: Google (when the backend has `GOOGLE_CLIENT_ID`), with email + password as the offline
fallback. All backend calls go through `src/lib/api-client.ts` and `src/lib/workbench-data.ts`.

**Public demo build:** `bash deploy/build_pages.sh` (from the repo root) builds the same UI with
`VITE_STATIC_DEMO=1` for GitHub Pages: no backend, `src/lib/static-demo.ts` answers the API calls
in the browser from `static-demo/demo.json` and keeps the visitor's grades in localStorage.
