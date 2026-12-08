# Frontend agent notes

This folder is the web UI of the repo (React + TanStack Router + Vite, built with bun). It was
created in Lovable and moved here from the `rmsandu/retina-review` repo with its history. Lovable
is no longer connected: edit the code here directly. The root `AGENTS.md` (prompt log) applies.

## Build and test

- `bun install`, then `bunx vitest run`, `bunx tsc --noEmit -p .`
- Dev server against a running backend: `VITE_API_URL=http://localhost:8080/api bunx vite dev --port 5173`
- The deployed UI is the static build in `../web/`: run `bash deploy/build_web.sh` from the repo
  root after a UI change and commit `frontend/` and `web/` together.

## Viewer architecture

- Use a Radix modal with dynamic viewport height for full-screen fundus viewing, sharing image
  adjustments with the embedded viewer; this supports mobile browsers without requiring the native
  Fullscreen API.

## Data and access

- All data comes from the FastAPI backend in `../api/` through `src/lib/api-client.ts` and
  `src/lib/workbench-data.ts` (cases, grades, grade_modifications, ai_scores, ground_truth in
  SQL). Browser-local storage holds only the session token.
- AI-score blinding and ground-truth hiding are enforced by the backend, not the UI: a clinician
  receives an AI score only after saving their own grade; ground truth is admin-only.
- AI scores may have no grade: photos the quality gate refused come in `aiUngradable` and are
  shown as "no AI grade" with the reason (`hasAiGrade()` in `src/lib/dr-data.ts`).
- Sign-in: Google (when the backend has `GOOGLE_CLIENT_ID`), email + password as fallback.
- The Lovable Cloud leftovers (Supabase client, drizzle migrations, unused shadcn components,
  sample images) were removed. Of `src/components/ui/` only `button.tsx` is used; add others
  back with the shadcn CLI when needed. Some unused packages are still listed in `package.json`
  (removing them needs `bun install` to rewrite `bun.lock`).
