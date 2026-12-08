<!-- LOVABLE:BEGIN -->

> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.

<!-- LOVABLE:END -->

## Viewer architecture

- Use a Radix modal with dynamic viewport height for full-screen fundus viewing, sharing image adjustments with the embedded viewer; this supports mobile browsers without requiring the native Fullscreen API.

## Data and access

- Workbench data lives in Lovable Cloud tables (cases, grades, grade_modifications, ai_scores, ground_truth); browser-local storage is not used, so grades are shared and auditable.
- AI-score blinding and ground-truth hiding are enforced by row-level security, not the UI: clinicians read an ai_scores row only after saving their own grade; ground_truth is admin-only.
- Roles live in user_roles via has_role(); the first account to sign in becomes admin.
- Fundus images sit in the private `fundus-images` bucket and are shown through 1-hour signed URLs.
- Model scoring runs in an admin-only server function that calls the Cloud Run FastAPI `/predict` endpoint with MODEL_API_URL/MODEL_API_TOKEN secrets; scores are precomputed so clinicians never wait on the model.
- Sign-in is Google only; the workbench sits under `_authenticated/` at /workbench, and / redirects there.
