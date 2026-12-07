// Lovable Cloud edge function "grade-image" (Deno). REFERENCE CODE: adapt the names in the
// SCHEMA block to the tables Lovable created, or paste this file into the Lovable chat and ask
// Lovable to create the function from it.
//
// Flow: signed-in user clicks "Run model" -> supabase.functions.invoke("grade-image", { body: { case_id } })
//   1. checks the caller is signed in (Lovable passes the user's JWT)
//   2. reads the case row and downloads its fundus image from Storage (service-role key, which
//      only exists inside Lovable Cloud as the built-in secret SUPABASE_SERVICE_ROLE_KEY)
//   3. POSTs the image to the model API on Cloud Run with X-API-Key (secrets DR_API_URL, DR_API_KEY)
//   4. inserts one AI-score row per run (history kept: model version + time on every score)
//   5. returns the model's JSON to the app
// The model server never sees a database key, and the API key never reaches the browser.

import { createClient } from "npm:@supabase/supabase-js@2";

// ---- SCHEMA: adapt to your tables ---------------------------------------------------------
const CASES_TABLE = "cases";          // table with one row per fundus image
const CASE_ID_COL = "id";
const IMAGE_PATH_COL = "image_path";  // object path inside the bucket
const BUCKET = "fundus-images";
const SCORES_TABLE = "ai_scores";     // one row per model run
// ----------------------------------------------------------------------------------------------

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...cors, "Content-Type": "application/json" } });

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response(null, { headers: cors });
  if (req.method !== "POST") return json({ error: "POST only" }, 405);

  const url = Deno.env.get("SUPABASE_URL")!;
  const userClient = createClient(url, Deno.env.get("SUPABASE_ANON_KEY")!, {
    global: { headers: { Authorization: req.headers.get("Authorization") ?? "" } },
  });
  const { data: { user } } = await userClient.auth.getUser();
  if (!user) return json({ error: "Sign in first." }, 401);

  const { case_id } = await req.json().catch(() => ({}));
  if (!case_id) return json({ error: "case_id is required" }, 400);

  const admin = createClient(url, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!);
  const { data: row, error: rowErr } = await admin
    .from(CASES_TABLE).select(`${CASE_ID_COL}, ${IMAGE_PATH_COL}`).eq(CASE_ID_COL, case_id).single();
  if (rowErr || !row) return json({ error: `Case ${case_id} not found` }, 404);

  const { data: blob, error: dlErr } = await admin.storage.from(BUCKET).download(row[IMAGE_PATH_COL]);
  if (dlErr || !blob) return json({ error: `Image ${row[IMAGE_PATH_COL]} not found in ${BUCKET}` }, 404);

  const form = new FormData();
  form.append("file", blob, "fundus.jpg");
  const resp = await fetch(`${Deno.env.get("DR_API_URL")}/predict`, {
    method: "POST",
    headers: { "X-API-Key": Deno.env.get("DR_API_KEY")! },
    body: form,
  });
  if (!resp.ok) return json({ error: `Model API ${resp.status}: ${await resp.text()}` }, 502);
  const pred = await resp.json();

  const { error: insErr } = await admin.from(SCORES_TABLE).insert({
    case_id,
    status: pred.status,                 // graded | ungradable
    pred_grade: pred.pred_grade,         // null if ungradable
    pred_label: pred.pred_label,
    confidence: pred.confidence,
    probabilities: pred.probabilities,   // jsonb
    p_referable: pred.p_referable,
    referable: pred.referable,
    uncertain: pred.uncertain,
    uncertainty_reason: pred.uncertainty_reason,
    quality_tier: pred.quality?.tier,
    model_version: pred.model_version,
    requested_by: user.id,
  });
  if (insErr) return json({ ...pred, saved: false, save_error: insErr.message }, 200);
  return json({ ...pred, saved: true });
});
