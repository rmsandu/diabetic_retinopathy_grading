import { createServerFn } from "@tanstack/react-start";
import { z } from "zod";
import { requireSupabaseAuth } from "@/integrations/supabase/auth-middleware";

export interface ScoreBatchResult {
  scored: number;
  remaining: number;
  failed: string[];
  error?: string;
}

/** Admin only: sends up to `batchSize` not-yet-scored IDRiD images to the Cloud Run model. */
export const scoreUnscoredCases = createServerFn({ method: "POST" })
  .middleware([requireSupabaseAuth])
  .inputValidator((d) => z.object({ batchSize: z.number().int().min(1).max(10) }).parse(d))
  .handler(async ({ data, context }): Promise<ScoreBatchResult> => {
    const { supabase, userId } = context;
    const { data: isAdmin } = await supabase.rpc("has_role", { _user_id: userId, _role: "admin" });
    if (isAdmin !== true) throw new Error("Only admins can run model scoring.");

    const url = process.env["MODEL_API_URL"];
    const token = process.env["MODEL_API_TOKEN"];
    if (!url || !token) {
      return { scored: 0, remaining: 0, failed: [], error: "Model service is not connected yet (URL and token missing)." };
    }

    const { supabaseAdmin } = await import("@/integrations/supabase/client.server");
    const [{ data: cases }, { data: scored }] = await Promise.all([
      supabaseAdmin.from("cases").select("image_id, storage_path").not("storage_path", "is", null),
      supabaseAdmin.from("ai_scores").select("image_id"),
    ]);
    const done = new Set((scored ?? []).map((s) => s.image_id));
    const todo = (cases ?? []).filter((c) => !done.has(c.image_id));
    const batch = todo.slice(0, data.batchSize);
    const failed: string[] = [];
    let count = 0;

    for (const c of batch) {
      try {
        const { data: blob, error } = await supabaseAdmin.storage.from("fundus-images").download(c.storage_path ?? "");
        if (error || !blob) throw new Error("download failed");
        const form = new FormData();
        form.append("file", blob, c.storage_path?.split("/").pop() ?? `${c.image_id}.jpg`);
        const res = await fetch(`${url.replace(/\/$/, "")}/predict`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
          body: form,
        });
        if (!res.ok) throw new Error(`model returned ${res.status}`);
        const out = z
          .object({ grade: z.number().int().min(0).max(4), confidence: z.number(), model_version: z.string() })
          .parse(await res.json());
        const { error: upErr } = await supabaseAdmin.from("ai_scores").upsert({
          image_id: c.image_id,
          grade: out.grade,
          confidence: out.confidence,
          model_version: out.model_version,
          scored_at: new Date().toISOString(),
        });
        if (upErr) throw new Error(upErr.message);
        count += 1;
      } catch (e) {
        console.error("scoring failed", c.image_id, e);
        failed.push(c.image_id);
      }
    }
    return { scored: count, remaining: todo.length - count, failed };
  });
