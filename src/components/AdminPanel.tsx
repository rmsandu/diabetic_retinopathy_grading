import { useEffect, useMemo, useState } from "react";
import { useServerFn } from "@tanstack/react-start";
import { supabase } from "@/integrations/supabase/client";
import { scoreUnscoredCases } from "@/lib/model.functions";
import {
  computeAgreementSummary,
  type AiScoreRecord,
  type ClinicianGradeRecord,
} from "@/lib/dr-data";
import { fetchGroundTruth, parseIdridLabels, type TruthRow } from "@/lib/workbench-data";

interface AdminPanelProps {
  grades: Record<string, ClinicianGradeRecord>;
  aiScores: Record<string, AiScoreRecord>;
  onChanged: () => void;
}

const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null) => (v === null ? "—" : v.toFixed(3));

export function AdminPanel({ grades, aiScores, onChanged }: AdminPanelProps) {
  const [split, setSplit] = useState("test");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [truth, setTruth] = useState<TruthRow[]>([]);
  const score = useServerFn(scoreUnscoredCases);

  const loadTruth = () => {
    fetchGroundTruth().then(setTruth).catch((e: unknown) => setStatus(String(e)));
  };
  useEffect(loadTruth, []);

  const uploadImages = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    let ok = 0;
    for (const file of Array.from(files)) {
      const imageId = file.name.replace(/\.[^.]+$/, "");
      const path = `idrid/${split}/${file.name}`;
      setStatus(`Uploading ${file.name} (${ok + 1}/${files.length})…`);
      const { error } = await supabase.storage.from("fundus-images").upload(path, file, { upsert: true });
      if (error) {
        setStatus(`Upload failed for ${file.name}: ${error.message}`);
        continue;
      }
      const { error: rowErr } = await supabase
        .from("cases")
        .upsert({ image_id: imageId, dataset: "IDRiD", split, storage_path: path, is_sample: false });
      if (rowErr) setStatus(`Saving ${imageId} failed: ${rowErr.message}`);
      else ok += 1;
    }
    setStatus(`${ok} of ${files.length} images imported.`);
    setBusy(false);
    onChanged();
  };

  const uploadLabels = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    try {
      const rows = parseIdridLabels(await file.text());
      const { data: existing } = await supabase.from("cases").select("image_id");
      const known = new Set((existing ?? []).map((c) => c.image_id));
      const matched = rows.filter((r) => known.has(r.imageId));
      const { error } = await supabase.from("ground_truth").upsert(
        matched.map((r) => ({ image_id: r.imageId, dr_grade: r.drGrade, dme_risk: r.dmeRisk })),
      );
      if (error) throw new Error(error.message);
      setStatus(`${matched.length} labels saved (${rows.length - matched.length} skipped: image not imported yet).`);
      loadTruth();
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  };

  const runScoring = async () => {
    setBusy(true);
    let total = 0;
    try {
      for (;;) {
        const res = await score({ data: { batchSize: 5 } });
        if (res.error) {
          setStatus(res.error);
          break;
        }
        total += res.scored;
        setStatus(`Scored ${total} · ${res.remaining} left${res.failed.length ? ` · failed: ${res.failed.join(", ")}` : ""}`);
        if (res.remaining === 0 || res.scored === 0) break;
      }
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
    onChanged();
  };

  const metrics = useMemo(() => {
    const clin: Array<{ clinician: 0 | 1 | 2 | 3 | 4; ai: 0 | 1 | 2 | 3 | 4 }> = [];
    const ai: typeof clin = [];
    for (const t of truth) {
      const g = grades[t.imageId];
      if (g && g.imageQuality !== "ungradable") clin.push({ clinician: g.grade, ai: t.drGrade });
      const a = aiScores[t.imageId];
      if (a) ai.push({ clinician: a.grade, ai: t.drGrade });
    }
    return { clin: computeAgreementSummary(clin), ai: computeAgreementSummary(ai) };
  }, [truth, grades, aiScores]);

  return (
    <section className="space-y-4 rounded-xl border border-primary/30 bg-card p-4" aria-label="Admin tools">
      <div>
        <h3 className="text-base font-semibold text-foreground">Admin · IDRiD data and model</h3>
        <p className="text-xs text-muted-foreground">
          Only admins see this panel. True labels are never shown to graders.
        </p>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs text-muted-foreground">
          <span className="font-semibold text-foreground">1. Images ({split} split)</span>
          <select
            value={split}
            onChange={(e) => setSplit(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm text-foreground"
          >
            <option value="test">Test</option>
            <option value="train">Train</option>
          </select>
          <input
            type="file"
            accept="image/*"
            multiple
            disabled={busy}
            aria-label="Upload IDRiD images"
            onChange={(e) => void uploadImages(e.target.files)}
            className="w-full text-xs"
          />
        </label>
        <label className="space-y-1 text-xs text-muted-foreground">
          <span className="font-semibold text-foreground">2. Grading labels CSV</span>
          <input
            type="file"
            accept=".csv,text/csv"
            disabled={busy}
            aria-label="Upload IDRiD labels CSV"
            onChange={(e) => void uploadLabels(e.target.files?.[0])}
            className="w-full text-xs"
          />
        </label>
        <div className="space-y-1 text-xs text-muted-foreground">
          <span className="block font-semibold text-foreground">3. AI scores</span>
          <button
            type="button"
            disabled={busy}
            onClick={() => void runScoring()}
            className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:opacity-40"
          >
            Score all images
          </button>
        </div>
      </div>
      {status && <p className="text-xs text-foreground" role="status">{status}</p>}

      <div className="grid gap-3 sm:grid-cols-2">
        {[
          { title: "Your grades vs IDRiD truth", s: metrics.clin },
          { title: "AI vs IDRiD truth", s: metrics.ai },
        ].map(({ title, s }) => (
          <div key={title} className="rounded-lg border border-border p-3 text-xs">
            <p className="font-semibold text-foreground">{title}</p>
            <p className="text-muted-foreground">n = {s.nPaired}</p>
            <p>Exact: {pct(s.exactAgreement)} · Within 1: {pct(s.withinOneAgreement)}</p>
            <p>QWK: {num(s.qwk)} · Referable agreement: {pct(s.referableAgreement)}</p>
            <p>Sensitivity: {pct(s.referableSensitivity)} · Specificity: {pct(s.referableSpecificity)}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
