import { useEffect, useMemo, useState } from "react";
import {
  computeAgreementSummary,
  hasAiGrade,
  type AiScoreRecord,
  type ClinicianGradeRecord,
} from "@/lib/dr-data";
import {
  fetchGroundTruth,
  parseIdridLabels,
  saveGroundTruth,
  scoreUnscoredCases,
  uploadCaseImages,
  type TruthRow,
} from "@/lib/workbench-data";

interface AdminPanelProps {
  grades: Record<string, ClinicianGradeRecord>;
  aiScores: Record<string, AiScoreRecord>;
  /** Images the quality gate refused (scored, but no AI grade). */
  aiUngradable?: Record<string, AiScoreRecord> | undefined;
  onChanged: () => void;
}

const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null) => (v === null ? "—" : v.toFixed(3));

export function AdminPanel({ grades, aiScores, aiUngradable = {}, onChanged }: AdminPanelProps) {
  const refused = Object.values(aiUngradable);
  const [split, setSplit] = useState("test");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [truth, setTruth] = useState<TruthRow[]>([]);

  const loadTruth = () => {
    fetchGroundTruth().then(setTruth).catch((e: unknown) => setStatus(String(e)));
  };
  useEffect(loadTruth, []);

  const uploadImages = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    const list = Array.from(files);
    let ok = 0;
    const failed: string[] = [];
    // Small batches keep each request short and show progress.
    for (let i = 0; i < list.length; i += 10) {
      setStatus(`Uploading ${i + 1}-${Math.min(i + 10, list.length)} of ${list.length}…`);
      try {
        const res = await uploadCaseImages(list.slice(i, i + 10), split);
        ok += res.saved;
        failed.push(...res.failed);
      } catch (e) {
        failed.push(...list.slice(i, i + 10).map((f) => f.name));
        setStatus(e instanceof Error ? e.message : String(e));
      }
    }
    if (failed.length) setStatus(`${ok} of ${list.length} images imported. Failed: ${failed.join(", ")}`);
    else setStatus(`${ok} of ${files.length} images imported.`);
    setBusy(false);
    onChanged();
  };

  const uploadLabels = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    try {
      const rows = parseIdridLabels(await file.text());
      const { saved, skipped } = await saveGroundTruth(rows);
      setStatus(`${saved} labels saved (${skipped} skipped: image not imported yet).`);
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
        const res = await scoreUnscoredCases(5);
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
      if (hasAiGrade(a)) ai.push({ clinician: a.grade, ai: t.drGrade });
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
      {refused.length > 0 && (
        <div className="rounded-lg border border-grade-2/40 p-3 text-xs" aria-label="Refused by the quality gate">
          <p className="font-semibold text-foreground">
            Refused by the quality gate: {refused.length} image{refused.length === 1 ? "" : "s"} (no AI grade)
          </p>
          <ul className="mt-1 space-y-0.5 text-muted-foreground">
            {refused.map((r) => (
              <li key={r.imageId}>
                <span className="font-mono text-foreground">{r.imageId}</span>
                {r.qualityReason ? ` · ${r.qualityReason}` : ""}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
