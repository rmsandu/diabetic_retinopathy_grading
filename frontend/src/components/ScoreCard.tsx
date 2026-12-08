import { useState } from "react";
import { scoreUnscoredCases } from "@/lib/workbench-data";

interface ScoreCardProps {
  /** Called after scoring so the workbench reloads its data. */
  onChanged: () => void;
}

/**
 * Runs the AI on photos that have no AI score yet. Any signed-in user may run it; the backend
 * keeps blinding (an AI grade is shown only after your own grade is saved).
 */
export function ScoreCard({ onChanged }: ScoreCardProps) {
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  const runScoring = async () => {
    setBusy(true);
    setStatus("Scoring…");
    let total = 0;
    try {
      for (;;) {
        const res = await scoreUnscoredCases(5);
        total += res.scored;
        if (total === 0 && res.remaining === 0 && res.failed.length === 0) {
          setStatus("All photos already have an AI score.");
          break;
        }
        setStatus(
          `Scored ${total} · ${res.remaining} left${res.failed.length ? ` · failed: ${res.failed.join(", ")}` : ""}`,
        );
        if (res.remaining === 0 || res.scored === 0) break;
      }
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
    if (total > 0) onChanged();
  };

  return (
    <section
      className="space-y-2 rounded-xl border border-border bg-card p-4"
      aria-label="AI scoring"
    >
      <div>
        <h3 className="text-base font-semibold text-foreground">AI scores</h3>
        <p className="text-xs text-muted-foreground">
          Runs the AI on photos that have no AI score yet. You see a photo's AI grade only after
          saving your own grade.
        </p>
      </div>
      <button
        type="button"
        disabled={busy}
        onClick={() => void runScoring()}
        className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:opacity-40"
      >
        Score new photos
      </button>
      {status && (
        <p className="text-xs text-foreground" role="status">
          {status}
        </p>
      )}
    </section>
  );
}
