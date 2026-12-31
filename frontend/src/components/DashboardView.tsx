import { Download } from "lucide-react";
import { GradeChip } from "@/components/GradeChip";
import {
  DR_GRADES,
  DR_SHORT_LABELS,
  buildGradesCsv,
  computeAgreementSummary,
  getAiScoreIfUnblinded,
  hasAiGrade,
  type ClinicianGradeRecord,
  type DRGrade,
  type FundusCase,
} from "@/lib/dr-data";

interface DashboardViewProps {
  cases: readonly FundusCase[];
  gradesByImage: Record<string, ClinicianGradeRecord>;
  onOpenCase: (imageId: string) => void;
}

const fmtPct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
const fmtNum = (v: number | null) => (v === null ? "—" : v.toFixed(3));

export function DashboardView({ cases, gradesByImage, onOpenCase }: DashboardViewProps) {
  const pairedRows: Array<{
    c: FundusCase;
    clin: ClinicianGradeRecord;
    aiGrade: DRGrade;
    aiConf: number;
  }> = [];
  for (const c of cases) {
    const clin = gradesByImage[c.imageId];
    if (!clin || clin.imageQuality === "ungradable") continue;
    const ai = getAiScoreIfUnblinded(c.imageId, clin);
    if (hasAiGrade(ai)) {
      pairedRows.push({ c, clin, aiGrade: ai.grade, aiConf: ai.confidence });
    }
  }

  const summary = computeAgreementSummary(
    pairedRows.map((r) => ({ clinician: r.clin.grade, ai: r.aiGrade })),
  );
  const maxCell = Math.max(1, ...summary.confusionMatrix.flat());
  const disagreements = pairedRows.filter((r) => r.clin.grade !== r.aiGrade);

  const handleDownloadCsv = () => {
    const csv = buildGradesCsv(cases, gradesByImage);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dr_grades_export.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  if (pairedRows.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border bg-card p-8 text-center">
        <h2 className="text-lg font-semibold text-foreground">No graded cases yet</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Grade at least one image in the Fundus Viewer to compute clinician-vs-AI agreement and
          populate the 5×5 confusion matrix.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {[
          { label: "Cases Graded", value: `${pairedRows.length} / ${cases.length}` },
          { label: "Exact Agreement", value: fmtPct(summary.exactAgreement) },
          { label: "Within ±1 Grade", value: fmtPct(summary.withinOneAgreement) },
          { label: "Weighted Kappa (QWK)", value: fmtNum(summary.qwk) },
          { label: "Referable Agree (≥2)", value: fmtPct(summary.referableAgreement) },
        ].map((kpi) => (
          <div key={kpi.label} className="rounded-xl border border-border bg-card p-4">
            <p className="text-xs text-muted-foreground">{kpi.label}</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-foreground">
              {kpi.value}
            </p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-border bg-card p-4 lg:col-span-7">
          <h2 className="mb-3 text-base font-semibold text-foreground">
            5×5 Confusion Matrix (Clinician vs AI)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-center text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-muted-foreground">Clin \ AI</th>
                  {DR_GRADES.map((g) => (
                    <th key={g} className="p-2 font-mono font-medium text-muted-foreground">
                      {DR_SHORT_LABELS[g]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {DR_GRADES.map((rowG) => (
                  <tr key={rowG}>
                    <th className="p-2 text-left font-mono font-medium text-muted-foreground">
                      {DR_SHORT_LABELS[rowG]}
                    </th>
                    {DR_GRADES.map((colG) => {
                      const count = summary.confusionMatrix[rowG]?.[colG] ?? 0;
                      const ratio = count / maxCell;
                      return (
                        <td key={colG} className="p-1">
                          <div
                            style={{
                              backgroundColor:
                                count > 0
                                  ? `color-mix(in oklab, var(--primary) ${Math.round(25 + ratio * 65)}%, var(--background))`
                                  : "var(--background)",
                            }}
                            className="flex h-11 items-center justify-center rounded-md border border-border/60 font-mono text-sm font-semibold text-foreground"
                          >
                            {count}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="flex flex-col justify-between gap-4 rounded-xl border border-border bg-card p-4 lg:col-span-5">
          <div className="space-y-3">
            <h2 className="text-base font-semibold text-foreground">
              Referable DR Breakdown (Grade ≥ 2)
            </h2>
            <dl className="grid grid-cols-2 gap-2.5 text-sm">
              <div className="rounded-lg border border-border bg-background/50 p-3">
                <dt className="text-xs text-muted-foreground">AI Sensitivity</dt>
                <dd className="mt-0.5 font-mono text-lg font-semibold text-foreground">
                  {fmtPct(summary.referableSensitivity)}
                </dd>
              </div>
              <div className="rounded-lg border border-border bg-background/50 p-3">
                <dt className="text-xs text-muted-foreground">AI Specificity</dt>
                <dd className="mt-0.5 font-mono text-lg font-semibold text-foreground">
                  {fmtPct(summary.referableSpecificity)}
                </dd>
              </div>
              <div className="rounded-lg border border-border bg-background/50 p-3">
                <dt className="text-xs text-muted-foreground">True Pos / True Neg</dt>
                <dd className="mt-0.5 font-mono text-base font-semibold text-foreground">
                  {summary.tp} / {summary.tn}
                </dd>
              </div>
              <div className="rounded-lg border border-border bg-background/50 p-3">
                <dt className="text-xs text-muted-foreground">False Pos / False Neg</dt>
                <dd className="mt-0.5 font-mono text-base font-semibold text-foreground">
                  {summary.fp} / {summary.fn}
                </dd>
              </div>
            </dl>
          </div>

          <button
            type="button"
            onClick={handleDownloadCsv}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground hover:opacity-90"
          >
            <Download className="h-4 w-4" /> Download grades as CSV
          </button>
        </div>
      </div>

      <div className="rounded-xl border border-border bg-card p-4">
        <h2 className="mb-3 text-base font-semibold text-foreground">
          Disagreement Cases ({disagreements.length})
        </h2>
        {disagreements.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            No disagreements between clinician and AI so far.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-border text-xs text-muted-foreground">
                <tr>
                  <th className="py-2 pr-4">Image ID</th>
                  <th className="py-2 pr-4">Patient</th>
                  <th className="py-2 pr-4">Eye</th>
                  <th className="py-2 pr-4">Clinician</th>
                  <th className="py-2 pr-4">AI Grade</th>
                  <th className="py-2 pr-4">Confidence</th>
                  <th className="py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {disagreements.map((r) => (
                  <tr key={r.c.imageId}>
                    <td className="py-2.5 pr-4 font-mono">{r.c.imageId}</td>
                    <td className="py-2.5 pr-4 font-mono">{r.c.patientId}</td>
                    <td className="py-2.5 pr-4 capitalize">{r.c.eye}</td>
                    <td className="py-2.5 pr-4">
                      <GradeChip grade={r.clin.grade} />
                    </td>
                    <td className="py-2.5 pr-4">
                      <GradeChip grade={r.aiGrade} />
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{(r.aiConf * 100).toFixed(1)}%</td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onOpenCase(r.c.imageId)}
                        className="rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-secondary"
                      >
                        Review
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
