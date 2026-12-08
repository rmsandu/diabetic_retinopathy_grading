import { useState } from "react";
import { ChartCard, ChartTooltip, DataTable, INK, rampColor, rampInk, TipRow } from "./chart-kit";
import type { Cohort } from "@/lib/model-card";

const SHORT = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 PDR"];
const W = 330;
const L = 78;
const T = 30;
const CELL = 48;
const GAP = 2;
const H = T + 5 * CELL + 8;

function Matrix({ cohort }: { cohort: Cohort }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const rows = cohort.confusionMatrix.map((r) => {
    const total = r.reduce((a, b) => a + b, 0);
    return r.map((v) => ({ v, share: total ? v / total : 0, total }));
  });
  const hc = hover ? rows[hover[0]]![hover[1]]! : null;
  return (
    <div className="min-w-0 space-y-1">
      <p className="text-sm font-medium text-foreground">
        {cohort.label}{" "}
        <span className="text-xs font-normal text-muted-foreground">
          · {cohort.n.toLocaleString()} photos
        </span>
      </p>
      <div className="relative">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto w-full"
          role="img"
          aria-label={`Confusion matrix, ${cohort.label}`}
        >
          <text
            x={L + (5 * CELL) / 2}
            y={12}
            textAnchor="middle"
            fontSize={11}
            fill={INK.secondary}
          >
            AI grade →
          </text>
          {SHORT.map((s, j) => (
            <text
              key={s}
              x={L + j * CELL + CELL / 2}
              y={T - 6}
              textAnchor="middle"
              fontSize={11}
              fill={INK.secondary}
            >
              {j}
            </text>
          ))}
          {rows.map((r, i) => (
            <g key={i}>
              <text
                x={L - 6}
                y={T + i * CELL + CELL / 2 + 4}
                textAnchor="end"
                fontSize={11}
                fill={INK.secondary}
              >
                {SHORT[i]}
              </text>
              {r.map((c, j) => (
                <g
                  key={j}
                  tabIndex={0}
                  role="img"
                  aria-label={`Reference ${SHORT[i]}, AI ${SHORT[j]}: ${c.v} photos, ${(c.share * 100).toFixed(1)}% of the row`}
                  onPointerEnter={() => setHover([i, j])}
                  onPointerLeave={() => setHover(null)}
                  onFocus={() => setHover([i, j])}
                  onBlur={() => setHover(null)}
                  className="outline-none"
                >
                  <rect
                    x={L + j * CELL + GAP / 2}
                    y={T + i * CELL + GAP / 2}
                    width={CELL - GAP}
                    height={CELL - GAP}
                    rx={4}
                    fill={rampColor(c.share)}
                    stroke={hover && hover[0] === i && hover[1] === j ? INK.primary : "none"}
                    strokeWidth={1.5}
                  />
                  <text
                    x={L + j * CELL + CELL / 2}
                    y={T + i * CELL + CELL / 2 + 4}
                    textAnchor="middle"
                    fontSize={11}
                    fontWeight={i === j ? 700 : 400}
                    fill={rampInk(c.share)}
                  >
                    {c.share >= 0.005 ? `${Math.round(c.share * 100)}` : ""}
                  </text>
                </g>
              ))}
            </g>
          ))}
        </svg>
        {hover && hc && (
          <ChartTooltip
            x={L + hover[1] * CELL + CELL / 2}
            y={T + hover[0] * CELL + CELL / 2}
            width={W}
            height={H}
          >
            <TipRow
              value={`${(hc.share * 100).toFixed(1)}%`}
              label={`of reference ${SHORT[hover[0]]}`}
            />
            <p className="text-muted-foreground">
              AI said {SHORT[hover[1]]}: {hc.v.toLocaleString()} of {hc.total.toLocaleString()}{" "}
              photos
            </p>
          </ChartTooltip>
        )}
      </div>
    </div>
  );
}

/** Row-normalised confusion matrices (reference grade = row), small multiples per test set. */
export function ConfusionMatrixChart({ cohorts }: { cohorts: Cohort[] }) {
  return (
    <ChartCard
      id="confusion"
      title="Where the model's grades go: confusion matrices"
      subtitle="Each row is a reference grade; cells show the % of that row the AI put in each grade (diagonal = correct). Darker = fewer."
      legend={[
        { label: "0%", color: rampColor(0), kind: "swatch" },
        { label: "50%", color: rampColor(0.5), kind: "swatch" },
        { label: "100% of the row", color: rampColor(1), kind: "swatch" },
      ]}
      table={
        <div className="space-y-4">
          {cohorts.map((c) => (
            <div key={c.label}>
              <p className="mb-1 text-xs font-medium text-foreground">
                {c.label} (counts; rows = reference, columns = AI)
              </p>
              <DataTable
                head={["Reference \\ AI", ...SHORT]}
                rows={c.confusionMatrix.map((r, i) => [SHORT[i]!, ...r])}
              />
            </div>
          ))}
        </div>
      }
      footnote="Weak spots: on EAM test most Mild NPDR is called No DR; on both sets Severe NPDR is most often called Moderate, and many PDR photos are graded lower. Under-grading dominates over-grading."
    >
      <div className="grid gap-4 md:grid-cols-2">
        {cohorts.map((c) => (
          <Matrix key={c.label} cohort={c} />
        ))}
      </div>
    </ChartCard>
  );
}
