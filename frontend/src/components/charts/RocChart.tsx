import { useState, type PointerEvent } from "react";
import { ChartCard, ChartTooltip, DataTable, INK, SERIES, TipRow, fmt, ticks } from "./chart-kit";
import type { MetricValue } from "@/lib/model-card";

const W = 420;
const H = 400;
const L = 48;
const R = 12;
const T = 12;
const B = 44;

interface Props {
  roc: { fpr: number; tpr: number; threshold: number }[];
  auc: number;
  aucCi: MetricValue;
  operatingPoint: { sensitivity: number; specificity: number };
  n: number;
  modelVersion: string;
}

/** Referable-DR ROC of the served model on IDRiD, with the operating point the UI uses (grade ≥ 2). */
export function RocChart({ roc, auc, aucCi, operatingPoint, n, modelVersion }: Props) {
  const [hi, setHi] = useState<number | null>(null);
  const x = (v: number) => L + v * (W - L - R);
  const y = (v: number) => H - B - v * (H - T - B);
  const path = roc
    .map((p, i) => `${i ? "L" : "M"}${x(p.fpr).toFixed(1)},${y(p.tpr).toFixed(1)}`)
    .join("");
  const op = { fpr: 1 - operatingPoint.specificity, tpr: operatingPoint.sensitivity };

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const fpr = ((e.clientX - box.left) / box.width) * W;
    const v = (fpr - L) / (W - L - R);
    let best = 0;
    roc.forEach((p, i) => {
      if (Math.abs(p.fpr - v) < Math.abs(roc[best]!.fpr - v)) best = i;
    });
    setHi(best);
  };
  const h = hi != null ? roc[hi] : null;

  return (
    <ChartCard
      id="roc"
      title="Referable DR on IDRiD: ROC curve"
      subtitle={`Served model ${modelVersion} on ${n} unique IDRiD photos. Score = P(grade ≥ 2).`}
      legend={[
        {
          label: `AUC ${fmt(auc)} (evaluation: ${fmt(aucCi.value)}, 95% CI ${fmt(aucCi.low)}–${fmt(aucCi.high)})`,
          color: SERIES.idrid,
          kind: "line",
        },
        { label: "AI referable = grade ≥ 2", color: INK.primary },
      ]}
      table={
        <DataTable
          head={["P(referable) ≥", "Sensitivity", "1 − specificity"]}
          rows={roc
            .filter((_, i) => i % 6 === 0 || i === roc.length - 1)
            .map((p) => [fmt(p.threshold), fmt(p.tpr), fmt(p.fpr)])}
        />
      }
      footnote={`At the UI's rule (AI grade ≥ 2): sensitivity ${fmt(operatingPoint.sensitivity)}, specificity ${fmt(operatingPoint.specificity)}. The dashed diagonal is chance.`}
    >
      <div className="relative mx-auto max-w-md">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto w-full"
          role="img"
          aria-label={`ROC curve, AUC ${fmt(auc)}`}
        >
          {ticks(0, 1, 0.2).map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={y(0)} y2={y(1)} stroke={INK.grid} strokeWidth={1} />
              <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} stroke={INK.grid} strokeWidth={1} />
              <text x={x(t)} y={H - B + 16} textAnchor="middle" fontSize={11} fill={INK.secondary}>
                {t.toFixed(1)}
              </text>
              <text x={L - 8} y={y(t) + 4} textAnchor="end" fontSize={11} fill={INK.secondary}>
                {t.toFixed(1)}
              </text>
            </g>
          ))}
          <text
            x={(L + W - R) / 2}
            y={H - 6}
            textAnchor="middle"
            fontSize={12}
            fill={INK.secondary}
          >
            1 − specificity (false-positive rate)
          </text>
          <text
            x={12}
            y={(T + H - B) / 2}
            textAnchor="middle"
            fontSize={12}
            fill={INK.secondary}
            transform={`rotate(-90 12 ${(T + H - B) / 2})`}
          >
            Sensitivity
          </text>
          <line
            x1={x(0)}
            y1={y(0)}
            x2={x(1)}
            y2={y(1)}
            stroke={INK.axis}
            strokeWidth={1}
            strokeDasharray="4 4"
          />
          <path d={`${path}L${x(1)},${y(0)}L${x(0)},${y(0)}Z`} fill={SERIES.idrid} opacity={0.1} />
          <path
            d={path}
            fill="none"
            stroke={SERIES.idrid}
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          <circle
            cx={x(op.fpr)}
            cy={y(op.tpr)}
            r={5}
            fill={INK.primary}
            stroke={INK.surface}
            strokeWidth={2}
          />
          <text x={x(op.fpr) + 10} y={y(op.tpr) + 16} fontSize={11} fill={INK.primary}>
            grade ≥ 2: sens {fmt(op.tpr, 2)}, spec {fmt(operatingPoint.specificity, 2)}
          </text>
          {h && (
            <g>
              <line
                x1={x(h.fpr)}
                x2={x(h.fpr)}
                y1={y(0)}
                y2={y(1)}
                stroke={INK.axis}
                strokeWidth={1}
              />
              <circle
                cx={x(h.fpr)}
                cy={y(h.tpr)}
                r={4.5}
                fill={SERIES.idrid}
                stroke={INK.surface}
                strokeWidth={2}
              />
            </g>
          )}
          <rect
            x={L}
            y={T}
            width={W - L - R}
            height={H - T - B}
            fill="transparent"
            tabIndex={0}
            aria-label="Move along the ROC curve"
            onPointerMove={onMove}
            onPointerLeave={() => setHi(null)}
            onFocus={() => setHi(Math.floor(roc.length / 2))}
            onBlur={() => setHi(null)}
            onKeyDown={(e) => {
              if (e.key === "ArrowRight") setHi((v) => Math.min(roc.length - 1, (v ?? 0) + 1));
              if (e.key === "ArrowLeft") setHi((v) => Math.max(0, (v ?? 0) - 1));
            }}
            className="outline-none"
          />
        </svg>
        {h && (
          <ChartTooltip x={x(h.fpr)} y={y(h.tpr)} width={W} height={H}>
            <TipRow color={SERIES.idrid} value={fmt(h.tpr)} label="sensitivity" />
            <TipRow value={fmt(1 - h.fpr)} label="specificity" />
            <p className="mt-0.5 text-muted-foreground">
              refer if P(referable) ≥ {fmt(h.threshold)}
            </p>
          </ChartTooltip>
        )}
      </div>
    </ChartCard>
  );
}
