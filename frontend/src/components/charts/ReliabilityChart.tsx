import { useState } from "react";
import { ChartCard, ChartTooltip, DataTable, INK, SERIES, TipRow, fmt, ticks } from "./chart-kit";

const W = 420;
const H = 380;
const L = 48;
const R = 12;
const T = 12;
const B = 44;

interface Bin {
  low: number;
  high: number;
  n: number;
  confidence: number;
  accuracy: number;
}

/** Reliability diagram: mean confidence vs observed accuracy per confidence bin (served model, IDRiD). */
export function ReliabilityChart({
  bins,
  ece,
  n,
  eamEce,
}: {
  bins: Bin[];
  ece: number;
  n: number;
  eamEce: number | null;
}) {
  const [hi, setHi] = useState<number | null>(null);
  const x = (v: number) => L + v * (W - L - R);
  const y = (v: number) => H - B - v * (H - T - B);
  const maxN = Math.max(...bins.map((b) => b.n));
  const path = bins.map((b, i) => `${i ? "L" : "M"}${x(b.confidence)},${y(b.accuracy)}`).join("");
  const h = hi != null ? bins[hi] : null;

  return (
    <ChartCard
      id="reliability"
      title="Is the confidence honest? Reliability on IDRiD"
      subtitle={`Served model on ${n} IDRiD photos, binned by confidence (10 bins). On the diagonal, "80% confident" means right 80% of the time.`}
      legend={[
        { label: `IDRiD · ECE ${fmt(ece)}`, color: SERIES.idrid },
        { label: "Perfect calibration", color: INK.axis, kind: "line" },
      ]}
      table={
        <DataTable
          head={["Confidence bin", "Photos", "Mean confidence", "Accuracy"]}
          rows={bins.map((b) => [
            `${fmt(b.low, 1)}–${fmt(b.high, 1)}`,
            b.n,
            fmt(b.confidence),
            fmt(b.accuracy),
          ])}
        />
      }
      footnote={`Dot size = photos in the bin. Below the diagonal = over-confident. On EAM test the same model is well calibrated (ECE ${fmt(eamEce)}); IDRiD photos come from a different camera and population than the training data.`}
    >
      <div className="relative mx-auto max-w-md">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto w-full"
          role="img"
          aria-label={`Reliability diagram, ECE ${fmt(ece)}`}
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
            Model confidence
          </text>
          <text
            x={12}
            y={(T + H - B) / 2}
            textAnchor="middle"
            fontSize={12}
            fill={INK.secondary}
            transform={`rotate(-90 12 ${(T + H - B) / 2})`}
          >
            Observed accuracy
          </text>
          <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke={INK.axis} strokeWidth={1.5} />
          <path d={path} fill="none" stroke={SERIES.idrid} strokeWidth={2} strokeLinejoin="round" />
          {bins.map((b, i) => (
            <g
              key={b.low}
              tabIndex={0}
              role="img"
              aria-label={`Confidence ${fmt(b.low, 1)} to ${fmt(b.high, 1)}: ${b.n} photos, accuracy ${fmt(b.accuracy)}`}
              onPointerEnter={() => setHi(i)}
              onPointerLeave={() => setHi(null)}
              onFocus={() => setHi(i)}
              onBlur={() => setHi(null)}
              className="outline-none"
            >
              <circle cx={x(b.confidence)} cy={y(b.accuracy)} r={14} fill="transparent" />
              <circle
                cx={x(b.confidence)}
                cy={y(b.accuracy)}
                r={4 + 6 * Math.sqrt(b.n / maxN)}
                fill={SERIES.idrid}
                stroke={INK.surface}
                strokeWidth={2}
                opacity={hi === i ? 1 : 0.9}
              />
            </g>
          ))}
        </svg>
        {h && (
          <ChartTooltip x={x(h.confidence)} y={y(h.accuracy)} width={W} height={H}>
            <TipRow color={SERIES.idrid} value={fmt(h.accuracy)} label="accuracy" />
            <TipRow value={fmt(h.confidence)} label="mean confidence" />
            <p className="text-muted-foreground">{h.n} photos</p>
          </ChartTooltip>
        )}
      </div>
    </ChartCard>
  );
}
