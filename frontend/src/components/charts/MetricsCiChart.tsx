import { useState } from "react";
import { ChartCard, ChartTooltip, DataTable, INK, SERIES, TipRow, fmt, ticks } from "./chart-kit";
import { METRIC_LABELS, type Cohort, type MetricKey } from "@/lib/model-card";

const W = 640;
const LABEL_W = 196;
const X0 = LABEL_W + 8;
const X1 = W - 16;
const ROW = 38;
const TOP = 8;
const LO = 0.4;
const HI = 1;

interface Props {
  metrics: MetricKey[];
  eam: Cohort;
  idrid: Cohort;
}

/** Point estimate and 95% bootstrap CI per metric, EAM test (blue) vs IDRiD (orange), one 0.4–1 axis. */
export function MetricsCiChart({ metrics, eam, idrid }: Props) {
  const [hover, setHover] = useState<{ m: MetricKey; c: "eam" | "idrid" } | null>(null);
  const H = TOP + metrics.length * ROW + 28;
  const x = (v: number) => X0 + ((Math.max(LO, v) - LO) / (HI - LO)) * (X1 - X0);
  const series = [
    { key: "eam" as const, cohort: eam, color: SERIES.eam, dy: -7 },
    { key: "idrid" as const, cohort: idrid, color: SERIES.idrid, dy: 7 },
  ];
  const hovered = hover ? series.find((s) => s.key === hover.c) : null;
  const hv = hover && hovered ? hovered.cohort.metrics[hover.m] : null;
  const hy = hover ? TOP + metrics.indexOf(hover.m) * ROW + ROW / 2 + (hovered?.dy ?? 0) : 0;

  return (
    <ChartCard
      id="metrics"
      title="Results with 95% confidence intervals"
      subtitle={`EAM test (n = ${eam.n.toLocaleString()}) vs IDRiD external test (n = ${idrid.n}); dot = estimate, line = 95% bootstrap CI (2,000 resamples). Axis starts at 0.4.`}
      legend={[
        { label: `EAM test · ${eam.n.toLocaleString()} photos`, color: SERIES.eam },
        { label: `IDRiD · ${idrid.n} photos, never trained on`, color: SERIES.idrid },
      ]}
      table={
        <DataTable
          head={["Metric", "EAM test", "EAM 95% CI", "IDRiD", "IDRiD 95% CI"]}
          rows={metrics.map((m) => [
            METRIC_LABELS[m].label,
            fmt(eam.metrics[m].value),
            `${fmt(eam.metrics[m].low)} – ${fmt(eam.metrics[m].high)}`,
            fmt(idrid.metrics[m].value),
            `${fmt(idrid.metrics[m].low)} – ${fmt(idrid.metrics[m].high)}`,
          ])}
        />
      }
      footnote="EAM CIs resample patient groups (both eyes together); IDRiD CIs resample photos. Hover or focus a dot for the numbers."
    >
      <div className="relative mx-auto max-w-3xl">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto w-full"
          role="img"
          aria-label="Metric estimates with confidence intervals for EAM test and IDRiD"
        >
          {ticks(LO, HI, 0.1).map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={TOP} y2={H - 24} stroke={INK.grid} strokeWidth={1} />
              <text
                x={x(t)}
                y={H - 8}
                textAnchor="middle"
                fontSize={11}
                fill={INK.secondary}
                className="tabular-nums"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}
          {metrics.map((m, i) => {
            const cy = TOP + i * ROW + ROW / 2;
            return (
              <g key={m}>
                <text x={LABEL_W} y={cy + 4} textAnchor="end" fontSize={12} fill={INK.primary}>
                  {METRIC_LABELS[m].label}
                </text>
                {series.map((s) => {
                  const v = s.cohort.metrics[m];
                  const y = cy + s.dy;
                  const active = hover?.m === m && hover.c === s.key;
                  return (
                    <g
                      key={s.key}
                      tabIndex={0}
                      role="img"
                      aria-label={`${METRIC_LABELS[m].label}, ${s.cohort.label}: ${fmt(v.value)} (95% CI ${fmt(v.low)} to ${fmt(v.high)})`}
                      onPointerEnter={() => setHover({ m, c: s.key })}
                      onPointerLeave={() => setHover(null)}
                      onFocus={() => setHover({ m, c: s.key })}
                      onBlur={() => setHover(null)}
                      className="outline-none"
                    >
                      <rect
                        x={X0 - 4}
                        y={y - 7}
                        width={X1 - X0 + 8}
                        height={14}
                        fill="transparent"
                      />
                      {v.low != null && v.high != null && (
                        <line
                          x1={x(v.low)}
                          x2={x(v.high)}
                          y1={y}
                          y2={y}
                          stroke={s.color}
                          strokeWidth={2}
                          strokeLinecap="round"
                        />
                      )}
                      <circle
                        cx={x(v.value)}
                        cy={y}
                        r={active ? 6 : 4.5}
                        fill={s.color}
                        stroke={INK.surface}
                        strokeWidth={2}
                      />
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
        {hover && hv && hovered && (
          <ChartTooltip x={x(hv.value)} y={hy} width={W} height={H}>
            <TipRow color={hovered.color} value={fmt(hv.value)} label={hovered.cohort.label} />
            <p className="mt-0.5 text-muted-foreground">
              95% CI {fmt(hv.low)} – {fmt(hv.high)}
            </p>
            <p className="mt-0.5 max-w-56 whitespace-normal text-muted-foreground">
              {METRIC_LABELS[hover.m].hint}
            </p>
          </ChartTooltip>
        )}
      </div>
    </ChartCard>
  );
}
