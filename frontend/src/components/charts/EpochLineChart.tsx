import { useState, type PointerEvent } from "react";
import { ChartCard, ChartTooltip, DataTable, INK, TipRow, fmt } from "./chart-kit";
import type { EpochRow } from "@/lib/model-card";

const W = 520;
const H = 240;
const L = 44;
const R = 64;
const T = 14;
const B = 34;

interface Series {
  key: keyof EpochRow;
  label: string;
  color: string;
}

interface Props {
  id: string;
  title: string;
  subtitle: string;
  rows: EpochRow[];
  series: Series[];
  domain: [number, number];
  step: number;
  selectedEpoch: number | null;
  digits?: number;
}

/** Metric(s) by training epoch, one y-axis, crosshair tooltip, the selected checkpoint marked. */
export function EpochLineChart({
  id,
  title,
  subtitle,
  rows,
  series,
  domain,
  step,
  selectedEpoch,
  digits = 3,
}: Props) {
  const [hi, setHi] = useState<number | null>(null);
  const [lo, hiD] = domain;
  const e0 = rows[0]?.epoch ?? 1;
  const e1 = rows.at(-1)?.epoch ?? 1;
  const x = (e: number) => L + ((e - e0) / Math.max(1, e1 - e0)) * (W - L - R);
  const y = (v: number) => H - B - ((v - lo) / (hiD - lo)) * (H - T - B);
  const yTicks: number[] = [];
  for (let v = lo; v <= hiD + 1e-9; v += step) yTicks.push(Math.round(v * 1000) / 1000);

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const ep = Math.round(e0 + ((px - L) / (W - L - R)) * (e1 - e0));
    setHi(
      Math.max(
        0,
        Math.min(
          rows.length - 1,
          rows.findIndex((r) => r.epoch === ep),
        ),
      ),
    );
  };
  const h = hi != null ? rows[hi] : null;
  const last = rows.at(-1);

  return (
    <ChartCard
      id={id}
      title={title}
      subtitle={subtitle}
      legend={
        series.length > 1
          ? series.map((s) => ({ label: s.label, color: s.color, kind: "line" as const }))
          : undefined
      }
      table={
        <DataTable
          head={["Epoch", ...series.map((s) => s.label)]}
          rows={rows.map((r) => [
            `${r.epoch}${r.epoch === selectedEpoch ? " (selected)" : ""}`,
            ...series.map((s) => fmt(r[s.key] as number, digits)),
          ])}
        />
      }
    >
      <div className="relative">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto w-full"
          role="img"
          aria-label={title}
        >
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke={INK.grid} strokeWidth={1} />
              <text x={L - 6} y={y(t) + 4} textAnchor="end" fontSize={11} fill={INK.secondary}>
                {t.toFixed(step < 0.1 ? 2 : 1)}
              </text>
            </g>
          ))}
          {rows.map((r) => (
            <text
              key={r.epoch}
              x={x(r.epoch)}
              y={H - B + 16}
              textAnchor="middle"
              fontSize={11}
              fill={INK.secondary}
            >
              {r.epoch}
            </text>
          ))}
          <text
            x={(L + W - R) / 2}
            y={H - 2}
            textAnchor="middle"
            fontSize={11}
            fill={INK.secondary}
          >
            Epoch
          </text>
          {selectedEpoch != null && (
            <g>
              <line
                x1={x(selectedEpoch)}
                x2={x(selectedEpoch)}
                y1={T}
                y2={H - B}
                stroke={INK.primary}
                strokeWidth={1}
              />
              <text x={x(selectedEpoch) + 4} y={T + 10} fontSize={11} fill={INK.primary}>
                selected
              </text>
            </g>
          )}
          {series.map((s) => (
            <g key={s.key}>
              <path
                d={rows
                  .map((r, i) => `${i ? "L" : "M"}${x(r.epoch)},${y(r[s.key] as number)}`)
                  .join("")}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {last && (
                <>
                  <circle
                    cx={x(last.epoch)}
                    cy={y(last[s.key] as number)}
                    r={4}
                    fill={s.color}
                    stroke={INK.surface}
                    strokeWidth={2}
                  />
                  <text
                    x={x(last.epoch) + 8}
                    y={y(last[s.key] as number) + 4}
                    fontSize={11}
                    fill={INK.primary}
                  >
                    {series.length > 1 ? s.label.split(" ")[0] : fmt(last[s.key] as number, digits)}
                  </text>
                </>
              )}
            </g>
          ))}
          {h && (
            <g>
              <line
                x1={x(h.epoch)}
                x2={x(h.epoch)}
                y1={T}
                y2={H - B}
                stroke={INK.axis}
                strokeWidth={1}
              />
              {series.map((s) => (
                <circle
                  key={s.key}
                  cx={x(h.epoch)}
                  cy={y(h[s.key] as number)}
                  r={4.5}
                  fill={s.color}
                  stroke={INK.surface}
                  strokeWidth={2}
                />
              ))}
            </g>
          )}
          <rect
            x={L}
            y={T}
            width={W - L - R}
            height={H - T - B}
            fill="transparent"
            tabIndex={0}
            aria-label={`${title}: use the arrow keys to move between epochs`}
            onPointerMove={onMove}
            onPointerLeave={() => setHi(null)}
            onFocus={() => setHi(rows.length - 1)}
            onBlur={() => setHi(null)}
            onKeyDown={(e) => {
              if (e.key === "ArrowRight") setHi((v) => Math.min(rows.length - 1, (v ?? 0) + 1));
              if (e.key === "ArrowLeft") setHi((v) => Math.max(0, (v ?? 0) - 1));
            }}
            className="outline-none"
          />
        </svg>
        {h && (
          <ChartTooltip x={x(h.epoch)} y={y(h[series[0]!.key] as number)} width={W} height={H}>
            <p className="mb-0.5 text-muted-foreground">
              Epoch {h.epoch}
              {h.epoch === selectedEpoch ? " · selected" : ""}
            </p>
            {series.map((s) => (
              <TipRow
                key={s.key}
                color={s.color}
                value={fmt(h[s.key] as number, digits)}
                label={s.label}
              />
            ))}
          </ChartTooltip>
        )}
      </div>
    </ChartCard>
  );
}
