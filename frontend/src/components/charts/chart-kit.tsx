/**
 * Small SVG chart kit for the model page (no chart library). Follows the /dataviz method:
 * colour by entity (EAM = blue, IDRiD = orange, training = aqua; validated with
 * validate_palette.js --mode dark against the card surface #12191f, all pairs pass), thin marks,
 * hairline grid, text in text colours, a hover/focus tooltip on every mark, and a table view.
 */
import { useState, type ReactNode } from "react";
import { Table2, LineChart } from "lucide-react";

export const SERIES = {
  eam: "#338ced",
  idrid: "#e76624",
  train: "#00a888",
} as const;

export const INK = {
  primary: "#e3e9ee",
  secondary: "#8e9aa4",
  grid: "#26313a",
  axis: "#3b4852",
  surface: "#12191f",
} as const;

/** Single-hue sequential ramp (blue) for the dark surface: near zero recedes, high is bright. */
const RAMP = [
  "#162433",
  "#173556",
  "#1b4a80",
  "#1f5fa8",
  "#2f7bd6",
  "#519ced",
  "#84b9f3",
  "#b6d5f8",
  "#cce3fd",
];
export function rampColor(t: number): string {
  const i = Math.max(0, Math.min(RAMP.length - 1, Math.round(t * (RAMP.length - 1))));
  return RAMP[i]!;
}
/** Text inside a ramp cell: near-black on the light end, white on the dark end. */
export function rampInk(t: number): string {
  return t > 0.62 ? "#0b0b0b" : "#ffffff";
}

export interface LegendItem {
  label: string;
  color: string;
  kind?: "line" | "dot" | "swatch";
}

export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {items.map((it) => (
        <li key={it.label} className="inline-flex items-center gap-1.5">
          {it.kind === "line" ? (
            <span className="inline-block h-0.5 w-4 rounded" style={{ background: it.color }} />
          ) : it.kind === "swatch" ? (
            <span className="inline-block h-3 w-3 rounded-sm" style={{ background: it.color }} />
          ) : (
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{ background: it.color }}
            />
          )}
          {it.label}
        </li>
      ))}
    </ul>
  );
}

/** A chart card: title, subtitle, legend, the chart, and a "table" toggle with the same values. */
export function ChartCard({
  id,
  title,
  subtitle,
  legend,
  table,
  children,
  footnote,
}: {
  id?: string;
  title: string;
  subtitle?: ReactNode;
  legend?: LegendItem[] | undefined;
  table: ReactNode;
  children: ReactNode;
  footnote?: ReactNode;
}) {
  const [asTable, setAsTable] = useState(false);
  return (
    <figure id={id} className="scroll-mt-4 space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <figcaption className="min-w-0">
          <p className="text-base font-semibold text-foreground">{title}</p>
          {subtitle && <p className="text-xs text-muted-foreground">{subtitle}</p>}
        </figcaption>
        <button
          type="button"
          onClick={() => setAsTable((v) => !v)}
          aria-pressed={asTable}
          className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-muted-foreground hover:bg-secondary hover:text-foreground"
        >
          {asTable ? <LineChart className="h-3.5 w-3.5" /> : <Table2 className="h-3.5 w-3.5" />}
          {asTable ? "Chart" : "Table"}
        </button>
      </div>
      {legend && !asTable && <Legend items={legend} />}
      {asTable ? <div className="overflow-x-auto">{table}</div> : children}
      {footnote && <p className="text-[11px] text-muted-foreground">{footnote}</p>}
    </figure>
  );
}

/** Tooltip placed over the SVG at viewBox coordinates (x, y) of a W × H chart. */
export function ChartTooltip({
  x,
  y,
  width,
  height,
  children,
}: {
  x: number;
  y: number;
  width: number;
  height: number;
  children: ReactNode;
}) {
  const left = (x / width) * 100;
  const top = (y / height) * 100;
  const flip = left > 60;
  return (
    <div
      role="status"
      className="pointer-events-none absolute z-10 min-w-36 rounded-md border border-border bg-popover px-2.5 py-1.5 text-xs text-popover-foreground shadow-lg"
      style={{
        left: `${left}%`,
        top: `${top}%`,
        transform: `translate(${flip ? "calc(-100% - 10px)" : "10px"}, -50%)`,
      }}
    >
      {children}
    </div>
  );
}

/** One tooltip row: a short line key in the series colour, the value strong, the name after it. */
export function TipRow({ color, value, label }: { color?: string; value: string; label: string }) {
  return (
    <div className="flex items-center gap-1.5 whitespace-nowrap">
      {color && <span className="inline-block h-0.5 w-3 rounded" style={{ background: color }} />}
      <strong className="font-semibold text-foreground">{value}</strong>
      <span className="text-muted-foreground">{label}</span>
    </div>
  );
}

export function DataTable({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="min-w-0 max-w-full overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="border-b border-border text-muted-foreground">
          <tr>
            {head.map((h) => (
              <th key={h} className="px-2 py-1.5 font-medium">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-border/60 tabular-nums">
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td
                  key={j}
                  className={`px-2 py-1 ${j === 0 ? "text-foreground" : "font-mono text-muted-foreground"}`}
                >
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const fmt = (x: number | null | undefined, d = 3) => (x == null ? "—" : x.toFixed(d));
export const ticks = (lo: number, hi: number, step: number) => {
  const out: number[] = [];
  for (let v = lo; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1000) / 1000);
  return out;
};
