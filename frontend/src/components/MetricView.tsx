import { useId } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Rectangle,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type BarShapeProps,
} from "recharts";
import type { MetricRow, ToolResult, Unit } from "../api.ts";
import { formatExact, formatValue, metricLabel, periodLabel } from "../format.ts";

// Same values as the navy, slate and rose colors in index.css and Tailwind
const ACCENT = "#335787"; // navy-600
const NEGATIVE = "#e11d48"; // rose-600
const GRID = "#e2e8f0"; // slate-200
const AXIS = "#64748b"; // slate-500
const INK = "#15253d"; // navy-900

interface Point {
  label: string;
  value: number;
}

function Chart({ kind, data, unit, name }: { kind: "bar" | "line"; data: Point[]; unit: Unit; name: string }) {
  // An SVG id: useId's own characters aren't safe in url(#...)
  const fillId = `area-${useId().replace(/[^\w-]/g, "")}`;
  const xAxis = (
    <XAxis
      dataKey="label"
      tick={{ fontSize: 12, fill: AXIS }}
      tickLine={false}
      axisLine={{ stroke: GRID }}
      tickMargin={8}
      padding={kind === "line" ? { left: 20, right: 20 } : undefined}
    />
  );
  const yAxis = (
    <YAxis
      tick={{ fontSize: 12, fill: AXIS }}
      tickLine={false}
      axisLine={false}
      tickMargin={6}
      width={64}
      tickFormatter={(v: number) => formatValue(v, unit)}
    />
  );
  const grid = <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />;
  const tooltip = (
    <Tooltip
      formatter={(v) => [formatValue(Number(v), unit), name]}
      cursor={kind === "bar" ? { fill: "#f1f5f9" } : { stroke: GRID }}
      contentStyle={{
        fontSize: 12,
        borderRadius: 8,
        border: `1px solid ${GRID}`,
        boxShadow: "0 4px 12px rgb(15 23 42 / 0.08)",
      }}
      labelStyle={{ color: INK, fontWeight: 600, marginBottom: 2 }}
      itemStyle={{ color: INK }}
    />
  );
  const margin = { top: 12, right: 12, bottom: 4, left: 4 };
  return (
    <div className="h-64 w-full" role="img" aria-label={`${name} chart`}>
      <ResponsiveContainer width="100%" height="100%">
        {kind === "bar" ? (
          <BarChart data={data} margin={margin}>
            {grid}
            {xAxis}
            {yAxis}
            {tooltip}
            <Bar
              dataKey="value"
              name={name}
              radius={[4, 4, 0, 0]}
              maxBarSize={56}
              shape={(props: BarShapeProps) => (
                <Rectangle
                  {...props}
                  fill={(props.payload as Point).value < 0 ? NEGATIVE : ACCENT}
                />
              )}
            />
          </BarChart>
        ) : (
          <AreaChart data={data} margin={margin}>
            <defs>
              <linearGradient id={fillId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={ACCENT} stopOpacity={0.22} />
                <stop offset="100%" stopColor={ACCENT} stopOpacity={0.02} />
              </linearGradient>
            </defs>
            {grid}
            {xAxis}
            {yAxis}
            {tooltip}
            <Area
              type="monotone"
              dataKey="value"
              name={name}
              stroke={ACCENT}
              strokeWidth={2}
              fill={`url(#${fillId})`}
              dot={{ r: 3.5, fill: "#fff", stroke: ACCENT, strokeWidth: 2 }}
              activeDot={{ r: 5, fill: ACCENT, stroke: "#fff", strokeWidth: 2 }}
            />
          </AreaChart>
        )}
      </ResponsiveContainer>
    </div>
  );
}

function ValuesTable({ rows }: { rows: MetricRow[] }) {
  const cell = "px-3 py-2.5 sm:px-4";
  // The period end is the first column to go on a narrow screen
  const endCol = "hidden sm:table-cell";
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="bg-slate-50">
          <tr className="border-b border-slate-200 text-[11px] tracking-wider text-slate-500 uppercase">
            <th scope="col" className={`${cell} py-2 font-semibold`}>Company</th>
            <th scope="col" className={`${cell} py-2 font-semibold`}>Period</th>
            <th scope="col" className={`${cell} ${endCol} py-2 font-semibold`}>Period end</th>
            <th scope="col" className={`${cell} py-2 text-right font-semibold`}>Value</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {rows.map((r) => {
            const value = Number(r.value);
            return (
              <tr key={`${r.ticker}-${r.fiscal_year}-${r.fiscal_period}`} className="hover:bg-slate-50/70">
                <td className={`${cell} font-semibold text-navy-900`}>{r.ticker}</td>
                <td className={`${cell} text-slate-700`}>{periodLabel(r.fiscal_year, r.fiscal_period)}</td>
                <td className={`${cell} ${endCol} text-slate-500 tabular-nums`}>{r.period_end}</td>
                <td
                  className={`${cell} text-right font-medium tabular-nums ${value < 0 ? "text-rose-700" : "text-slate-900"}`}
                  title={formatExact(value, r.unit)}
                >
                  {formatValue(value, r.unit)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** The tool's rows as a table, bar chart (companies) or line chart (a series). */
export function MetricView({ tool }: { tool: ToolResult }) {
  const { rows, missing, note } = tool;
  if (!rows.length && !missing.length && !note) return null;

  const metric = rows[0]?.metric ?? (tool.args.metric as string | undefined) ?? null;
  const name = metricLabel(metric);
  const unit = rows[0]?.unit ?? "USD";
  const tickers = new Set(rows.map((r) => r.ticker));

  // A line chart needs one company; a bar chart needs one period. Otherwise a table.
  let kind: "table" | "bar" | "line" = tool.chart;
  if (rows.length < 2) kind = "table";
  if (kind === "line" && tickers.size > 1) kind = "table";

  const data: Point[] = rows.map((r) => ({
    label: kind === "bar" ? r.ticker : periodLabel(r.fiscal_year, r.fiscal_period),
    value: Number(r.value),
  }));

  let subtitle = "";
  if (rows.length) {
    if (kind === "line") subtitle = [...tickers][0];
    else if (kind === "bar") subtitle = periodLabel(rows[0].fiscal_year, rows[0].fiscal_period);
  }

  return (
    <section className="overflow-hidden rounded-lg border border-slate-200 bg-white">
      <header className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 border-b border-slate-200 px-4 py-3">
        <h3 className="text-sm font-semibold text-navy-900">
          {name}
          {subtitle && <span className="font-normal text-slate-500"> · {subtitle}</span>}
        </h3>
        {rows.length > 0 && (
          <span className="text-xs text-slate-500">
            {unit === "USD/shares" ? "USD per share" : "USD"}
          </span>
        )}
      </header>
      {kind !== "table" && (
        <div className="border-b border-slate-200 px-2 pt-4 pb-2 sm:px-4">
          <Chart kind={kind} data={data} unit={unit} name={name} />
        </div>
      )}
      {rows.length > 0 && <ValuesTable rows={rows} />}
      {(note || missing.length > 0) && (
        <div
          className={`space-y-1 bg-slate-50/70 px-4 py-2.5 text-xs leading-5 ${rows.length ? "border-t border-slate-200" : ""}`}
        >
          {note && <p className="text-slate-600">{capitalize(note)}.</p>}
          {missing.length > 0 && (
            <p className="text-amber-800">
              No data for{" "}
              {missing.map((m) => `${m.ticker} ${periodLabel(m.fiscal_year, m.fiscal_period)}`).join(", ")}.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
