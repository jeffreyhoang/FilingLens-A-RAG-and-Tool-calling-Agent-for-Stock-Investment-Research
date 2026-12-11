import type { Citation } from "../api.ts";
import { metricLabel, periodLabel } from "../format.ts";

function Source({ c }: { c: Citation }) {
  const what =
    c.kind === "metric"
      ? `${metricLabel(c.metric)}, ${periodLabel(c.fiscal_year, c.fiscal_period)}`
      : (c.section ?? "Filing text");
  return (
    <li className="flex min-w-0 gap-3">
      <span className="mt-px inline-flex h-5 min-w-7 shrink-0 items-center justify-center rounded bg-white px-1 text-[11px] font-semibold text-navy-700 tabular-nums ring-1 ring-slate-200 ring-inset">
        {c.n}
      </span>
      <div className="min-w-0">
        <p className="text-sm leading-5 text-slate-800">
          <span className="font-semibold text-navy-900">{c.ticker}</span>
          <span className="text-slate-400"> · </span>
          {what}
        </p>
        <p className="mt-0.5 text-xs leading-5 break-words text-slate-500">
          Accession <span className="tabular-nums">{c.accession_no}</span>
          <span className="text-slate-300"> · </span>
          <a
            href={c.url}
            target="_blank"
            rel="noreferrer"
            className="font-medium whitespace-nowrap text-navy-600 underline-offset-2 hover:text-navy-800 hover:underline focus-visible:outline-2 focus-visible:outline-navy-600"
          >
            {c.kind === "metric" ? "Open filing on EDGAR" : "Open filing"}
            <span aria-hidden> ↗</span>
          </a>
        </p>
      </div>
    </li>
  );
}

/** The cited sources under an answer, plus any citation numbers that match none. */
export function Sources({
  citations,
  invalid,
}: {
  citations: Citation[];
  invalid: number[];
}) {
  const unique = [...new Map(citations.map((c) => [c.n, c])).values()].sort(
    (a, b) => a.n - b.n,
  );
  if (!unique.length && !invalid.length) return null;
  return (
    <section className="border-t border-slate-200 bg-slate-50/70 px-5 py-4 sm:px-6">
      <h3 className="mb-3 text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
        Sources
      </h3>
      <ol className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
        {unique.map((c) => (
          <Source key={c.n} c={c} />
        ))}
      </ol>
      {invalid.length > 0 && (
        <p className="mt-3 text-xs text-slate-500">
          {invalid.length === 1 ? "Citation" : "Citations"}{" "}
          {invalid.map((n) => `[${n}]`).join(", ")}{" "}
          {invalid.length === 1 ? "matches" : "match"} no source.
        </p>
      )}
    </section>
  );
}
