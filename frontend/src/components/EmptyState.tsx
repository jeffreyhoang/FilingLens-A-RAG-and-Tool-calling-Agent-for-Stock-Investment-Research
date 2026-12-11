const EXAMPLES = [
  "How does Apple describe the main risks to its business in its fiscal 2024 10-K?",
  "What was NVIDIA's revenue in fiscal 2025?",
  "Compare revenue for Apple, Microsoft and Alphabet in fiscal 2024.",
  "Show Tesla's net income from fiscal 2019 to 2024.",
  "How did Microsoft's operating income change in fiscal 2024, and what drove it?",
];

// The companies in data/companies.json
const COMPANIES: [string, string][] = [
  ["AAPL", "Apple"],
  ["MSFT", "Microsoft"],
  ["GOOGL", "Alphabet"],
  ["AMZN", "Amazon"],
  ["NFLX", "Netflix"],
  ["NVDA", "NVIDIA"],
  ["TSLA", "Tesla"],
  ["CSCO", "Cisco"],
  ["ORCL", "Oracle"],
  ["ADBE", "Adobe"],
];

export function EmptyState({ onPick }: { onPick: (question: string) => void }) {
  return (
    <div className="mx-auto max-w-2xl py-4 sm:py-10">
      <div className="text-center">
        <p className="text-xs font-semibold tracking-widest text-navy-600 uppercase">
          SEC filings research
        </p>
        <h2 className="mt-2 text-2xl font-semibold tracking-tight text-navy-950 sm:text-3xl">
          Ask about a company's filings
        </h2>
        <p className="mx-auto mt-3 max-w-lg text-[15px] leading-6 text-slate-600">
          Answers come from 10-K and 10-Q filings, fiscal 2016 onward, with citations to the
          filing.
        </p>
      </div>

      <h3 className="sr-only">Companies covered</h3>
      <ul className="mt-6 flex flex-wrap justify-center gap-2">
        {COMPANIES.map(([ticker, name]) => (
          <li
            key={ticker}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs shadow-xs"
          >
            <span className="font-semibold tracking-wide text-navy-800">{ticker}</span>
            <span className="text-slate-500">{name}</span>
          </li>
        ))}
      </ul>

      <h3 className="mt-10 mb-3 text-xs font-semibold tracking-wider text-slate-500 uppercase">
        Try a question
      </h3>
      <ul className="space-y-2">
        {EXAMPLES.map((q) => (
          <li key={q}>
            <button
              type="button"
              onClick={() => onPick(q)}
              className="group flex w-full items-center justify-between gap-4 rounded-lg border border-slate-200 bg-white px-4 py-3 text-left text-sm leading-6 text-slate-700 shadow-xs transition-colors hover:border-navy-300 hover:bg-navy-50 hover:text-navy-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy-600"
            >
              {q}
              <span
                aria-hidden
                className="text-slate-300 transition group-hover:translate-x-0.5 group-hover:text-navy-500"
              >
                →
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
