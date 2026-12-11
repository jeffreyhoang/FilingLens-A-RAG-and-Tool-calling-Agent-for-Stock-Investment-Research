import type { ReactNode } from "react";
import type { ChatResponse } from "../api.ts";
import { filterParts, routeLabel } from "../format.ts";
import { AnswerText } from "./AnswerText.tsx";
import { MetricView } from "./MetricView.tsx";
import { Sources } from "./Sources.tsx";

export function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <p className="max-w-[80%] rounded-2xl rounded-br-md bg-navy-800 px-4 py-3 text-[15px] leading-6 break-words whitespace-pre-wrap text-white shadow-sm">
        {text}
      </p>
    </div>
  );
}

function Chip({ children, accent = false }: { children: ReactNode; accent?: boolean }) {
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${
        accent ? "bg-navy-50 text-navy-700 ring-navy-100" : "bg-slate-50 text-slate-600 ring-slate-200"
      }`}
    >
      {children}
    </span>
  );
}

function Meta({ response }: { response: ChatResponse }) {
  const rewritten =
    response.standalone_question.trim() !== response.question.trim()
      ? response.standalone_question
      : null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <Chip accent>{routeLabel(response.route)}</Chip>
        {filterParts(response.filters).map((part) => (
          <Chip key={part}>{part}</Chip>
        ))}
      </div>
      {rewritten && (
        <p className="text-xs leading-5 text-slate-500">Answered as: “{rewritten}”</p>
      )}
    </div>
  );
}

function CheckWarning({ response }: { response: ChatResponse }) {
  const numbers = [...new Set(response.unsupported.flatMap((u) => u.numbers))];
  return (
    <p className="flex gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs leading-5 text-amber-900">
      <span aria-hidden className="font-semibold text-amber-600">
        ⚠
      </span>
      <span>
        {numbers.join(", ")} {numbers.length === 1 ? "wasn't" : "weren't"} found in the
        cited sources (underlined above). It may be computed from them, or wrong; check
        the filing before relying on it.
      </span>
    </p>
  );
}

export function AssistantMessage({ response }: { response: ChatResponse }) {
  if (response.behavior !== "answer") {
    const clarify = response.behavior === "clarify";
    return (
      <article className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div
          className={`border-l-4 px-5 py-4 sm:px-6 ${
            clarify ? "border-amber-400 bg-amber-50/70" : "border-slate-400 bg-slate-50"
          }`}
        >
          <p
            className={`text-xs font-semibold tracking-wider uppercase ${
              clarify ? "text-amber-800" : "text-slate-600"
            }`}
          >
            {clarify ? "Needs more detail" : "Can't answer this"}
          </p>
          <div className="mt-1.5 text-[15px] text-slate-800">
            <AnswerText
              text={response.answer}
              citations={response.citations}
              unsupported={response.unsupported}
            />
          </div>
          {response.unsupported?.length > 0 && (
            <div className="mt-3">
              <CheckWarning response={response} />
            </div>
          )}
        </div>
        {/* A decline can still cite what the filings do say */}
        <Sources citations={response.citations} invalid={response.invalid_citations} />
      </article>
    );
  }
  return (
    <article className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="space-y-4 px-5 py-5 sm:px-6">
        <Meta response={response} />
        <div className="text-[15px] text-slate-800">
          <AnswerText
            text={response.answer}
            citations={response.citations}
            unsupported={response.unsupported}
          />
        </div>
        {response.unsupported?.length > 0 && <CheckWarning response={response} />}
        {response.tool && <MetricView tool={response.tool} />}
      </div>
      <Sources citations={response.citations} invalid={response.invalid_citations} />
    </article>
  );
}

export function ErrorMessage({ text }: { text: string }) {
  return (
    <p
      role="alert"
      className="rounded-xl border border-l-4 border-rose-200 border-l-rose-500 bg-rose-50 px-5 py-3.5 text-sm leading-6 text-rose-900"
    >
      {text}
    </p>
  );
}

export function Loading() {
  return (
    <div
      className="inline-flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600 shadow-sm"
      role="status"
    >
      <span className="flex gap-1" aria-hidden>
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-navy-400 [animation-delay:-0.3s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-navy-400 [animation-delay:-0.15s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-navy-400" />
      </span>
      Searching filings…
    </div>
  );
}
