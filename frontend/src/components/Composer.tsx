import { useState, type FormEvent, type KeyboardEvent } from "react";
import { MAX_QUESTION_CHARS } from "../api.ts";

/** The question box: Enter sends, Shift+Enter adds a line. */
export function Composer({
  disabled,
  onSend,
}: {
  disabled: boolean;
  onSend: (question: string) => void;
}) {
  const [text, setText] = useState("");
  const question = text.trim();
  const canSend = !disabled && question.length > 0;

  function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!canSend) return;
    onSend(question);
    setText("");
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  const remaining = MAX_QUESTION_CHARS - text.length;
  return (
    <form onSubmit={submit}>
      <label htmlFor="question" className="sr-only">
        Ask about a company's filings
      </label>
      {/* The box draws the focus ring, so the textarea inside it doesn't */}
      <div className="flex items-end gap-2 rounded-xl border border-slate-300 bg-white p-2 shadow-sm transition-shadow focus-within:border-navy-500 focus-within:ring-4 focus-within:ring-navy-100">
        <textarea
          id="question"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          maxLength={MAX_QUESTION_CHARS}
          rows={2}
          placeholder="Ask about a company's 10-K or 10-Q filings…"
          className="block min-w-0 flex-1 resize-none bg-transparent px-2 py-1.5 text-base leading-6 text-slate-900 placeholder:text-slate-400 focus:outline-none"
        />
        <div className="flex shrink-0 items-center gap-3">
          {remaining <= 100 && (
            <span className="text-xs text-slate-500 tabular-nums">{remaining}</span>
          )}
          <button
            type="submit"
            disabled={!canSend}
            className="inline-flex h-10 items-center gap-1.5 rounded-lg bg-navy-800 px-4 text-sm font-semibold text-white transition-colors hover:bg-navy-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy-600 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
          >
            Send
            <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" aria-hidden>
              <path d="M3 8h10M9 4l4 4-4 4" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
      </div>
    </form>
  );
}
