import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  chat,
  health,
  MAX_HISTORY,
  type ChatResponse,
  type HistoryMessage,
} from "./api.ts";
import { Composer } from "./components/Composer.tsx";
import { EmptyState } from "./components/EmptyState.tsx";
import { AssistantMessage, ErrorMessage, Loading, UserMessage } from "./components/Messages.tsx";

// The conversation lives only in memory: a page refresh clears it.
type Turn =
  | { id: number; kind: "user"; text: string }
  | { id: number; kind: "assistant"; response: ChatResponse }
  | { id: number; kind: "error"; text: string };

// A turn before it gets its id (Omit applied to each member of the union)
type NewTurn = Turn extends infer T ? (T extends Turn ? Omit<T, "id"> : never) : never;

type Status = "checking" | "online" | "offline";

/** Earlier user questions and assistant replies, as the API expects them. */
function toHistory(turns: Turn[]): HistoryMessage[] {
  const history: HistoryMessage[] = [];
  for (const t of turns) {
    if (t.kind === "user") history.push({ role: "user", content: t.text });
    if (t.kind === "assistant") history.push({ role: "assistant", content: t.response.answer });
  }
  return history.slice(-MAX_HISTORY);
}

function StatusPill({ status }: { status: Status }) {
  const [dot, short, long] = {
    checking: ["bg-slate-400", "Connecting…", "Connecting…"],
    online: ["bg-emerald-400", "Connected", "Backend connected"],
    offline: ["bg-rose-400", "Offline", "Backend offline"],
  }[status];
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-1 text-xs font-medium text-navy-100 ring-1 ring-white/10 ring-inset">
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} aria-hidden />
      <span className="sm:hidden">{short}</span>
      <span className="hidden sm:inline">{long}</span>
    </span>
  );
}

/** Bars in a rounded square: the app's mark. */
function Logo() {
  return (
    <svg viewBox="0 0 28 28" className="h-7 w-7 shrink-0" aria-hidden>
      <rect width="28" height="28" rx="7" fill="#436ea3" />
      <rect x="7" y="15" width="3.5" height="6" rx="1" fill="#fff" opacity="0.7" />
      <rect x="12.25" y="11" width="3.5" height="10" rx="1" fill="#fff" opacity="0.85" />
      <rect x="17.5" y="7" width="3.5" height="14" rx="1" fill="#fff" />
    </svg>
  );
}

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<Status>("checking");
  const nextId = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const ac = new AbortController();
    health(ac.signal).then((ok) => {
      if (!ac.signal.aborted) setStatus(ok ? "online" : "offline");
    });
    return () => ac.abort();
  }, []);

  useEffect(() => {
    // Not on the welcome screen: its heading would scroll out of view
    if (turns.length === 0 && !loading) return;
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, loading]);

  function add(turn: NewTurn) {
    const id = nextId.current++;
    setTurns((prev) => [...prev, { ...turn, id } as Turn]);
  }

  async function send(question: string) {
    if (loading) return;
    const history = toHistory(turns);
    add({ kind: "user", text: question });
    setLoading(true);
    const ac = new AbortController();
    controller.current = ac;
    try {
      const response = await chat(question, history, ac.signal);
      add({ kind: "assistant", response });
      setStatus("online");
    } catch (err) {
      if (ac.signal.aborted) return; // "New chat" during the request
      const offline = err instanceof ApiError && err.offline;
      if (offline) setStatus("offline");
      else setStatus("online");
      add({
        kind: "error",
        text: err instanceof ApiError ? err.message : "Something went wrong. Try again.",
      });
    } finally {
      if (controller.current === ac) {
        controller.current = null;
        setLoading(false);
      }
    }
  }

  function newChat() {
    controller.current?.abort();
    controller.current = null;
    setLoading(false);
    setTurns([]);
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="bg-navy-950 text-white shadow-md shadow-navy-950/10">
        <div className="mx-auto flex max-w-4xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
            <Logo />
            <h1 className="text-lg font-semibold tracking-tight">FilingLens</h1>
            <StatusPill status={status} />
          </div>
          <button
            type="button"
            onClick={newChat}
            disabled={turns.length === 0 && !loading}
            className="shrink-0 rounded-lg border border-white/20 px-3 py-1.5 sm:px-3.5 text-sm font-medium text-white transition-colors hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy-300 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-transparent"
          >
            New chat
          </button>
        </div>
      </header>

      {/* relative: screen-reader-only text (position: absolute) inside the chat
          must be placed in this scroll box, or it stretches the page below the
          composer and the whole page scrolls */}
      <main className="relative flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6" aria-live="polite">
          {turns.length === 0 && !loading ? (
            <EmptyState onPick={send} />
          ) : (
            turns.map((t) => {
              if (t.kind === "user") return <UserMessage key={t.id} text={t.text} />;
              if (t.kind === "assistant") return <AssistantMessage key={t.id} response={t.response} />;
              return <ErrorMessage key={t.id} text={t.text} />;
            })
          )}
          {loading && <Loading />}
          <div ref={endRef} />
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-4xl px-4 pt-4 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6">
          <Composer disabled={loading} onSend={send} />
          <p className="mt-3 text-center text-xs leading-5 text-slate-500">
            Research only, not financial advice. Answers come from SEC filings and may
            contain errors; check the cited filing.
          </p>
        </div>
      </footer>
    </div>
  );
}
