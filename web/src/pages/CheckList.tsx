import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, ExternalLink, ImageOff, Loader2, Minus, RotateCcw, Square } from "lucide-react";
import { PageHeader } from "@/components/Layout";
import { SafetyNote } from "@/components/SafetyNote";
import { Button } from "@/components/ui/button";
import { api, pct, signInUrl } from "@/lib/api";
import {
  adviceFor, checkOne, countRows, listFromQuery, listPath, MAX_LIST, nameFor, parseList, refKey, SignedOut,
  type Advice, type Row,
} from "@/lib/checkList";
import { sourceName, type ObservationRef } from "@/lib/observationLink";

const PILL = {
  high: { cls: "bg-[#4f7a43] text-white", Icon: ArrowUp },
  medium: { cls: "bg-[#c9a227] text-white", Icon: Minus },
  low: { cls: "bg-[#e9e3dc] text-[#5c4a3a]", Icon: ArrowDown },
} as const;

/** Many observations at once, one row each: the collection recommendation, Vision's answer and
 *  a link to the full result (lib/checkList.ts). The page must stay open while it works. */
export function CheckListPage() {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, retry: false });
  const [text, setText] = useState(() => listFromQuery(window.location.search));
  const parsed = useMemo(() => parseList(text), [text]);
  const [refs, setRefs] = useState<ObservationRef[]>([]);
  const [rows, setRows] = useState<Record<string, Row>>({});
  const [running, setRunning] = useState(false);
  const [waiting, setWaiting] = useState<string | null>(null);
  const [signedOut, setSignedOut] = useState(false);
  const stop = useRef<AbortController | null>(null);
  useEffect(() => () => stop.current?.abort(), []);

  const run = async (todo: ObservationRef[], rerun = false) => {
    const control = new AbortController();
    stop.current = control;
    setRunning(true);
    setSignedOut(false);
    const put = (ref: ObservationRef, row: Row) => setRows((all) => ({ ...all, [refKey(ref)]: row }));
    todo.forEach((ref) => put(ref, { state: "waiting" }));
    for (const ref of todo) {
      put(ref, { state: "checking" });
      try {
        put(ref, { state: "done", answer: await checkOne(ref, rerun, control.signal, (seconds, limit) => setWaiting(
          limit ? `You've reached this hour's limit. Going on in about ${Math.ceil(seconds / 60)} min.`
            : `Vision is busy. Trying again in ${seconds} s.`)) });
      } catch (e) {
        if (control.signal.aborted || e instanceof SignedOut) {
          put(ref, { state: "waiting" });
          if (e instanceof SignedOut) setSignedOut(true);
          break;
        }
        put(ref, { state: "failed", message: (e as Error).message });
      }
      setWaiting(null);
    }
    setWaiting(null);
    setRunning(false);
  };
  const start = () => {
    window.history.replaceState(null, "", listPath(parsed.refs));
    setRefs(parsed.refs);
    setRows({});
    void run(parsed.refs);
  };

  const shown = refs.map((ref) => rows[refKey(ref)] ?? { state: "waiting" as const });
  const counts = countRows(shown);
  const left = refs.filter((_, i) => shown[i].state === "waiting");
  const needSignIn = signedOut || (!!me.data && me.data.signin !== "off" && !me.data.user);

  return (
    <>
      <PageHeader title="Check a list">
        Paste iNaturalist observation numbers to see which finds are worth collecting. Vision reads each
        observation's photos, place and date.
      </PageHeader>
      <div className="container mx-auto grid items-start gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[300px_minmax(0,1fr)] lg:gap-8 lg:px-8 lg:py-8">
        <form className="space-y-3 lg:sticky lg:top-20" onSubmit={(e) => { e.preventDefault(); if (parsed.refs.length && !running && !needSignIn) start(); }}>
          <label htmlFor="check-list" className="block text-sm font-medium text-[#4a3728]">Observation numbers or links</label>
          <textarea id="check-list" value={text} onChange={(e) => setText(e.target.value)} readOnly={running}
                    rows={refs.length ? 6 : 10} spellCheck={false} placeholder={"123456789\n123456790"}
                    className="w-full rounded-lg border border-input bg-background px-3 py-2 text-base tabular-nums read-only:bg-muted sm:text-sm"
                    data-testid="input-check-list" />
          <ListNote parsed={parsed} />
          {needSignIn ? (
            <Button asChild className="w-full"><a href={signInUrl()}>Sign in to check</a></Button>
          ) : running ? (
            <Button type="button" variant="outline" className="w-full" onClick={() => stop.current?.abort()} data-testid="button-check-stop">
              <Square /> Stop
            </Button>
          ) : (
            <Button type="submit" className="w-full" disabled={!parsed.refs.length || !me.data} data-testid="button-check-start">
              {parsed.refs.length > 1 ? `Check ${parsed.refs.length} observations` : "Check"}
            </Button>
          )}
          <p className="text-xs text-muted-foreground">
            A new observation usually takes 10 to 30 seconds; one Vision has already answered comes back at once.
            Keep this page open until it finishes.
          </p>
        </form>

        {refs.length > 0 && (
          <section className="min-w-0 space-y-4" aria-label="Results">
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2" data-testid="check-counts">
              <Count n={counts.high} label="High" />
              <Count n={counts.medium} label="Medium" />
              <Count n={counts.low} label="Low" />
              {counts.none > 0 && <Count n={counts.none} label="No recommendation" />}
              {counts.failed > 0 && <Count n={counts.failed} label="Couldn't check" />}
              <span className="text-sm text-muted-foreground" role="status">
                {counts.left ? `${refs.length - counts.left} of ${refs.length} checked` : "All checked"}
              </span>
              {!running && left.length > 0 && !needSignIn && (
                <Button size="sm" variant="outline" onClick={() => void run(left)} data-testid="button-check-rest">
                  Check the other {left.length}
                </Button>
              )}
            </div>
            {signedOut && <p className="text-sm text-destructive" role="alert">You've been signed out. Sign in to check the rest.</p>}
            {waiting && <p className="text-sm text-[#5c4a3a]" role="status">{waiting}</p>}
            <ul className="divide-y divide-[#A87146]/15 border-y border-[#A87146]/15">
              {refs.map((ref, i) => (
                <ResultRow key={refKey(ref)} obs={ref} row={shown[i]}
                           onRetry={running || needSignIn ? undefined : (rerun) => void run([ref], rerun)} />
              ))}
            </ul>
            <SafetyNote />
          </section>
        )}
      </div>
    </>
  );
}

function ListNote({ parsed }: { parsed: ReturnType<typeof parseList> }) {
  const notes = [
    parsed.unread.length > 0
      && `Not an observation number or link: ${parsed.unread.slice(0, 5).join(", ")}${parsed.unread.length > 5 ? ` and ${parsed.unread.length - 5} more` : ""}.`,
    parsed.repeats > 0 && `${parsed.repeats} repeated ${parsed.repeats === 1 ? "number is" : "numbers are"} checked once.`,
    parsed.over > 0 && `A list holds ${MAX_LIST}. Check the last ${parsed.over} as another list.`,
  ].filter(Boolean);
  return notes.length ? <div className="space-y-1 break-words text-sm text-[#5c4a3a]" aria-live="polite">{notes.map((n) => <p key={String(n)}>{n}</p>)}</div> : null;
}

function Count({ n, label }: { n: number; label: string }) {
  return <span className="text-sm text-[#5c4a3a]"><strong className="text-lg tabular-nums text-[#4a3728]">{n}</strong> {label}</span>;
}

/** One observation: the recommendation first, then what Vision named it. */
export function ResultRow({ obs, row, onRetry }: { obs: ObservationRef; row: Row; onRetry?: (rerun: boolean) => void }) {
  const done = row.state === "done" ? row.answer : null;
  const advice = done ? adviceFor(done) : null;
  const named = done ? nameFor(done) : null;
  const href = done?.observation.url
    ?? (obs.source === "inat" ? `https://www.inaturalist.org/observations/${obs.id}` : `https://mushroomobserver.org/${obs.id}`);
  const retry = row.state === "failed" ? "again" : advice?.retry;
  return (
    <li className="grid grid-cols-[56px_minmax(0,1fr)] gap-x-3 gap-y-2 py-3 sm:grid-cols-[56px_minmax(0,1.3fr)_minmax(0,1fr)] sm:gap-x-4"
        data-testid={`check-row-${obs.id}`}>
      <Thumb url={done?.observation.photo ?? null} busy={row.state === "checking"} />
      <div className="min-w-0">
        {advice ? <AdviceLine a={advice} /> : (
          <p className={`text-sm ${row.state === "failed" ? "text-destructive" : "text-muted-foreground"}`}>
            {row.state === "failed" ? `Couldn't check: ${row.message}` : row.state === "checking" ? "Checking…" : "Waiting"}
          </p>
        )}
        {retry && onRetry && (
          <button type="button" className="mt-1 inline-flex min-h-6 items-center gap-1 text-sm font-medium text-[#4f7a43] underline"
                  onClick={() => onRetry(retry === "rerun")}>
            <RotateCcw className="h-3.5 w-3.5" aria-hidden /> {retry === "rerun" ? "Run it again" : "Try again"}
          </button>
        )}
      </div>
      <div className="col-start-2 min-w-0 text-sm sm:col-start-3">
        {named && (
          <p className="break-words text-[#4a3728]">
            <span className="sci">{named.name}</span>
            {named.chance != null && <span className="tabular-nums"> {pct(named.chance)}</span>}
            {named.note && <span className="text-muted-foreground"> ({named.note})</span>}
          </p>
        )}
        <p className="flex flex-wrap gap-x-3 text-[#5c4a3a]">
          <a href={href} target="_blank" rel="noreferrer" className="inline-flex min-h-6 items-center gap-1 underline">
            {sourceName(obs.source)} {obs.id} <ExternalLink className="h-3 w-3" aria-hidden />
          </a>
          {done?.run && <a href={done.run.url} target="_blank" rel="noreferrer" className="inline-flex min-h-6 items-center underline">Full result</a>}
        </p>
      </div>
    </li>
  );
}

function AdviceLine({ a }: { a: Advice }) {
  const pill = a.level ? PILL[a.level] : null;
  return (
    <>
      {pill ? (
        <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-sm font-bold ${pill.cls}`} data-testid="pill-importance">
          <pill.Icon className="h-3.5 w-3.5" aria-hidden />{a.text}
        </span>
      ) : <p className="text-sm font-medium text-[#4a3728]">{a.text}</p>}
      {a.reasons.length > 0 && <p className="mt-1 text-sm text-[#5c4a3a]">{a.reasons.join(" · ")}</p>}
    </>
  );
}

function Thumb({ url, busy }: { url: string | null; busy: boolean }) {
  const [gone, setGone] = useState(false);
  if (url && !gone) {
    return <img src={url.replace(/\/large\./, "/square.")} alt="" loading="lazy" onError={() => setGone(true)}
                className="h-14 w-14 rounded-md border object-cover" />;
  }
  return (
    <div className="flex h-14 w-14 items-center justify-center rounded-md border bg-muted text-muted-foreground">
      {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <ImageOff className="h-4 w-4" aria-hidden />}
    </div>
  );
}
