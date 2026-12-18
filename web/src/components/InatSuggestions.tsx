import { createContext, useContext, useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Check, ChevronRight, ExternalLink, Loader2, X } from "lucide-react";
import { api, inatApi, type OtherLife } from "@/lib/api";
import { lifeInat } from "@/lib/otherLife";
import { LifeInatSection } from "@/components/OtherLife";
import { CONNECT_TEXT, connectDismissed, connectNote, dismissConnect, fullRows, GIVE_UP_MS, INAT_CONNECT_URL, inatQuiet, inatState,
         pollInterval, settledView, topRows, type InatConnect, type InatQuiet, type InatView } from "@/lib/inatSuggestions";

/** The name at the top of Vision's answer, which iNaturalist agrees with or not. */
export const VisionHeadline = createContext<{ name: string; rank: string } | null>(null);

/** The general names of life given for a find with no fungus (otherLife.ts): iNaturalist is
 *  compared with them instead. */
export const LifeAnswer = createContext<OtherLife | null>(null);

const italic = (rank: string) => (rank === "species" || rank === "genus" ? "sci" : "");

/** The viewer's localStorage; reading `window.localStorage` itself can throw (blocked site data). */
function browserStorage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

/** iNaturalist's suggestions, right under MycoMap Vision's answer, in its card (Steve,
 *  2026-12-15): names Vision doesn't give, what iNat says it is when it may not be a fungus,
 *  and otherwise one quiet line, with no heading, that it agrees or isn't sure (2026-12-16);
 *  for a member whose iNat isn't connected, how to connect it. `initial` came with Vision's answer; with
 *  `visionFailed` there was none, so nothing shows until the server says how it stands
 *  (off, or no iNat account: nothing at all). */
export function InatSuggestions({ initial, visionFailed = false }: {
  initial: InatView | null | undefined; visionFailed?: boolean;
}) {
  const ref = initial?.pending ? initial.ref : null;
  const [startedAt] = useState(() => Date.now());
  // Re-renders once at the end of the wait, so a still-pending check disappears.
  const [, setWaited] = useState(false);
  useEffect(() => {
    if (ref == null) return;
    const t = setTimeout(() => setWaited(true), GIVE_UP_MS + 50);
    return () => clearTimeout(t);
  }, [ref]);
  const asked = useQuery({
    queryKey: ["inat-suggestions", ref, visionFailed],
    queryFn: () => inatApi.now(ref!, visionFailed),
    enabled: ref != null,
    retry: false,
    refetchInterval: (q) => pollInterval(q.state.data?.inat ?? initial, startedAt, Date.now()),
  });
  // A failed check shows nothing; a pending one past the wait shows nothing.
  const latest = ref == null ? initial : asked.isError ? null : asked.data ? asked.data.inat
    : visionFailed ? null : initial;
  const view = settledView(latest, startedAt, Date.now());
  const state = inatState(view);
  if (state === "none" || !view) return null;
  if (view.pending) {
    return (
      <p className={`${STRIP} flex items-center gap-2 text-sm text-muted-foreground`} data-testid="text-inat-checking">
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Checking iNaturalist…
      </p>
    );
  }
  if (view.connect) return <ConnectInat why={view.connect} />;
  return <InatSecondOpinion view={view} />;
}

/** A strip of Vision's card, between its answer and what follows. */
const STRIP = "border-b border-[#A87146]/10 px-4 py-4 sm:px-6";

export function InatSecondOpinion({ view }: { view: Extract<InatView, { lines: unknown }> }) {
  const life = useContext(LifeAnswer);
  const quiet = inatQuiet(view, useContext(VisionHeadline));
  if (life) {
    const i = lifeInat(view, life);
    return i ? <LifeInatSection i={i} /> : null;
  }
  const named = view.not_fungus?.named;
  if (!view.not_fungus && view.lines.length === 0) {
    return (
      <section className={`${STRIP} space-y-2`} data-testid="section-inat-suggestions">
        {quiet && <QuietLine q={quiet} />}
        {view.full && view.full.length > 0 && <FullResponse view={view} />}
      </section>
    );
  }
  return (
    <section className={`${STRIP} space-y-3`} data-testid="section-inat-suggestions">
      <h3 className="text-sm font-semibold text-[#4a3728]">Second opinion from iNaturalist</h3>
      {view.not_fungus && (
        <div className="text-sm">
          {named && (
            <p className="flex flex-wrap items-baseline gap-x-2" data-testid="row-inat-not-fungus">
              <span className={`font-medium text-[#4a3728] ${italic(named.rank)}`}>{named.name}</span>
              <span className="text-muted-foreground">{named.label}</span>
            </p>
          )}
          <p className={`text-[#8a4b1f] ${named ? "" : "font-medium"}`} data-testid="text-inat-not-fungus">
            {named ? "May not be a fungus" : view.not_fungus.label}
          </p>
        </div>
      )}
      {view.lines.length > 0 && (
        <ul className="space-y-1.5">
          {view.lines.map((l) => (
            <li key={l.taxon_id} className="flex flex-wrap items-baseline gap-x-2 text-sm"
                data-testid="row-inat-suggestion">
              <span className={`font-medium text-[#4a3728] ${italic(l.rank)}`}>{l.name}</span>
              <span className="text-muted-foreground">{l.label}</span>
            </li>
          ))}
        </ul>
      )}
      {view.full && view.full.length > 0 && <FullResponse view={view} />}
    </section>
  );
}

/** iNaturalist has no name to add: that it agrees, or isn't sure, in one line. */
function QuietLine({ q }: { q: InatQuiet }) {
  const score = q.kind === "unsure" ? "" : ` · ${Math.round(q.score)}%`;
  return (
    <p className="flex items-baseline gap-1.5 text-sm text-[#5c4a3a]" data-testid="text-inat-quiet">
      {q.kind === "agrees" && <Check className="h-3.5 w-3.5 shrink-0 self-center text-[#4f7a43]" aria-hidden />}
      {q.kind === "unsure" ? <span>iNaturalist isn't sure of a fungus name</span>
        : q.kind === "also"
          ? <span>iNaturalist suggests <span className={italic(q.rank)}>{q.name}</span>{score}, also on MycoMap Vision's list</span>
          : (
            <span>
              iNaturalist agrees{q.rank === "genus" && " on the genus"}
              {q.species && <> and suggests <span className="sci">{q.species}</span></>}{score}
            </span>
          )}
    </p>
  );
}

/** For a member whose iNaturalist isn't connected (or for sign-in only): how to get the
 *  second opinion, until they close it. */
function ConnectInat({ why }: { why: InatConnect }) {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, retry: false });
  const member = me.data?.user?.id;
  const [closed, setClosed] = useState(false);
  if (closed || connectDismissed(browserStorage(), member)) return null;
  return <ConnectNote why={why} onClose={() => { dismissConnect(browserStorage(), member); setClosed(true); }} />;
}

export function ConnectNote({ why, onClose }: { why: InatConnect; onClose: () => void }) {
  return (
    <div className={`${STRIP} flex items-start justify-between gap-3`} data-testid="note-inat-connect">
      <div className="min-w-0 space-y-0.5">
        <a href={INAT_CONNECT_URL} target="_blank" rel="noreferrer" data-testid="link-inat-connect"
           className="inline-flex items-center gap-1.5 text-sm font-medium text-[#4f7a43] underline underline-offset-2">
          {CONNECT_TEXT} <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden />
        </a>
        <p className="text-xs text-muted-foreground">{connectNote(why)}</p>
      </div>
      <button type="button" onClick={onClose} aria-label="Hide this note" title="Hide this note"
              className="-mr-1 shrink-0 rounded p-1.5 text-muted-foreground hover:bg-muted"
              data-testid="button-inat-connect-close">
        <X className="h-4 w-4" aria-hidden />
      </button>
    </div>
  );
}

function FullResponse({ view }: { view: Extract<InatView, { lines: unknown }> }) {
  const [open, setOpen] = useState(false);
  const [all, setAll] = useState(false);
  const every = fullRows(view.full);
  const top = topRows(every);
  const rows = all ? every : top;
  const photos = new Set(every.map((r) => r.photo)).size;
  return (
    <div>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
              className="flex w-full items-center justify-between rounded-md border border-[#A87146]/20 px-3 py-2 text-sm text-[#5c4a3a] hover:bg-[#faf9f7]"
              data-testid="button-inat-full">
        <span>Full iNaturalist response</span>
        <ChevronRight className={`h-4 w-4 transition-transform ${open ? "rotate-90" : ""}`} aria-hidden />
      </button>
      {open && (
        <div className="mt-2 overflow-x-auto" data-testid="table-inat-full">
          <table className="w-full text-left text-xs">
            <thead className="text-muted-foreground">
              <tr>
                {photos > 1 && <th className="py-1 pr-3 font-normal">Photo</th>}
                <th className="py-1 pr-3 font-normal">Name</th>
                <th className="py-1 pr-3 font-normal">Rank</th>
                <th className="py-1 pr-3 font-normal">Score</th>
                <th className="py-1 font-normal">Seen nearby</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={`${r.photo}-${i}`} className="border-t border-[#A87146]/10">
                  {photos > 1 && <td className="py-1 pr-3">{r.photo}</td>}
                  <td className={`py-1 pr-3 ${italic(r.rank)}`}>{r.name}</td>
                  <td className="py-1 pr-3">{r.rank}</td>
                  <td className="py-1 pr-3">{r.score}</td>
                  <td className="py-1">{r.nearby}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {every.length > top.length && (
            <button type="button" onClick={() => setAll(!all)}
                    className="mt-2 text-xs underline decoration-dotted underline-offset-2 hover:text-myco-green"
                    data-testid="button-inat-full-all">
              {all ? "Show the top rows only" : `Show all ${every.length}`}
            </button>
          )}
          <p className="mt-2 text-xs text-muted-foreground">
            iNaturalist's computer vision, asked with your linked iNaturalist account. Not used by MycoMap Vision.
          </p>
        </div>
      )}
    </div>
  );
}
