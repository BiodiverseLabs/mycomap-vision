// Check a list: many iNaturalist (or Mushroom Observer) observations at once, each in one row
// with its collection recommendation (POST /api/identify/bulk). The page sends them one at a
// time: Vision reads one observation at a time for everyone. Pure helpers; the page is
// pages/CheckList.tsx.
import type { IdentifyResult, RunRef } from "./api";
import { answerFor, type Answer } from "./answer";
import { importanceView, type ContextImportance, type ImportanceView } from "./findContext";
import { chanceWithheld, gateBanner } from "./gate";
import { parseObservationLink, type ObservationRef, type ObservationSource } from "./observationLink";

export const CHECK_LIST_PATH = "/check-list";
/** The most a list may hold: more than this is checked as a second list. */
export const MAX_LIST = 200;

export type Recommendation =
  | { status: "ready"; importance: ContextImportance }
  | { status: "not_fungus" | "no_place" | "no_owner" | "unavailable" };

export interface BulkAnswer {
  observation: {
    source: ObservationSource; id: string; url: string | null; photos: number; photos_used: number;
    excluded_reference: boolean; left_out_photos: number;
    /** Its first photo the page may show (Creative Commons or public domain), or null. */
    photo: string | null;
  };
  result: Pick<IdentifyResult, "ranks" | "likely" | "gate" | "photos" | "other_life" | "confidence_withheld">;
  run?: RunRef | null;
  cached: boolean;
  recommendation: Recommendation;
}

export const refKey = (r: ObservationRef) => `${r.source}:${r.id}`;

/**
 * The observations in a pasted list, in its order, each once: iNaturalist numbers (a bare
 * number here is iNaturalist's) and links to either site, between spaces, commas, semicolons
 * or new lines. `unread` holds what is neither; `over` how many are past MAX_LIST.
 */
export function parseList(text: string): { refs: ObservationRef[]; unread: string[]; repeats: number; over: number } {
  const refs: ObservationRef[] = [];
  const unread: string[] = [];
  const seen = new Set<string>();
  let repeats = 0;
  for (const word of text.replace(/\b(inat|mo)\s*[:#]\s*(?=\d)/gi, "$1:").split(/[\s,;]+/)) {
    if (!word) continue;
    const bare = /^#?(\d{1,12})$/.exec(word);
    const ref = bare
      ? (Number(bare[1]) > 0 ? { source: "inat" as const, id: String(Number(bare[1])) } : null)
      : parseObservationLink(word);
    if (!ref) unread.push(word);
    else if (seen.has(refKey(ref))) repeats += 1;
    else {
      seen.add(refKey(ref));
      refs.push(ref);
    }
  }
  return { refs: refs.slice(0, MAX_LIST), unread, repeats, over: Math.max(0, refs.length - MAX_LIST) };
}

/** The list a link here names (/check-list?observations=123,456), as text for the box. */
export const listFromQuery = (search: string): string =>
  (new URLSearchParams(search).get("observations") ?? "").split(/[\s,;]+/).filter(Boolean).join("\n");

/** The page's address with its list, so reloading or sharing it opens the same one. */
export const listPath = (refs: ObservationRef[]): string =>
  `${CHECK_LIST_PATH}?observations=${refs.map((r) => (r.source === "inat" ? r.id : refKey(r))).join(",")}`;

export type Row =
  | { state: "waiting" }
  | { state: "checking" }
  | { state: "done"; answer: BulkAnswer }
  | { state: "failed"; message: string };

/** What a row says about collecting: a level, or in words why there is none. */
export interface Advice {
  level: "high" | "medium" | "low" | null;
  text: string;
  reasons: string[];
  /** Worth asking again: "again" (the kept answer will do) or "rerun" (a fresh run). */
  retry: "again" | "rerun" | null;
}

const none = (text: string, retry: Advice["retry"] = null): Advice => ({ level: null, text, reasons: [], retry });

export function adviceFor(a: BulkAnswer): Advice {
  if (a.observation.excluded_reference) return none("Already DNA-validated: one of Vision's reference records");
  const r = a.recommendation;
  if (r.status === "not_fungus") return none("Doesn't look like a fungus");
  if (r.status === "no_place") {
    return none(a.observation.left_out_photos > 0
      ? "Its photos are already on a DNA-validated record"
      : "No recommendation: the observation shows no place");
  }
  if (r.status === "no_owner") return none("No recommendation with this saved answer", "rerun");
  const v: ImportanceView | null = r.status === "ready" ? importanceView(r.importance) : null;
  if (!v) return none("The recommendation couldn't be made just now", "again");
  if (!v.pill) return { level: null, text: v.heading, reasons: v.reasons, retry: null };
  return { level: v.pill.level, text: v.pill.label, reasons: v.reasons, retry: null };
}

/** Vision's answer in a row, by the Identify page's own rule (lib/answer.ts). */
export function nameFor(a: BulkAnswer): { name: string; chance: number | null; note: string | null } | null {
  const banner = gateBanner(a.result);
  const answer: Answer | null = answerFor(a.result, {
    notFungus: banner?.verdict === "not_fungus", withheld: chanceWithheld(a.result),
  });
  if (!answer) return null;
  if (answer.headline) {
    return { name: answer.headline.name, chance: answer.headline.confidence,
             note: answer.lookAlike ? "closest look-alike" : null };
  }
  const maybe = answer.inPlay?.names[0];
  return maybe ? { name: maybe.name, chance: maybe.confidence, note: "not settled" } : null;
}

export interface Counts { high: number; medium: number; low: number; none: number; failed: number; left: number }

export function countRows(rows: Row[]): Counts {
  const c: Counts = { high: 0, medium: 0, low: 0, none: 0, failed: 0, left: 0 };
  for (const r of rows) {
    if (r.state === "failed") c.failed += 1;
    else if (r.state === "done") c[adviceFor(r.answer).level ?? "none"] += 1;
    else c.left += 1;
  }
  return c;
}

export class SignedOut extends Error {}

/**
 * One observation's check. Waits and asks again while Vision is busy or this person's hourly
 * limit is reached (429 and 503, for as long as they say), and when the connection drops, a
 * few times. Throws SignedOut on a 401, and an Error worded for the row on anything else.
 */
export async function checkOne(
  ref: ObservationRef, rerun: boolean, signal: AbortSignal,
  onWait: (seconds: number, limit: boolean) => void = () => {},
  send: typeof fetch = (...a) => fetch(...a),
  sleep: (ms: number, signal: AbortSignal) => Promise<void> = pause,
): Promise<BulkAnswer> {
  let drops = 0;
  for (;;) {
    let res: Response | null = null;
    try {
      res = await send("/api/identify/bulk", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal,
        body: JSON.stringify({ source: ref.source, id: ref.id, ...(rerun ? { rerun: true } : {}) }),
      });
    } catch (e) {
      if (signal.aborted) throw e;
    }
    if (res?.ok) return res.json();
    const after = res?.headers.get("Retry-After");
    if (res?.status === 401) throw new SignedOut();
    if (res && !((res.status === 503 || res.status === 429) && after)) {
      let detail = "";
      try { detail = String((await res.json()).detail ?? ""); } catch { /* not JSON */ }
      throw new Error(detail || `Vision answered ${res.status}`);
    }
    if (res?.status !== 429 && ++drops > 8) throw new Error(res ? "Vision is busy" : "The connection dropped");
    const seconds = Math.max(2, Number(after) || 5);
    onWait(seconds, res?.status === 429);
    await sleep(seconds * 1000, signal);
  }
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const stop = () => { clearTimeout(t); reject(signal.reason); };
    const t = setTimeout(() => { signal.removeEventListener("abort", stop); resolve(); }, ms);
    signal.addEventListener("abort", stop, { once: true });
  });
}
