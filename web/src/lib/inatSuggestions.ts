/** iNaturalist's suggestions under MycoMap Vision's answer (inat_suggest.py; Steve, 2026-10-25).
 *  The server sends them with Vision's answer, or `pending` while the photos are still with
 *  iNat; the page then asks again until they are back or the wait is over. Never shown
 *  before Vision's answer, never to anyone but the member whose iNat account asked. */

export interface InatLine {
  taxon_id: number;
  name: string;
  rank: string;
  score: number;
  /** "iNaturalist suggests · 82%", as the app says it. */
  label: string;
}

export interface InatNotFungus {
  share: number;
  top?: { taxon_id: number; name: string; rank: string; score: number } | null;
  /** "iNaturalist suggests this may not be a fungus · 92%". */
  label: string;
  /** What iNat says it is instead; null when that isn't known. */
  named?: { name: string; rank: string; score: number | null; label: string } | null;
}

/** A name iNat is confident of that Vision gives too; `keys` are every name meaning it. */
export interface InatGiven { name: string; rank: string; score: number; keys: string[] }

/** One photo's full answer from iNat, as mycomap.org parsed it (the website's dropdown). */
export interface InatFull {
  common_ancestor?: { taxon_id: number; name: string; rank: string } | null;
  results: { taxon_id?: number; name: string; rank?: string; score?: number | null;
             vision_score?: number | null; seen_nearby?: boolean; in_scope?: boolean }[];
}

/** Why a member has no iNat answer when connecting iNaturalist would give them one: not
 *  connected at all, or connected for sign-in only. */
export type InatConnect = "none" | "sign_in_only";

export type InatView =
  | { pending: true; ref: string }
  | { pending?: undefined; connect?: InatConnect; lines: InatLine[]; not_fungus: InatNotFungus | null;
      given?: InatGiven[]; full: InatFull[] | null };

/** How long the page keeps asking, from Vision's answer (the server gives up at 12 s from
 *  the photos' arrival, so this is only a backstop), and how often. */
export const POLL_MS = 1500;
export const GIVE_UP_MS = 15_000;

/** The page's own name for a find, sent with its photos (`inat_ref`), so iNat's lines can
 *  still be asked for when Vision's answer fails or never arrives. */
export function newInatRef(): string {
  const abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => abc[b & 63]).join("");
}

/** What the page asks for, by how Vision's answer stands: nothing while Vision is still
 *  checking; what came with its answer; after a failure or timeout, the find by its own
 *  ref (Steve, 2026-10-25: the lines then show with a Retry). */
export function inatForPage(vision: "checking" | "answered" | "failed", answered: InatView | null | undefined,
                            ref: string | null | undefined):
    { initial: InatView; visionFailed: boolean } | null {
  if (vision === "checking") return null;
  if (vision === "answered") return answered ? { initial: answered, visionFailed: false } : null;
  return ref ? { initial: { pending: true, ref: `site-${ref}` }, visionFailed: true } : null;
}

export type InatState = "none" | "checking" | "connect" | "shown";

export function inatState(view: InatView | null | undefined): InatState {
  if (!view) return "none";
  if (view.pending) return "checking";
  if (view.connect) return "connect";
  return view.lines.length || view.not_fungus || view.full?.length ? "shown" : "none";
}

// --- "Connect iNaturalist for a second opinion" (Steve, 2026-12-15) ---------------------

/** mycomap.org's connect flow with the access asking iNat needs (a signed-out person signs
 *  in there first); it ends on their mycomap.org settings. */
export const INAT_CONNECT_URL =
  "https://mycomap.org/auth/inaturalist/authorize?returnTo=%2Fprofile%3Ftab%3Dsettings";

export const CONNECT_TEXT = "Connect iNaturalist for a second opinion";

/** What the connection does, said before they leave: it is the same full connection
 *  mycomap.org uses to upload and update a member's observations. */
export function connectNote(why: InatConnect): string {
  const does = "also lets MycoMap upload your observations to iNaturalist and keep them up to date.";
  return why === "sign_in_only"
    ? `You're connected for sign-in only. The full connection ${does}`
    : `Connecting ${does}`;
}

type Store = Pick<Storage, "getItem" | "setItem">;
const hintKey = (member: string) => `vision-inat-connect-dismissed:${member}`;

/** Closed with its ×, the note stays gone for that member in this browser. */
export function connectDismissed(store: Store | null, member: string | null | undefined): boolean {
  if (!member) return true;
  try {
    return store?.getItem(hintKey(member)) === "1";
  } catch {
    return false;
  }
}

export function dismissConnect(store: Store | null, member: string | null | undefined): void {
  if (!member) return;
  try {
    store?.setItem(hintKey(member), "1");
  } catch { /* blocked site data: closed for this answer only */ }
}

/** When to ask again: while pending and within the wait; otherwise never. */
export function pollInterval(view: InatView | null | undefined, startedAt: number, now: number): number | false {
  return view?.pending && now - startedAt < GIVE_UP_MS ? POLL_MS : false;
}

/** What the page shows: past the wait a still-pending answer is nothing (dropped quietly). */
export function settledView(view: InatView | null | undefined, startedAt: number, now: number): InatView | null {
  if (!view) return null;
  if (view.pending && now - startedAt >= GIVE_UP_MS) return null;
  return view;
}

export interface InatRow { photo: number; name: string; rank: string; score: string; value: number | null; nearby: string }

/** The dropdown at first: the best 10 rows above 1% (Steve, 2026-10-25: iNat's full answer can
 *  run to 200 rows, mostly orders and families under 1%), the rest behind "Show all". */
export const TOP_ROWS = 10;
export const TOP_ROWS_ABOVE = 1;

/** The dropdown's rows: every photo's suggestions, best first, scores rounded. */
export function fullRows(full: InatFull[] | null | undefined): InatRow[] {
  return (full ?? []).flatMap((f, i) =>
    [...f.results]
      .sort((a, b) => (b.score ?? -1) - (a.score ?? -1))
      .map((r) => ({
        photo: i + 1,
        name: r.name,
        rank: r.rank ?? "",
        score: r.score == null ? "" : `${Math.round(r.score)}%`,
        value: r.score ?? null,
        nearby: r.seen_nearby ? "yes" : "",
      })));
}

/** The rows shown before "Show all": above 1%, best first over every photo, at most 10. */
export function topRows(rows: InatRow[]): InatRow[] {
  return rows
    .filter((r) => r.value != null && r.value > TOP_ROWS_ABOVE)
    .sort((a, b) => (b.value ?? 0) - (a.value ?? 0))
    .slice(0, TOP_ROWS);
}

// --- when iNat has nothing new (Steve, 2026-12-16: "if iNat agrees it should say so") ------

/** As names are compared: case, spacing, quotes and a "cf." / "aff." don't count
 *  (inat_suggest.name_key). */
export function nameKey(name: string): string {
  return name.replace(/["'\u2018\u2019\u201c\u201d]/g, "").trim().split(/\s+/).join(" ").toLowerCase()
    .replace(/^(cf|aff)\.?\s+/, "").replace(/\s(cf|aff)\.?\s/, " ");
}

export type InatQuiet =
  | { kind: "agrees"; rank: "species" | "genus"; score: number; species: string | null }
  | { kind: "also"; name: string; rank: string; score: number }
  | { kind: "unsure" };

/** How iNat stands when it gives no name Vision doesn't: it agrees with the name at the top of
 *  Vision's answer, or with its genus; it is sure of another name on Vision's list; or it isn't
 *  sure of any. Null when there is something to show instead, or an older answer doesn't say. */
export function inatQuiet(view: { lines: unknown[]; not_fungus: unknown; given?: InatGiven[] },
                          headline: { name: string; rank: string } | null): InatQuiet | null {
  if (view.lines.length || view.not_fungus || !view.given) return null;
  const given = view.given;
  if (!given.length) return { kind: "unsure" };
  if (headline && headline.rank !== "family") {
    const top = nameKey(headline.name);
    const same = given.find((g) => g.rank === headline.rank && g.keys.includes(top));
    if (same) return { kind: "agrees", rank: headline.rank as "species" | "genus", score: same.score, species: null };
    const genus = top.split(" ")[0];
    const within = given.find((g) => g.keys.some((k) => k.split(" ")[0] === genus));
    // Another species than the one Vision answers is not agreement: say which.
    if (within && (headline.rank === "genus" || within.rank === "genus")) {
      return { kind: "agrees", rank: "genus", score: within.score, species: within.rank === "genus" ? null : within.name };
    }
  }
  const { name, rank, score } = given[0];
  return { kind: "also", name, rank, score };
}
