/**
 * The context panel under a run's answer (Steve, 2026-11-29, layout B): which number
 * DNA-validated MycoMap record the find would be for its top species and the runner-up, as
 * mycomap.org's find page shows them, and mycomap.org's collection recommendation (shown to
 * everyone who can see the run) (GET /api/runs/{id}/context, find_context.py). Pure helpers; the panel is
 * components/ContextPanel.tsx.
 */

export type Level = "county" | "state" | "country" | "continent";
export const LEVELS: Level[] = ["county", "state", "country", "continent"];

export interface RecordNumber { name: string; rank: number }

export interface ContextRecord {
  taxon: string;
  county: RecordNumber | null;
  state: RecordNumber | null;
  country: RecordNumber | null;
  continent: RecordNumber | null;
}

export interface ContextReason { code: string; text: string; points: number }

export interface ContextImportance {
  status: string;
  level: "high" | "medium" | "low" | null;
  basis?: string;
  reasons: ContextReason[];
  rulesVersion?: string;
}

export interface FindContextView {
  records: ContextRecord[];
  importance: ContextImportance | null;
}

/** 1st, 2nd, 3rd, 4th … 11th, 12th, 13th … 21st, 22nd. */
export function ordinal(n: number): string {
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`;
  const end = ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${end}`;
}

/** The find page's chip colours: a first anywhere in gold, otherwise one colour per level. */
export type Tone = "first" | Level;

export interface Chip { level: Level; text: string; tone: Tone }

/** One record's chips, county first; `short` drops "record" for the runner-up's line. */
export function recordChips(rec: ContextRecord | null | undefined, short = false): Chip[] {
  if (!rec) return [];
  const out: Chip[] = [];
  for (const level of LEVELS) {
    const n = rec[level];
    if (!n || !(n.rank >= 1) || !n.name) continue;
    out.push({ level, tone: n.rank === 1 ? "first" : level,
               text: `${ordinal(n.rank)} ${short ? "for" : "record for"} ${n.name}` });
  }
  return out;
}

export const TONE_CLASS: Record<Tone, string> = {
  first: "border-amber-500 bg-amber-100 text-amber-800 font-semibold",
  county: "border-amber-300 bg-amber-50 text-amber-800",
  state: "border-blue-300 bg-blue-50 text-blue-700",
  country: "border-green-300 bg-green-50 text-green-700",
  continent: "border-[#e7b4a0] bg-pink-50 text-orange-800",
};

export interface ImportanceView {
  /** null while more photos are needed: no level is given. */
  pill: { label: string; level: "high" | "medium" | "low" } | null;
  heading: string;
  reasons: string[];
  /** The free-sequencing link, for High and Medium. */
  sequencing: boolean;
}

/** A Low can come with no reasons: no rule scored, so the panel says that instead of showing
 *  a bare rating. Short of a confident species, it says what Low does not mean, as the
 *  mobile app's card does. */
export function nothingStandsOut(basis: string | undefined): string {
  return basis === "species"
    ? "Nothing about this species or place makes it a priority to collect."
    : "Nothing stands out about the place. That does not mean it is not worth collecting.";
}

const LABEL = { high: "High", medium: "Medium", low: "Low" } as const;
export const SHOWN_REASONS = 3;

/** The recommendation as the panel words it (the mobile app's card: "Worth
 *  collecting?" / "Probably not needed"); null when there is none to show. */
export function importanceView(imp: ContextImportance | null | undefined): ImportanceView | null {
  if (!imp) return null;
  const texts = (imp.reasons ?? []).map((r) => r.text).filter((t) => typeof t === "string" && t.trim());
  if (imp.status === "needs_photos") {
    return { pill: null, heading: "Add more photos for a recommendation",
             reasons: texts.slice(0, 1), sequencing: false };
  }
  if (!imp.level || !(imp.level in LABEL)) return null;
  return {
    pill: { label: LABEL[imp.level], level: imp.level },
    heading: imp.level === "low" ? "Probably not needed" : "Worth collecting?",
    reasons: texts.length === 0 && imp.level === "low" ? [nothingStandsOut(imp.basis)] : texts.slice(0, SHOWN_REASONS),
    sequencing: imp.level !== "low",
  };
}

/** The panel's parts: the top species' record and the runner-up's (by the order Vision sent
 *  them), or null when there is nothing at all to show. */
export function panelParts(view: FindContextView | null | undefined, topName: string | null) {
  if (!view) return null;
  const withChips = view.records.filter((r) => recordChips(r).length > 0);
  const top = withChips.find((r) => r.taxon === topName) ?? null;
  const runnerUp = withChips.find((r) => r.taxon !== topName) ?? null;
  const importance = importanceView(view.importance);
  if (!top && !runnerUp && !importance) return null;
  return { top, runnerUp, importance };
}
