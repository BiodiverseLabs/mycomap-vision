// Human Feedback (/feedback): the review queue of places where Vision and the reference data
// disagree. Photos are for any signed-in mycomap.org account, Taxonomy for Contributors and up
// (feedbackReadOnly.ts). The page's rules live
// here as plain functions so they can be tested (feedback.test.ts).
//
// Fairness: model-flagged queues are mixed with a sample of finds Vision answered right, and
// those items must look exactly like the others until they are decided. Nothing here shows
// which items they are.

import type { AlreadyDone, BlastLink, WritingList, WritingNow, FeedbackApplies, FeedbackDecisionBody, FeedbackItem, FeedbackItemDetail, FeedbackOption,
              FeedbackSummary, LiveSequence, Me, NameContextEntry, NameRole, OrgChip, OrgRequest, OrgStep,
              RefreshedRecord, Revealed, RevealedAnswer } from "./api";
import { ApiError } from "./api";
import { publicModelName } from "./publicNames";

export const FEEDBACK_PATH = "/feedback";
export const FEEDBACK_NAV = { href: FEEDBACK_PATH, label: "Human Feedback" };
export const PAGE_SIZE = 25;

/** The menu shows Human Feedback to everyone (Steve, 2026-10-22): reviewers review there, anyone
 *  else browses it read-only (the server decides which: /api/feedback/me). */
export const showsFeedbackNav = (me: Me | null | undefined): boolean => !!me;

/** What /api/feedback/me's refusal means for the page. */
export function feedbackAccess(error: unknown): "signin" | "forbidden" | "error" | null {
  if (!error) return null;
  if (error instanceof ApiError && error.status === 401) return "signin";
  if (error instanceof ApiError && error.status === 403) return "forbidden";
  return "error";
}

/** Where each decision takes effect, in the reviewer's words. */
export const APPLIES_WORDS: Record<FeedbackApplies, string> = {
  org: "on mycomap.org",
  vision: "in Vision",
  note: "note only",
};

export const appliesWords = (a: string): string =>
  (APPLIES_WORDS as Record<string, string>)[a] ?? a;

/** A sequence's BLAST link, exactly as the server chose it for this viewer: the admin results
 *  form for staff, the public job page for everyone else, nothing when there is none. The
 *  admin address is never built here. */
export function blastAnchor(seq: Pick<LiveSequence, "blast_link"> | { blast_link?: BlastLink | null }):
    { href: string; label: string; target: "_blank"; rel: "noopener" } | null {
  const link = seq.blast_link;
  if (!link || !link.href) return null;
  return {
    href: link.href,
    label: link.kind === "admin" ? "BLAST results (admin)" : "BLAST results",
    target: "_blank",
    rel: "noopener",
  };
}

/** "123" → "iNat 123"; "mo:45" → "MO 45". */
export function recordLabel(key: string): string {
  return key.startsWith("mo:") ? `MO ${key.slice(3)}` : `iNat ${key}`;
}

/** The badges on an item's row. Only what every item of its kind shares. */
export function itemBadges(item: Pick<FeedbackItem, "model_flagged">): string[] {
  return item.model_flagged ? ["model-flagged"] : [];
}

/** The rule that picked the item, as reviewers see it. While a model-flagged item is open the
 *  rule is held back for all of them alike (so none stands out); once decided it is shown,
 *  worded for reviewers. */
export function shownRule(item: Pick<FeedbackItem, "rule" | "status" | "model_flagged">): string | null {
  if (item.status === "open" && item.model_flagged) return null;
  const r = (item.rule ?? "")
    .replace(/\bblind\s+sample\b/gi, "check sample")
    .replace(/\bblind\b\s*/gi, "")
    .replace(/\s*\(\s*seed[^)]*\)/gi, "")
    .trim();
  return r || null;
}

const HIDDEN_KEY = /blind|seed|hidden/i;

const humanKey = (k: string) => {
  const s = k.replace(/_/g, " ").replace(/\bv1\b/g, "v1").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
};

const asText = (v: unknown): string => {
  if (v == null) return "";
  if (typeof v === "string") return v.trim();
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v);
};

/** The item's facts as a small key/value list: the label now and the proposal, then the
 *  evidence, leaving out empty values and anything kept for the analysis. */
export function evidenceRows(item: Pick<FeedbackItem, "current" | "proposed" | "evidence">): [string, string][] {
  const rows: [string, string][] = [];
  if (asText(item.current)) rows.push(["Current", asText(item.current)]);
  if (asText(item.proposed)) rows.push(["Proposed", asText(item.proposed)]);
  for (const [k, v] of Object.entries(item.evidence ?? {})) {
    if (HIDDEN_KEY.test(k)) continue;
    const t = asText(v);
    if (t) rows.push([humanKey(k), t]);
  }
  return rows;
}

/** "a, b ,, c" → ["a", "b", "c"], each once. */
export function parsePhotoKeys(s: string): string[] {
  const out: string[] = [];
  for (const k of s.split(/[,\s]+/)) {
    const t = k.trim();
    if (t && !out.includes(t)) out.push(t);
  }
  return out;
}

/** Whether an option asks for photo keys (the photos to leave out of Vision). */
export const takesPhotoKeys = (option: Pick<FeedbackOption, "code">) =>
  option.code === "exclude_photos";

/** The value box's starting text: the item's proposal, for an option that needs a value or
 *  opens a Name Update (whose new name is shown, editable, before saving: proposed names come
 *  from source verbatim, typos included). */
export const prefillValue = (option: Pick<FeedbackOption, "needs_value" | "name_update">,
                             item: Pick<FeedbackItem, "proposed">): string =>
  option.needs_value || option.name_update ? (item.proposed ?? "").trim() : "";

/** Whether the decision form shows the value box, and what it is called. */
export function valueBox(option: Pick<FeedbackOption, "needs_value" | "name_update">):
    { label: string; required: boolean } | null {
  if (option.name_update) return { label: "New name", required: option.needs_value };
  return option.needs_value ? { label: "Value", required: true } : null;
}

/** The POST body for a decision, or what is missing. */
export function decisionBody(option: FeedbackOption,
                             input: { value?: string; note?: string; photoKeys?: string }):
    { body: FeedbackDecisionBody } | { error: string } {
  const value = (input.value ?? "").trim();
  if (option.needs_value && !value) return { error: "Enter the value this decision needs." };
  const body: FeedbackDecisionBody = { decision: option.code };
  if (option.needs_value || (option.name_update && value)) body.value = value;
  const note = (input.note ?? "").trim();
  if (note) body.note = note;
  if (takesPhotoKeys(option)) {
    const keys = parsePhotoKeys(input.photoKeys ?? "");
    if (!keys.length) return { error: "List the photos to leave out." };
    body.photo_keys = keys;
  }
  return { body };
}

/** An option's label by its code (the code itself for one no longer offered). */
export const decisionLabel = (code: string, options: FeedbackOption[] | undefined) =>
  options?.find((o) => o.code === code)?.label ?? code;

export type Verdict = { tone: "disagrees" | "agrees" | "unknown"; text: string };

/** What a refresh found for one record: still disagrees, now agrees, or Vision couldn't check. */
export function refreshVerdict(r: Pick<RefreshedRecord, "still_disagrees" | "vision">): Verdict {
  if (r.vision && r.vision.available === false) {
    return { tone: "unknown",
             text: `Vision can't re-check this record${r.vision.reason ? ` (${r.vision.reason})` : ""}` };
  }
  return storedVerdict(r.still_disagrees);
}

/** The model a re-ask answered with ("backbone/method" from the server), by its public name;
 *  null when the server didn't say. Every answer says which model gave it. */
export function reaskModel(vision: { model?: string } | null | undefined): string | null {
  const backbone = vision?.model?.split("/")[0];
  return backbone ? publicModelName(backbone) : null;
}

/** The same for a refresh kept in the item's history (still_disagrees as 1 / 0 / null). */
export function storedVerdict(still: boolean | number | null | undefined): Verdict {
  if (still == null) return { tone: "unknown", text: "Vision can't re-check this record" };
  return still ? { tone: "disagrees", text: "Still disagrees" } : { tone: "agrees", text: "Now agrees" };
}

/** Epoch seconds (or an ISO string) as "2026-10-18 14:05 UTC". */
export function whenText(at: number | string | null | undefined): string {
  if (at == null || at === "") return "";
  const d = typeof at === "number" ? new Date(at * 1000) : new Date(at);
  if (Number.isNaN(d.getTime())) return String(at);
  return `${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

/** "26–50 of 312" for a page of the list. */
export function pageText(offset: number, shown: number, total: number): string {
  if (!total || !shown) return `0 of ${total}`;
  return `${offset + 1}–${offset + shown} of ${total.toLocaleString("en-US")}`;
}

/** Truthy flags from the server come as booleans or 0/1. */
export const yes = (v: unknown) => v === true || v === 1 || v === "1";

// --- a whole-name decision's Name Update on mycomap.org (feedback_org.py) ---------------------

const CHIP: Record<OrgChip["tone"], string> = {
  good: "bg-myco-green/10 text-myco-green",
  bad: "border border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-200",
  busy: "border border-sky-300 bg-sky-50 text-sky-800 dark:border-sky-700 dark:bg-sky-950 dark:text-sky-200",
  quiet: "border border-[#A87146]/30 text-muted-foreground dark:border-border",
};

/** The row chip's classes, by the tone the server gave it. */
export const orgChipClass = (tone: OrgChip["tone"]) => CHIP[tone] ?? CHIP.quiet;

/** A step's mark and text classes: done and current filled, stopped hollow and amber. */
export function stepLook(state: OrgStep["state"]): { mark: string; markClass: string; textClass: string } {
  switch (state) {
    case "done": return { mark: "●", markClass: "text-myco-green", textClass: "" };
    case "current": return { mark: "●", markClass: "text-sky-600", textClass: "font-medium" };
    case "stopped": return { mark: "○", markClass: "text-amber-700 dark:text-amber-300", textClass: "font-medium" };
    default: return { mark: "○", markClass: "text-muted-foreground", textClass: "text-muted-foreground" };
  }
}

/** A step's words: "Sent" gains the time it was sent (UTC, like History). */
export function stepText(step: OrgStep, org: Pick<OrgRequest, "sent_at">): string {
  if (step.step === "sent" && step.label === "Sent" && org.sent_at) {
    const d = new Date(org.sent_at * 1000);
    return `Sent ${d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" })} UTC`;
  }
  return step.label;
}

/** The ?item= of a link back from mycomap.org's Name Update, or null. */
export function linkedItem(search: string): number | null {
  const raw = new URLSearchParams(search).get("item");
  const n = raw && /^\d{1,9}$/.test(raw) ? Number(raw) : NaN;
  return Number.isInteger(n) && n > 0 ? n : null;
}

/** The History line's words for a decision with a Name Update, e.g.
 *  ", Name Update request 7: waiting for a person". */
export function historyOrgText(org: Pick<OrgRequest, "request_id" | "chip"> | null | undefined): string {
  if (!org) return "";
  const what = org.chip.text.replace(/^on mycomap\.org: /, "").replace(/ (on|from|by|to) mycomap\.org/, "");
  return org.request_id ? `, Name Update request ${org.request_id}: ${what}` : `, ${what}`;
}

// --- the page's two sections ------------------------------------------------------------------

/** The page's sections, in order (Steve, 2026-10-18): mechanical fixes a rule found, what each
 *  photo shows (Steve, 2026-10-21), then whether a record's label is right. The photo queues
 *  have a tab of their own (FEEDBACK_TABS), so the cleanup intro names only what is left. */
export const SECTIONS: { code: string; title: string; intro: string }[] = [
  { code: "cleanup", title: "Data cleanup",
    intro: "Fix what a rule found: one name written several ways, retired or inactive names, a "
      + "species and its own varieties, one find posted twice or placed in two places." },
  { code: "views", title: "Photo views",
    intro: "Say what each photo shows (cap top, gills, stem and base, in situ, …): confirm or "
      + "correct the suggested tags." },
  { code: "validation", title: "Data validation",
    intro: "Is the record's label right? Look at the photos, its DNA and BLAST results, and decide "
      + "as a curator. Some queues are reviewed blind: Vision's answer stays hidden unless you "
      + "choose to see it." },
];

/** Queues in a section this page does not know yet, kept rather than dropped. */
export const OTHER_SECTION = { code: "other", title: "Other", intro: "" };

export interface SectionGroup<T> {
  code: string;
  title: string;
  intro: string;
  /** Open items across the section's queues. */
  open: number;
  types: T[];
}

/** The stat cards grouped by their `section`: the known sections in order, each queue in the
 *  order the summary lists it, a section with no queues left out, and queues of an unknown
 *  (or missing) section last under "Other". */
export function groupBySection<T extends Pick<FeedbackSummary, "type" | "open"> & { section?: string | null }>(
    summary: T[]): SectionGroup<T>[] {
  const known = new Set(SECTIONS.map((s) => s.code));
  const groups = [...SECTIONS, OTHER_SECTION].map((s) => ({
    ...s,
    types: summary.filter((t) => (s === OTHER_SECTION ? !known.has(t.section ?? "") : t.section === s.code)),
  }));
  return groups
    .filter((g) => g.types.length > 0)
    .map((g) => ({ ...g, open: g.types.reduce((n, t) => n + (t.open || 0), 0) }));
}

// --- the page's two main tabs (Steve, 2026-11-20) ---------------------------------------------
// The page is opening up to more people, and "Data cleanup" mixed photo work with name work.
// Photos comes first and is where the page opens; Taxonomy holds names, duplicates and label
// validation. Which tab a queue is on is decided here, so a queue the page doesn't know yet
// lands on Taxonomy (under its section, or "Other") rather than disappearing.

export type FeedbackTab = "photos" | "taxonomy" | "parts";

/** The photo queues, in the order the Photos tab shows them. */
export const PHOTO_TAB_TYPES = ["non_specimen_photo", "recovered_label", "photo_view"] as const;

export const FEEDBACK_TABS: { code: FeedbackTab; label: string; intro: string }[] = [
  { code: "photos", label: "Photos",
    intro: "Check the photos Vision learns from. Pick one of the reviews below to start." },
  { code: "taxonomy", label: "Taxonomy",
    intro: "Check the names on the records: names to tidy, duplicate finds, and whether a "
      + "record's label is right. Pick a queue below to start." },
  // Color the parts (Steve, 2026-12-19; docs/color-the-parts.md): staff only for now, where the
  // server turns it on (/api/feedback/me's color_parts).
  { code: "parts", label: "Color the parts",
    intro: "Show Vision where the cap, gills, stem and other parts are, so it learns to look at "
      + "the right places. Pick a part, click it in the photo, fit it with Fill \u2212 / +, then Done." },
];

export const DEFAULT_TAB: FeedbackTab = "photos";

/** The tabs this viewer has: Taxonomy only for Contributors and up (/api/feedback/me's
 *  taxonomy; a server that does not say keeps both); Color the parts only when the server says
 *  color_parts (staff, where it is turned on). */
export function tabsFor(me: { taxonomy?: boolean; color_parts?: boolean } | undefined): FeedbackTab[] {
  return FEEDBACK_TABS.map((t) => t.code).filter((c) =>
    c === "parts" ? me?.color_parts === true : c !== "taxonomy" || me?.taxonomy !== false);
}

/** Which tab a queue is on. */
export const tabOf = (type: string): FeedbackTab =>
  (PHOTO_TAB_TYPES as readonly string[]).includes(type) ? "photos" : "taxonomy";

/** A ?tab= link's tab, or null. */
export function tabParam(search: string): FeedbackTab | null {
  const v = new URLSearchParams(search).get("tab");
  return v === "photos" || v === "taxonomy" || v === "parts" ? v : null;
}

/** The tab the page shows: the one the viewer picked here, else a ?tab= link, else the tab of the
 *  queue a ?queue= or ?item= link opens, else Photos. A remembered queue never moves the page off
 *  Photos: the page always opens on Photos unless a link says otherwise. */
export function openTab(o: { picked: FeedbackTab | null; param: FeedbackTab | null;
                             linkQueue: string | null; tabs?: FeedbackTab[] }): FeedbackTab {
  const tab = o.picked ?? o.param ?? (o.linkQueue ? tabOf(o.linkQueue) : DEFAULT_TAB);
  return !o.tabs || o.tabs.includes(tab) ? tab : DEFAULT_TAB;   // a tab they don't have: Photos
}

/** One line on each photo card saying what the review asks for, in plain words. */
export const QUEUE_BLURBS: Record<string, string> = {
  non_specimen_photo: "Micrographs, field slips, habitat shots and the like: leave them out of "
    + "Vision or keep them.",
  recovered_label: "Field-slip photos of fresh specimens: crop the specimen away from the slip, "
    + "or reject the crop.",
  photo_view: "Tag what each photo shows: cap top, gills, stem and base, in place, and so on.",
};

/** The basic steps at the top of each photo review (Steve, 2026-11-20), for people new to it.
 *  Field slips (Steve, 2026-11-20): a slip with a DRIED specimen is "Dried specimen"; a slip with
 *  a FRESH specimen is "Field slip", and only those go on to Recovered labels, where the
 *  specimen is cropped away from the slip. */
/** A review's closing note: one line, or a heading over a list of rules. */
export type ReviewNote = string | { title: string; rules: string[] };

export const REVIEW_STEPS: Record<string, { lead: string; steps: string[]; note?: ReviewNote }> = {
  non_specimen_photo: {
    lead: "Vision should learn only from photos of the specimen itself. Each card is one "
      + "observation; photos a rule or the tagger flagged are marked with a suggested reason.",
    steps: [
      "Keep a photo that shows the specimen.",
      "Exclude a photo that doesn't (a micrograph, habitat scene, spore print, chemical test, "
        + "drawing…) and pick why. A photo of more than one species is Multiple species; a "
        + "culture in a dish or bare mycelium is Culture or mycelium; a photo with nothing to "
        + "learn from (too far off, an empty frame) is Uninformative.",
      "Save the record (S), or turn on Auto-save. Press ? for the keyboard keys.",
      "To check past decisions: open Decided and sort by Strongest disagreement first. The "
        + "top photos are the ones a fair re-score disagrees with most (the tile shows \"audit\" "
        + "and the score). Change any that are wrong, and stop when the top ones look right. "
        + "Outcome: High score, not in this tab lists photos decided elsewhere that score high here.",
    ],
    // Steve, 2026-11-21, reviewing the Labels category: the three ways out of Field slip.
    note: {
      title: "Field slips and labels:",
      rules: [
        "The specimen fills most of the photo and a square crop would not help much: Include "
          + "it (no tag).",
        "No specimen, only the label: exclude it as Uninformative.",
        "A dried specimen, whole or only small fragments: exclude it as Dried specimen.",
        "A fresh specimen beside the label: exclude it as Field slip. It then goes to Recovered "
          + "labels, where the specimen is cropped away from the slip so Vision can still use it.",
      ],
    },
  },
  recovered_label: {
    lead: "Fresh-specimen photos someone excluded as Field slip. The outlined boxes are where "
      + "the specimen detector found the specimen on the slip.",
    steps: [
      "Every crop starts as Include: leave it on when it shows the specimen, and it goes back "
        + "into Vision.",
      "Reject a crop that is not a fungus (a logo, a hand, a stick) or is still mostly label.",
      "Click a photo to move or resize a crop that cuts the specimen off.",
      "Save each tile, or Save page.",
    ],
    note: "A dried specimen on the slip gets no crop: change the photo's reason to Dried "
      + "specimen. The photo itself stays excluded either way; only the crop is used.",
  },
  photo_view: {
    lead: "Say what each photo shows. The suggested tags come from the photo-type tagger.",
    steps: [
      "Tap a tag to switch it on or off; + view adds one that is missing.",
      "Save each photo, or Save page.",
      "A photo that shows no specimen: press No specimen, and it goes to Photos that show no "
        + "specimen.",
    ],
    note: "Nothing here leaves a photo out of Vision.",
  },
};

/** The open count of a tab, for its label. */
export const tabOpen = (summary: Pick<FeedbackSummary, "type" | "open">[], tab: FeedbackTab): number =>
  summary.reduce((n, t) => n + (tabOf(t.type) === tab ? t.open || 0 : 0), 0);

/** The groups of stat cards one tab shows. Photos: one group, its queues in PHOTO_TAB_TYPES order
 *  (no heading of its own; the tab is the heading). Taxonomy: every other queue, by section. */
export function tabSections<T extends Pick<FeedbackSummary, "type" | "open"> & { section?: string | null }>(
    summary: T[], tab: FeedbackTab): SectionGroup<T>[] {
  if (tab === "taxonomy") return groupBySection(summary.filter((t) => tabOf(t.type) === "taxonomy"));
  if (tab !== "photos") return [];              // Color the parts has no review queues
  const types = PHOTO_TAB_TYPES.flatMap((code) => summary.filter((t) => t.type === code));
  if (!types.length) return [];
  return [{ code: "photos", title: "Photos", intro: "", types,
            open: types.reduce((n, t) => n + (t.open || 0), 0) }];
}

// --- "Show Vision's answer" on a blind item ----------------------------------------------------
// The button is the same on every open blind item, so it says nothing about why an item is in
// the queue. Seeing the answer is recorded, and the decision then stays out of the blind check.

export const REVEAL_BUTTON = "Show Vision's answer";
export const REVEAL_CONFIRM = "Your decision on this record will be counted as made with Vision's answer seen. Show it?";
export const REVEAL_SEEN = "Seen — this decision won't count in the blind check.";

/** Vision's answer in one line: "Vision's top 5: A x 0.71 · B y 0.40 …", or why there is none. */
export function formatTop5(answer: Pick<RevealedAnswer, "available" | "top5" | "reason"> | null | undefined): string {
  if (!answer || !answer.available) {
    const why = (answer?.reason ?? "").trim();
    return why ? `Vision has no answer for this record: ${why}` : "Vision has no answer for this record.";
  }
  const top = (answer.top5 ?? []).slice(0, 5)
    .filter(([name]) => !!name)
    .map(([name, score]) => (typeof score === "number" && Number.isFinite(score) ? `${name} ${score.toFixed(2)}` : name));
  return top.length ? `Vision's top 5: ${top.join(" · ")}` : "Vision has no answer for this record.";
}

/** The note under a revealed answer; null when the answer has not been seen. */
export const revealNote = (revealed: Revealed | null | undefined): string | null =>
  revealed ? REVEAL_SEEN : null;

/** Why "Show Vision's answer" failed, in the reviewer's words. */
export function revealProblem(error: unknown): string {
  if (error instanceof ApiError && error.status === 409) {
    return "Nothing is hidden on this item any more (it may have been decided elsewhere).";
  }
  if (error instanceof ApiError && error.status === 401) return error.message;
  return "Vision's answer could not be shown. Try again.";
}


/** What a queue's card says (Steve, 2026-10-18): a photo queue counts photos and the
 *  observations they are in; every other queue counts its items. */
export function statCardLines(t: Pick<FeedbackSummary, "open" | "decided" | "records_open" |
                                       "records_decided">): { big: string; unit: string; sub: string } {
  const n = (x: number) => x.toLocaleString("en-US");
  if (t.records_open === undefined) {
    return { big: n(t.open), unit: "", sub: `open · ${n(t.decided)} decided` };
  }
  const obs = (x: number) => `${n(x)} observation${x === 1 ? "" : "s"}`;
  return {
    big: n(t.open),
    unit: t.open === 1 ? "photo" : "photos",
    sub: `open in ${obs(t.records_open)} · ${n(t.decided)} decided` +
         (t.records_decided ? ` (${obs(t.records_decided)} done)` : ""),
  };
}

// --- which queue the page opens (Steve, 2026-10-21: "Initial load of this page takes a really
// long time"): never one by itself. Opening the first queue with open items meant the 16,000-
// photo review and its photos on every visit.

/** Where the queue a viewer last opened is remembered (their browser only). */
export const QUEUE_STORAGE_KEY = "mycomap-vision.feedback.queue";

type QueueStore = Pick<Storage, "getItem" | "setItem"> | null | undefined;

/** The queue this viewer last opened, or null (none, or storage unavailable). */
export function readLastQueue(storage: () => QueueStore): string | null {
  try {
    const v = storage()?.getItem(QUEUE_STORAGE_KEY);
    return v && /^[a-z0-9_]{1,64}$/.test(v) ? v : null;
  } catch {
    return null;
  }
}

/** Remembers the queue opened; does nothing when storage is unavailable. */
export function writeLastQueue(storage: () => QueueStore, type: string): void {
  try {
    storage()?.setItem(QUEUE_STORAGE_KEY, type);
  } catch {
    // Not remembered: the next visit asks again.
  }
}

/** A ?queue= deep link's queue, or null. */
export function queueParam(search: string): string | null {
  const v = new URLSearchParams(search).get("queue");
  return v && /^[a-z0-9_]{1,64}$/.test(v) ? v : null;
}

/** The queue the page shows: the one the viewer picked here, else a ?queue= link, else a linked
 *  item's (?item=; nothing while it loads), else the one they last opened, else none ("Pick a
 *  queue above"). Only a queue the summary lists; nothing until the summary is loaded. */
export function openQueue(o: {
  picked: string | null; param: string | null; linkedPending: boolean; linkedType: string | null;
  stored: string | null; types: readonly string[] | null | undefined;
}): string | null {
  if (!o.types?.length) return null;
  const known = (t: string | null): t is string => !!t && o.types!.includes(t);
  if (known(o.picked)) return o.picked;
  if (known(o.param)) return o.param;
  if (o.linkedPending) return null;
  if (known(o.linkedType)) return o.linkedType;
  if (known(o.stored)) return o.stored;
  return null;
}

// --- The names behind a name item (Steve, 2026-10-21) ---------------------------------------
// "Names iNaturalist no longer uses" and "Names retired on MycoMap's synonym list" show each
// name with its iNat taxon, linked, and MycoMap's synonym list around it (name_context.py).

// "One name, several writings" too (Steve, 2026-11-18): its cards that need a look.
export const NAME_ITEM_TYPES = ["name_retired", "name_inactive_on_inat", "name_writing_split"];

export const isNameItem = (item: Pick<FeedbackItem, "item_type">): boolean =>
  NAME_ITEM_TYPES.includes(item.item_type);

const ROLE_WORDS: Record<NameRole, string> = {
  records: "on the records", proposed: "proposed", "synonym list": "on MycoMap's synonym list",
};

/** "on the records · on MycoMap's synonym list". */
export const roleText = (roles: NameRole[]): string => roles.map((r) => ROLE_WORDS[r] ?? r).join(" · ");

export interface InatLink { text: string; href: string; strong?: boolean }

/** The iNat links for one name: its own taxon (active or not), the current taxa an inactive one
 *  points to, iNat's active writing of the same name; iNat's search when there is no taxon. */
export function inatLinks(entry: Pick<NameContextEntry, "inat">): InatLink[] {
  const { inat } = entry;
  const out: InatLink[] = [];
  if (inat.taxon) {
    out.push({ text: `iNat taxon ${inat.taxon.id}${inat.taxon.active ? "" : " (inactive)"}`, href: inat.taxon.url });
  }
  for (const t of inat.current) {
    out.push({ text: `iNat's current name: ${t.name}${t.active ? "" : " (also inactive)"}`, href: t.url, strong: true });
  }
  for (const t of inat.near) out.push({ text: `iNat writes it ${t.name}`, href: t.url, strong: true });
  if (!inat.taxon) out.push({ text: "Search iNaturalist", href: inat.search_url });
  return out;
}

/** A name item with nothing proposed: iNat names no current taxon, so "use iNat's name" has
 *  nothing to use. The row says so instead of showing the name alone. */
export const noProposal = (item: Pick<FeedbackItem, "item_type" | "proposed">): boolean =>
  isNameItem(item) && !(item.proposed ?? "").trim();

export const NO_PROPOSAL_TEXT = "no current name on iNaturalist";

/** The options a reviewer can pick: without a proposal, not the one that uses it. */
export function usableOptions<T extends Pick<FeedbackOption, "code">>(
  item: Pick<FeedbackItem, "item_type" | "proposed">, options: T[]): T[] {
  return noProposal(item) ? options.filter((o) => o.code !== "accept") : options;
}

// --- Already done on mycomap.org (Steve, 2026-11-18) -----------------------------------------
// A name item seeded before .org renamed its records: no record Vision serves carries the old
// name now. "Already done on mycomap.org" is offered first and the choices that would ask .org
// to rename are greyed out; on any other item that choice is not shown (it would be untrue).

export const DONE_AT_SOURCE = "done_at_source";

const plural = (n: number, one: string, many: string) => (n === 1 ? one : many);

/** "Already done on mycomap.org: no record Vision holds uses A now; 85 are under B." */
export function alreadyDoneText(d: AlreadyDone | null | undefined): string | null {
  if (!d?.done || !d.old_names.length) return null;
  const old = d.old_names.join(" or ");
  const n = d.new_name ? d.records[d.new_name] ?? 0 : 0;
  const now = d.new_name && n > 0 ? `; ${n} ${plural(n, "is", "are")} under ${d.new_name}` : "";
  return `Already done on mycomap.org: no record Vision holds uses ${old} now${now}.`;
}

/** Why an option that would ask mycomap.org to rename is greyed out on a done item. */
export const nothingToRename = (d: AlreadyDone): string =>
  `Nothing left to rename: no record Vision holds uses ${d.old_names.join(" or ")} now.`;

export type DecideOption<T> = T & { off: string | null };

/** The choices as the Decide box shows them, each with `off` (why it is greyed out, or null).
 *  On a done item "Already done on mycomap.org" comes first and every "org" choice is off; on
 *  any other item it is left out and the rest are as before. */
export function decideOptions<T extends Pick<FeedbackOption, "code" | "applies">>(
  item: Pick<FeedbackItemDetail, "item_type" | "proposed" | "already_done">, options: T[]): DecideOption<T>[] {
  const usable = usableOptions(item, options);
  const d = item.already_done;
  if (!d?.done) {
    return usable.filter((o) => o.code !== DONE_AT_SOURCE).map((o) => ({ ...o, off: null }));
  }
  const first = usable.filter((o) => o.code === DONE_AT_SOURCE);
  const rest = usable.filter((o) => o.code !== DONE_AT_SOURCE);
  return [...first, ...rest].map((o) => ({ ...o, off: o.applies === "org" ? nothingToRename(d) : null }));
}


// --- One name, several writings, in two lists (Steve, 2026-11-18) ------------------------------
// "Format only": an old way of writing a temporary code beside today's, as mycomap.org's own
// Names to fix lists it ("Old format"): no decision per item, one panel says where it is fixed,
// and each closes by itself once Vision's records show it done. "Needs a look": the rest.

export const WRITING_SPLIT_TYPE = "name_writing_split";
export const hasLists = (type: string): boolean => type === WRITING_SPLIT_TYPE;

export const WRITING_LISTS: { code: WritingList; label: string }[] = [
  { code: "format", label: "Format only" },
  { code: "look", label: "Needs a look" },
];

export const FORMAT_PANEL_TEXT =
  "These are on mycomap.org's Names to fix. On mycomap.org: Name Update > Names to fix, filter Format, "
  + "Accept all, then run the queue. Each closes here when mycomap.org's name change log shows it done.";

/** A list's count on the status buttons: the list's own when the summary has it. */
export function listCount(s: Pick<FeedbackSummary, "open" | "decided" | "lists">,
                          list: WritingList | null, status: "open" | "decided"): number {
  return list && s.lists?.[list] ? s.lists[list]![status] : s[status];
}

const LIST_REASON: Record<string, string> = {
  spacing: "Only a space, hyphen, capital or odd character differs (Spacing on mycomap.org's Names to fix).",
  number: "A number written two ways (IN5 and IN05): mycomap.org counts current-format ones as two names.",
  described: "A described code ('acrid orange'): its spaces may be meant.",
  rank: "The writings differ in a rank word (var., subsp., f.).",
  name_or_code: "A temporary code beside a plain name.",
  other: "The writings differ in more than their format.",
};

/** Why a "Needs a look" item is not format only, in a line. */
export const listReasonText = (reason: string | null | undefined): string | null =>
  (reason && LIST_REASON[reason]) || null;

/** The count shown for a writing: the records Vision serves under it now, else the seed's. */
export const writingCount = (w: Pick<WritingNow, "records" | "seeded">): number | null =>
  w.records ?? w.seeded;

/** A "Format only" row: the old writings with their counts, and the writing they become. */
export function formatRow(item: Pick<FeedbackItem, "writings" | "proposed" | "proposed_records">):
  { old: { name: string; count: number | null }[]; keep: { name: string; count: number | null } } {
  const ws = item.writings ?? [];
  const keepName = item.proposed ?? ws.find((w) => w.keep)?.name ?? "";
  const kept = ws.find((w) => w.name === keepName);
  return {
    old: ws.filter((w) => w.name !== keepName).map((w) => ({ name: w.name, count: writingCount(w) })),
    keep: { name: keepName, count: kept ? writingCount(kept) : item.proposed_records ?? null },
  };
}

/** "a proposal of the seed's, now in MycoMap's format" note, or null. */
export const seededNote = (item: Pick<FeedbackItem, "proposed_seeded" | "proposed">): string | null =>
  item.proposed_seeded && item.proposed_seeded !== item.proposed
    ? `Proposed in MycoMap's current format; the most used writing was ${item.proposed_seeded}.` : null;
