// Color the parts (Human Feedback's third tab; docs/color-the-parts.md): the page's own logic,
// kept apart from React so it can be tested. Clicks use the gold marks' format (marks.json):
// [x, y, label, size, grow], x and y 0-1 of the photo; a drag along a part adds its points sixth.

import type { PartButton, PartClick, PartsCheckRow, PartsGroup, PartsGuess, PartsMask, PartsReport, PartsReportRow, PartsRung, PartsSaved,
              PartsVerdict } from "./api";

/** The part detector's codes (part_taxonomy: they never change). */
export const PART_OF_CODE: Record<number, string> = {
  0: "background", 1: "cap", 2: "gills", 3: "stem", 4: "ring", 5: "base", 6: "section", 7: "fungus",
  8: "pores", 9: "hymenium", 10: "other_hymenium", 11: "peridium", 12: "gleba",
  13: "ostiole", 14: "subgleba", 15: "endoperidium", 16: "peridioles",
};

/** The group's buttons, else General's (the last group). */
export function groupOf(groups: PartsGroup[], code: string): PartsGroup {
  return groups.find((g) => g.code === code) ?? groups[groups.length - 1];
}

/** Each part's name as the group calls it (a cup's cap is "Outer surface"), else its plain name. */
export function groupLabels(parts: PartButton[], group: PartsGroup): Record<string, string> {
  return { ...Object.fromEntries(parts.map((p) => [p.code, p.label])),
           ...Object.fromEntries(group.buttons.map((b) => [b.code, b.label])) };
}

/** Switching a photo to another group's buttons: colors on a part the new group has no button
 *  for are dropped (Save would refuse them), with their clicks in Undo's history. */
export function switchGroup(clicks: Clicks, history: string[], to: PartsGroup):
  { clicks: Clicks; history: string[]; dropped: string[] } {
  const keep = new Set(to.buttons.map((b) => b.code));
  const dropped = Object.keys(clicks).filter((p) => !keep.has(p));
  return { clicks: Object.fromEntries(Object.entries(clicks).filter(([p]) => keep.has(p))),
           history: history.filter((p) => keep.has(p)), dropped };
}

/** The line under the group picker: where the photo's buttons came from. */
export function groupNote(genus: string, from: string, group: PartsGroup, groups: PartsGroup[]): string {
  if (group.code !== from) return `You switched this photo to ${group.label}. Its record's genus, ${genus}, gives ${groupOf(groups, from).label}.`;
  if (group.code === "general") return `${genus || "This record's name"} is not on the genus list yet, so this photo has the general buttons. Pick its group above if you know it.`;
  return `From the record's genus, ${genus}. Switch if the photo shows something else.`;
}

export type Point = [number, number];
export type Click = [number, number, 0 | 1, number | null, number, Point[]?];

/** A drag kept as at most this many points (color_parts.MAX_STROKE_POINTS). */
export const MAX_STROKE_POINTS = 16;
/** Shorter than this (pixels on screen) and a press is a click, not a drag. */
export const DRAG_MIN_PX = 10;
export type Clicks = Record<string, Click[]>;

/** Any saved click shape -> [x, y, label, size, grow]. */
export function norm(c: PartClick): Click {
  if (c.length === 2) return [Number(c[0]), Number(c[1]), 1, null, 0];
  const out: Click = [Number(c[0]), Number(c[1]), c[2] === 0 ? 0 : 1, c[3] == null ? null : Number(c[3]),
                      c.length > 4 ? Number(c[4]) : 0];
  const path = (c as unknown[])[5];
  if (Array.isArray(path)) out.push(path.map((p) => [Number(p[0]), Number(p[1])] as Point));
  return out;
}

/** A drag's path (0-1 points, as the pointer moved) evened out along its length: at most
 *  MAX_STROKE_POINTS points about `spacing` apart, both ends kept. null when it is too short
 *  to be a drag (`minLen`, 0-1 units). Each point gets SAM's small mask, joined (Steve,
 *  2026-12-20: one click caught only a piece of a see-through stem). */
export function strokePoints(raw: Point[], spacing: number, minLen: number): Point[] | null {
  if (raw.length < 2) return null;
  const cum = [0];
  for (let i = 1; i < raw.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1]));
  }
  const len = cum[cum.length - 1];
  if (len < minLen) return null;
  const n = Math.min(MAX_STROKE_POINTS, Math.max(2, Math.round(len / spacing) + 1));
  const out: Point[] = [];
  let j = 0;
  for (let k = 0; k < n; k++) {
    const t = (len * k) / (n - 1);
    while (j < cum.length - 2 && cum[j + 1] < t) j++;
    const seg = cum[j + 1] - cum[j] || 1;
    const f = Math.min(1, Math.max(0, (t - cum[j]) / seg));
    out.push([round4(raw[j][0] + f * (raw[j + 1][0] - raw[j][0])),
              round4(raw[j][1] + f * (raw[j + 1][1] - raw[j][1]))]);
  }
  return out;
}

/** A drag along a part: one include click holding the drag's points, starting unfilled. */
export function addStroke(clicks: Clicks, part: string, pts: Point[]): { clicks: Clicks } {
  const c: Click = [pts[0][0], pts[0][1], 1, 0, 0, pts];
  return { clicks: { ...clicks, [part]: [...(clicks[part] ?? []), c] } };
}

export const lastInclude = (clicks: Click[]): number => {
  for (let i = clicks.length - 1; i >= 0; i--) if (clicks[i][2] === 1) return i;
  return -1;
};

/** A click on the photo. A new include click starts on SAM's small mask, ungrown (the mockup's
 *  first step); an exclude click needs an include click of the same part first. */
export function addClick(clicks: Clicks, part: string, x: number, y: number, exclude: boolean):
    { clicks: Clicks } | { error: string } {
  const mine = clicks[part] ?? [];
  if (exclude && lastInclude(mine) < 0) {
    return { error: "Click the part first; shift-click then cuts a piece out of it." };
  }
  const c: Click = [round4(x), round4(y), exclude ? 0 : 1, exclude ? null : 0, 0];
  return { clicks: { ...clicks, [part]: [...mine, c] } };
}

const round4 = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 10000) / 10000;

/** Undo the last click: the history holds the part of every click, in order. */
export function undo(clicks: Clicks, history: string[]): { clicks: Clicks; history: string[]; part: string | null } {
  const part = history[history.length - 1];
  if (!part) return { clicks, history, part: null };
  const rest = (clicks[part] ?? []).slice(0, -1);
  const next = { ...clicks };
  if (rest.length && lastInclude(rest) >= 0) next[part] = rest;
  else delete next[part];                     // no include click left: the part goes
  return { clicks: next, history: history.slice(0, -1), part };
}

/** Fill - / +: move the part's last include click one rung down or up its ladder. */
export function stepFill(clicks: Click[], ladder: PartsMask["ladder"], dir: 1 | -1):
    { clicks: Click[]; rung: PartsRung; step: number } | { edge: "smallest" | "largest" } {
  const at = ladder.at + dir;
  if (at < 0) return { edge: "smallest" };
  if (at >= ladder.rungs.length) return { edge: "largest" };
  const r = ladder.rungs[at];
  const out = clicks.slice();
  const c = out[ladder.index];
  out[ladder.index] = c[5] ? [c[0], c[1], c[2], r.size, r.grow, c[5]] : [c[0], c[1], c[2], r.size, r.grow];
  return { clicks: out, rung: r, step: at };
}

export const fillLine = (ladder: PartsMask["ladder"] | null) =>
  ladder ? `step ${ladder.at + 1} of ${ladder.rungs.length}` : "click a part";

export const fillPct = (ladder: PartsMask["ladder"] | null) =>
  ladder ? Math.round(((ladder.at + 1) / ladder.rungs.length) * 100) : 0;

export function hexRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** Vision's guess as RGBA pixels, one per patch (the page scales it up, smoothed, faintly). */
export function guessPixels(guess: Pick<PartsGuess, "grid" | "labels">, colors: Record<string, string>, alpha = 110): Uint8ClampedArray<ArrayBuffer> {
  const [rows, cols] = guess.grid;
  const out = new Uint8ClampedArray(new ArrayBuffer(rows * cols * 4));
  for (let i = 0; i < rows * cols; i++) {
    const col = colors[PART_OF_CODE[guess.labels[i]] ?? ""];
    if (!col || !guess.labels[i]) continue;
    const [r, g, b] = hexRgb(col);
    out.set([r, g, b, alpha], i * 4);
  }
  return out;
}

/** One line on Vision's guess: how sure it is of each part it found, and what it found none of. */
export function guessLine(guess: PartsGuess, labels: Record<string, string>): string {
  if (!guess.found.length) return "Vision's guess: it found no mushroom parts here.";
  // The server names found parts as the photo's group does (and fungus as "Fungus (part unsure)").
  const found = guess.found.map((f) => `${f.label || labels[f.part]} ${f.sure}% sure (${f.patches} ${f.patches === 1 ? "square" : "squares"})`);
  const none = guess.not_found.map((p) => (labels[p] ?? p).toLowerCase());
  return `Vision's guess: ${found.join(" · ")}${none.length ? ` · no ${none.join(", no ")} found` : ""}.`;
}

export const CHIPS: Record<PartsCheckRow["result"], { label: string; bg: string; ink: string }> = {
  matched: { label: "Matched", bg: "#dcefc4", ink: "#2f4d10" },
  partly: { label: "Partly", bg: "#fbe8c8", ink: "#6b4206" },
  missed: { label: "Missed", bg: "#f6d6d2", ink: "#7a1f14" },
};

export function checkRowText(r: PartsCheckRow): string {
  const how = r.result === "matched" ? "matched" : r.result === "partly" ? "partly matched" : "missed";
  return `${how}${r.instead_label ? `; you colored it ${r.instead_label}` : ""}`;
}

/** What the page says after Done or "Vision's guess is right". */
export function saveMessage(s: PartsSaved): string {
  const parts: string[] = [s.status === "accepted" ? "Saved: you agreed with Vision's guess." : "Saved."];
  if (s.missed_labels.length) {
    parts.push(`You marked ${s.missed_labels.join(", ")}, which Vision missed or was unsure about here.`);
  }
  if (s.check) {
    const passed = s.check.total > 0 && s.check.matched / s.check.total >= 0.8;
    parts.push(passed ? "Check photo passed." :
      `This check photo didn't pass (${fmt(s.check.matched)} of ${s.check.total} parts): see the expert's colors below.`);
  }
  const c = s.me.check;
  if (c.score != null) {
    parts.push(`Your check score is ${Math.round(c.score * 100)}%${c.full ? ": your colors count fully." :
      ": under 90%, so your colors count for less until it's back up."}`);
  }
  return parts.join(" ");
}

export const fmt = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

/** The click's spot in the photo, 0-1, from a pointer event on the photo's box. */
export function photoPoint(clientX: number, clientY: number, box: { left: number; top: number; width: number; height: number }) {
  return { x: (clientX - box.left) / box.width, y: (clientY - box.top) / box.height };
}

// --- the round report ---------------------------------------------------------------------------

export const pct = (v: number | null) => (v == null ? "none" : `${Math.round(v * 100)}%`);

export const VERDICTS: Record<PartsVerdict, { label: string; bg: string; ink: string }> = {
  better: { label: "Better", bg: "#dcefc4", ink: "#2f4d10" },
  worse: { label: "Worse", bg: "#f6d6d2", ink: "#7a1f14" },
  same: { label: "No clear change", bg: "#ece6df", ink: "#4a3728" },
  "too few": { label: "Too few to tell", bg: "#fbe8c8", ink: "#6b4206" },
};

const listed = (words: string[]) =>
  words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;

const names = (rows: { label: string }[]) => listed(rows.map((r) => r.label.toLowerCase()));

/** What can be said of a part: the held-back photos' answer, else the five-way check's. */
const told = (p: PartsReportRow): PartsVerdict => (p.verdict === "too few" ? p.cross.verdict : p.verdict);

/** The new detector says the part so freely that most squares it calls it are something else:
 *  finding more of the part is then no plain win. */
const overcalls = (p: PartsReportRow) =>
  !!p.called_after && p.called_after.squares >= 15 && (p.called_after.right ?? 1) < 0.5;

/** The report's first line: what got worse is always said, and what can't be told. */
export function reportHeadline(r: PartsReport): string {
  // Where the held-back photos are too few to tell, the five-way check may still tell.
  const by = (v: PartsVerdict, some = r.parts) => some.filter((p) => told(p) === v)
    .map((p) => ({ label: p.verdict === v ? p.label : `${p.label} (five-way check)` }));
  const better = by("better", r.parts.filter((p) => !overcalls(p)));
  const loose = by("better", r.parts.filter(overcalls)), worse = by("worse"), few = by("too few");
  const first = better.length && worse.length ? `Vision got better at ${names(better)} and worse at ${names(worse)}.`
    : better.length ? `Vision got better at ${names(better)}.`
    : worse.length ? `Vision got worse at ${names(worse)}.`
    : loose.length ? ""
    : few.length === r.parts.length ? "Too few photos to say whether Vision changed."
    : "No clear change this round.";
  return [first,
          loose.length ? `Vision finds ${names(loose)} more often, but most of what it calls that is something else.` : "",
          few.length && few.length < r.parts.length ? `Too few photos to tell on ${names(few)}.` : ""].filter(Boolean).join(" ");
}

/** Which photos the figures come from, in the reader's words. */
export function scoredLine(r: PartsReport): string {
  const s = r.scored;
  const from = [s.gold ? `${s.gold} photos marked by MycoMap staff` : "",
                s.round ? `${s.round} of this round's photos` : ""].filter(Boolean);
  return `At the spots people marked on ${listed(from) || "no photos"}, none of which either detector trained on. `
    + "A spot is a click, or a point along a drag."
    + (s.cross ? ` The five-way check scores all ${s.cross} usable photos of the round: five detectors trained the same way, each tested on the fifth it never saw.` : "");
}

export function weightLine(t: PartsReport["trust"]): string {
  const who = (n: number) => (n === 1 ? "1 person's colors" : `${n} people's colors`);
  const out = [t.full ? `${who(t.full)} counted fully` : "", t.part ? `${who(t.part)} counted for less` : "",
               t.none ? `${who(t.none)} were not used` : ""].filter(Boolean);
  return out.length ? `By check photos, ${listed(out)}.` : "";
}

export function fixesLine(who: "you" | "everyone", fixes: { label: string; photos: number }[]): string {
  if (!fixes.length) return who === "you" ? "You marked no part Vision had missed." : "No one marked a part Vision had missed.";
  const list = listed(fixes.map((f) => `${f.label.toLowerCase()} on ${f.photos}`));
  return `Parts Vision had missed that ${who === "you" ? "you" : "people"} marked: ${list}.`;
}

export function pictureLine(p: { spots: number; right_before: number; right_after: number }): string {
  return `${p.right_before} of ${p.spots} marked ${p.spots === 1 ? "spot" : "spots"} right before, ${p.right_after} after`;
}

export function nextLine(n: NonNullable<PartsReport["next"]>): string {
  const photos = (k: number) => `${k} ${k === 1 ? "photo" : "photos"}`;
  return n.why === "too few"
    ? `So far it is marked on ${photos(n.marked_photos)} of the round, and only ${photos(n.scored_photos)} could test it: too few to tell whether Vision is learning it.`
    : `Vision names it right least often, ${pct(n.after ?? null)} of the time.`;
}

/** The day a report was made, in Eastern time. */
export const reportDate = (iso: string) =>
  new Date(iso).toLocaleDateString("en-US", { timeZone: "America/New_York", year: "numeric", month: "long", day: "numeric" });

/** ?report=1 opens the round report instead of the coloring screen. */
export const reportParam = (search: string) => new URLSearchParams(search).get("report") === "1";
