import { test } from "node:test";
import assert from "node:assert/strict";
import type { PartsGroup, PartsGuess, PartsReport, PartsReportRow, PartsSaved, PartsVerdict } from "./api";
import { fixesLine, nextLine, pct, pictureLine, reportDate, reportHeadline, reportParam, scoredLine, weightLine } from "./colorParts";
import { addClick, addStroke, strokePoints, MAX_STROKE_POINTS, checkRowText, fillLine, groupLabels, groupNote, groupOf, guessLine, guessPixels,
         norm, PART_OF_CODE, stepFill, switchGroup, undo, saveMessage, type Clicks } from "./colorParts";

test("every saved click shape reads as [x, y, label, size, grow]", () => {
  assert.deepEqual(norm([0.5, 0.25]), [0.5, 0.25, 1, null, 0]);
  assert.deepEqual(norm([0.5, 0.25, 0, null]), [0.5, 0.25, 0, null, 0]);
  assert.deepEqual(norm([0.5, 0.25, 1, 2, -3]), [0.5, 0.25, 1, 2, -3]);
});

test("a new click starts on SAM's small mask, and a cut-out needs the part clicked first", () => {
  const a = addClick({}, "cap", 0.123456, 0.5, false);
  assert.ok("clicks" in a);
  assert.deepEqual(a.clicks.cap, [[0.1235, 0.5, 1, 0, 0]]);
  const refused = addClick({}, "stem", 0.2, 0.2, true);
  assert.ok("error" in refused);
  const b = addClick(a.clicks, "cap", 0.3, 0.3, true);
  assert.ok("clicks" in b);
  assert.deepEqual(b.clicks.cap[1], [0.3, 0.3, 0, null, 0]);
});

test("Undo removes the last click, whatever part it was on", () => {
  const clicks: Clicks = { cap: [[0.1, 0.1, 1, 0, 0]], stem: [[0.5, 0.5, 1, 0, 0], [0.5, 0.4, 0, null, 0]] };
  let s = undo(clicks, ["cap", "stem", "stem"]);
  assert.deepEqual(s.clicks.stem, [[0.5, 0.5, 1, 0, 0]]);
  s = undo(s.clicks, s.history);
  assert.equal(s.part, "stem");
  assert.deepEqual(Object.keys(s.clicks), ["cap"]);
  s = undo(s.clicks, s.history);
  assert.deepEqual(s.clicks, {});
  assert.equal(undo({}, []).part, null);
});

test("Fill steps one rung at a time and says when it reaches either end", () => {
  const ladder = { index: 0, at: 1, rungs: [{ size: 0, grow: -1, area: 5 }, { size: 0, grow: 0, area: 9 },
                                            { size: 1, grow: 0, area: 25 }] };
  const clicks = [[0.5, 0.5, 1, 0, 0]] as [number, number, 0 | 1, number | null, number][];
  const up = stepFill(clicks, ladder, 1);
  assert.ok("clicks" in up);
  assert.deepEqual(up.clicks[0], [0.5, 0.5, 1, 1, 0]);
  assert.equal(up.step, 2);
  assert.deepEqual(stepFill(clicks, { ...ladder, at: 2 }, 1), { edge: "largest" });
  assert.deepEqual(stepFill(clicks, { ...ladder, at: 0 }, -1), { edge: "smallest" });
  assert.equal(fillLine(ladder), "step 2 of 3");
  assert.equal(fillLine(null), "click a part");
});

const guess: PartsGuess = { grid: [2, 2], labels: [1, 0, 3, 3], conf: [90, 50, 80, 70],
  found: [{ part: "cap", label: "Cap", patches: 1, sure: 90 }, { part: "stem", label: "Stem", patches: 2, sure: 75 }],
  not_found: ["gills", "ring"], model: "head" };

test("Vision's guess is drawn from the model's own patch labels, background left clear", () => {
  const px = guessPixels(guess, { cap: "#f08a24", stem: "#f5d33b" }, 100);
  assert.deepEqual([...px.slice(0, 4)], [0xf0, 0x8a, 0x24, 100]);
  assert.deepEqual([...px.slice(4, 8)], [0, 0, 0, 0]);
  assert.deepEqual([...px.slice(8, 12)], [0xf5, 0xd3, 0x3b, 100]);
});

test("the guess line says how sure Vision is of each part and which it found none of", () => {
  assert.equal(guessLine(guess, { cap: "Cap", stem: "Stem", gills: "Gills", ring: "Ring" }),
               "Vision's guess: Cap 90% sure (1 square) · Stem 75% sure (2 squares) · no gills, no ring found.");
});

test("after Done the message names the parts Vision missed, the check result and the score", () => {
  const saved: PartsSaved = { saved: true, status: "done", missed_parts: ["ring"], missed_labels: ["Ring"],
    check: { rows: [], matched: 1.5, total: 3, expert: {}, yours: {} },
    me: { photos: 3, missed_parts: 1, check: { checks: 2, matched: 4.5, total: 6, score: 0.75, weight: 0.75, full: false } } };
  assert.equal(saveMessage(saved),
    "Saved. You marked Ring, which Vision missed or was unsure about here. This check photo didn't pass "
    + "(1.5 of 3 parts): see the expert's colors below. Your check score is 75%: under 90%, so your colors "
    + "count for less until it's back up.");
  assert.equal(checkRowText({ part: "ring", label: "Ring", result: "missed", iou: 0, instead: "base",
                              instead_label: "Base / volva", tip: "x" }), "missed; you colored it Base / volva");
});

test("a drag along a stem is evened out into points along it, ends kept, at most 16", () => {
  const raw: [number, number][] = [[0.5, 0.1], [0.5, 0.15], [0.5, 0.5], [0.52, 0.9]];
  const pts = strokePoints(raw, 0.1, 0.02)!;
  assert.deepEqual(pts[0], [0.5, 0.1]);
  assert.deepEqual(pts[pts.length - 1], [0.52, 0.9]);
  assert.ok(pts.length >= 8 && pts.length <= 10, String(pts.length));
  const gaps = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]));
  assert.ok(Math.max(...gaps) - Math.min(...gaps) < 0.01, "evenly spaced");
  assert.equal(strokePoints(raw, 0.001, 0.02)!.length, MAX_STROKE_POINTS);
  assert.equal(strokePoints([[0.5, 0.5], [0.505, 0.5]], 0.1, 0.02), null, "a tiny drag is a click");
});

test("a drag is one include click holding its points, and Fill keeps them", () => {
  const pts: [number, number][] = [[0.5, 0.1], [0.5, 0.5]];
  const { clicks } = addStroke({}, "stem", pts);
  assert.deepEqual(clicks.stem, [[0.5, 0.1, 1, 0, 0, pts]]);
  const ladder = { index: 0, at: 0, rungs: [{ size: 0, grow: 0, area: 5 }, { size: 0, grow: 1, area: 9 }] };
  const up = stepFill(clicks.stem, ladder, 1);
  assert.ok("clicks" in up);
  assert.deepEqual(up.clicks[0], [0.5, 0.1, 1, 0, 1, pts]);
  assert.deepEqual(norm([0.5, 0.1, 1, 0, 1, [[0.5, 0.1], [0.5, 0.5]]]), [0.5, 0.1, 1, 0, 1, pts]);
});

// --- part buttons by group (Steve's draft, 2026-12-18) ---------------------------------------
const btn = (code: string, label: string) => ({ code, label, what: `${label} here`, color: "#000000" });
const GROUPS: PartsGroup[] = [
  { code: "puffballs", label: "Puffballs", buttons: [btn("peridium", "Outer skin"), btn("ostiole", "Pore at the top"), btn("fungus", "Not sure")] },
  { code: "cups", label: "Cup fungi", buttons: [btn("other_hymenium", "Inner surface"), btn("cap", "Outer surface"), btn("stem", "Stem"), btn("fungus", "Not sure")] },
  { code: "general", label: "General (group unknown)", buttons: [btn("cap", "Cap"), btn("stem", "Stem"), btn("fungus", "Not sure")] },
];

test("the four new parts have their codes, 13 to 16", () => {
  assert.deepEqual([13, 14, 15, 16].map((c) => PART_OF_CODE[c]), ["ostiole", "subgleba", "endoperidium", "peridioles"]);
  assert.equal(PART_OF_CODE[12], "gleba");
});

test("a group not known gets General's buttons", () => {
  assert.equal(groupOf(GROUPS, "cups").code, "cups");
  assert.equal(groupOf(GROUPS, "nope").code, "general");
});

test("a part is named as its group calls it, else by its plain name", () => {
  const parts = [{ code: "cap", label: "Cap", color: "#f08a24" }, { code: "gleba", label: "Spore mass", color: "#6e5032" }];
  const l = groupLabels(parts, groupOf(GROUPS, "cups"));
  assert.equal(l.cap, "Outer surface");
  assert.equal(l.other_hymenium, "Inner surface");
  assert.equal(l.gleba, "Spore mass");
});

test("switching group takes off colors the new group has no button for, and their Undo steps", () => {
  const clicks: Clicks = { cap: [[0.1, 0.1, 1, 0, 0]], stem: [[0.5, 0.5, 1, 0, 0]] };
  const s = switchGroup(clicks, ["cap", "stem", "cap"], groupOf(GROUPS, "puffballs"));
  assert.deepEqual(s.clicks, {});
  assert.deepEqual(s.history, []);
  assert.deepEqual(s.dropped, ["cap", "stem"]);
  const t = switchGroup(clicks, ["cap", "stem", "cap"], groupOf(GROUPS, "cups"));
  assert.deepEqual(t.clicks, clicks);
  assert.deepEqual(t.dropped, []);
  assert.deepEqual(t.history, ["cap", "stem", "cap"]);
});

test("the group note says where the photo's buttons came from", () => {
  assert.equal(groupNote("Lycoperdon", "puffballs", groupOf(GROUPS, "puffballs"), GROUPS),
    "From the record's genus, Lycoperdon. Switch if the photo shows something else.");
  assert.match(groupNote("Irpex", "general", groupOf(GROUPS, "general"), GROUPS), /^Irpex is not on the genus list yet/);
  assert.equal(groupNote("Lycoperdon", "puffballs", groupOf(GROUPS, "cups"), GROUPS),
    "You switched this photo to Cup fungi. Its record's genus, Lycoperdon, gives Puffballs.");
});

test("the guess line names found parts as the server does, in the photo's group's words", () => {
  const cup: PartsGuess = { grid: [1, 2], labels: [1, 7], conf: [80, 55],
    found: [{ part: "cap", label: "Outer surface", patches: 1, sure: 80 }, { part: "fungus", label: "Fungus (part unsure)", patches: 1, sure: 55 }],
    not_found: ["other_hymenium"], model: "head" };
  assert.equal(guessLine(cup, { cap: "Outer surface", fungus: "Not sure", other_hymenium: "Inner surface" }),
               "Vision's guess: Outer surface 80% sure (1 square) · Fungus (part unsure) 55% sure (1 square) · no inner surface found.");
});

const row = (label: string, verdict: PartsVerdict): PartsReportRow =>
  ({ part: label.toLowerCase(), label, color: "#000", photos: 9, squares: 20, before: 0.5, after: 0.6, verdict,
     cross: { photos: 0, squares: 0, before: null, after: null, verdict: "too few" } });
const report = (parts: PartsReportRow[], more = {}) => ({ parts, ...more }) as unknown as PartsReport;

test("the report's headline always says what got worse and what can't be told", () => {
  assert.equal(reportHeadline(report([row("Cap", "better"), row("Gills", "worse"), row("Ring", "too few"), row("Base", "too few")])),
    "Vision got better at cap and worse at gills. Too few photos to tell on ring and base.");
  assert.equal(reportHeadline(report([row("Cap", "worse"), row("Gills", "same")])), "Vision got worse at cap.");
  assert.equal(reportHeadline(report([row("Cap", "same")])), "No clear change this round.");
  assert.equal(reportHeadline(report([row("Ring", "too few"), row("Base", "too few")])),
    "Too few photos to say whether Vision changed.");
  const base = row("Base", "too few");
  base.cross.verdict = "better";
  assert.equal(reportHeadline(report([row("Ring", "too few"), base])),
    "Vision got better at base (five-way check). Too few photos to tell on ring.");
  // Finding every base by calling half the photo base is not "better at base".
  base.called_after = { squares: 200, right: 0.29 };
  assert.equal(reportHeadline(report([row("Cap", "same"), base])),
    "Vision finds base (five-way check) more often, but most of what it calls that is something else.");
  assert.equal(reportHeadline(report([row("Cap", "better"), base])),
    "Vision got better at cap. Vision finds base (five-way check) more often, but most of what it calls that is something else.");
});

test("a share with nothing behind it reads as none, never 0%", () => {
  assert.equal(pct(null), "none");
  assert.equal(pct(0), "0%");
  assert.equal(pct(0.625), "63%");
});

test("the report says which photos were scored, whose colors counted, and the fixes", () => {
  const all = scoredLine(report([], { scored: { gold: 40, round: 12, cross: 57 } }));
  assert.match(all, /^At the spots people marked on 40 photos marked by MycoMap staff and 12 of this round's photos, none of which/);
  assert.match(all, /all 57 usable photos/);
  assert.doesNotMatch(scoredLine(report([], { scored: { gold: 40, round: 0, cross: 0 } })), /five-way|this round's/);
  assert.equal(weightLine({ full: 2, part: 1, none: 0 }),
    "By check photos, 2 people's colors counted fully and 1 person's colors counted for less.");
  assert.equal(weightLine({ full: 0, part: 0, none: 0 }), "");
  assert.equal(fixesLine("you", [{ label: "Ring", photos: 8 }, { label: "Base / volva", photos: 5 }]),
    "Parts Vision had missed that you marked: ring on 8 and base / volva on 5.");
  assert.equal(fixesLine("you", []), "You marked no part Vision had missed.");
  assert.equal(pictureLine({ spots: 1, right_before: 0, right_after: 1 }), "0 of 1 marked spot right before, 1 after");
});

test("the next target says why it was picked", () => {
  assert.match(nextLine({ part: "ring", label: "Ring", why: "too few", marked_photos: 1, scored_photos: 2 }),
    /marked on 1 photo of the round, and only 2 photos could test it/);
  assert.match(nextLine({ part: "stem", label: "Stem", why: "lowest", after: 0.41, marked_photos: 9, scored_photos: 20 }), /41% of the time/);
});

test("a report's date is Eastern time, and ?report=1 opens it", () => {
  assert.equal(reportDate("2026-12-22T03:30:00Z"), "December 21, 2026");
  assert.equal(reportParam("?tab=parts&report=1"), true);
  assert.equal(reportParam("?tab=parts"), false);
});
