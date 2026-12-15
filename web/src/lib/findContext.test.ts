import assert from "node:assert/strict";
import { test } from "node:test";
import { importanceView, ordinal, panelParts, recordChips, type ContextRecord, type FindContextView } from "./findContext";

const CA23: ContextRecord = {
  taxon: "Russula sp. 'CA23'",
  county: { name: "Marin County", rank: 1 }, state: { name: "California", rank: 4 },
  country: { name: "the US", rank: 19 }, continent: { name: "North America", rank: 19 },
};
const OR01: ContextRecord = {
  taxon: "Lactarius sp. 'OR01'",
  county: null, state: { name: "California", rank: 3 }, country: { name: "the US", rank: 15 }, continent: null,
};

test("ordinals read as people say them, the teens included", () => {
  assert.deepEqual([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101, 111, 112].map(ordinal),
                   ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "101st", "111th", "112th"]);
});

test("a record's chips go county first, a first anywhere is gold, and missing levels are left out", () => {
  const chips = recordChips(CA23);
  assert.deepEqual(chips.map((c) => c.text), ["1st record for Marin County", "4th record for California",
                                              "19th record for the US", "19th record for North America"]);
  assert.deepEqual(chips.map((c) => c.tone), ["first", "state", "country", "continent"]);
  assert.deepEqual(recordChips(OR01, true).map((c) => c.text), ["3rd for California", "15th for the US"]);
  assert.deepEqual(recordChips({ ...OR01, state: { name: "Ohio", rank: 1 } }).map((c) => c.tone), ["first", "country"]);
  assert.deepEqual(recordChips(null), []);
});

test("the recommendation reads as the mobile app's card, and a request for photos has no level", () => {
  const high = importanceView({ status: "done", level: "high", reasons: [
    { code: "a", text: "Few records in California", points: 5 }, { code: "b", text: "Two", points: 1 },
    { code: "c", text: "Three", points: 1 }, { code: "d", text: "Four", points: 1 }] });
  assert.deepEqual(high?.pill, { label: "High", level: "high" });
  assert.equal(high?.heading, "Worth collecting?");
  assert.equal(high?.reasons.length, 3, "three reasons at most");
  assert.equal(high?.sequencing, true);
  const low = importanceView({ status: "done", level: "low", reasons: [] });
  assert.equal(low?.heading, "Probably not needed");
  assert.equal(low?.sequencing, false, "no sequencing push for Low");
  const photos = importanceView({ status: "needs_photos", level: null,
                                  reasons: [{ code: "needs_photos", text: "Add at least one more photo", points: 0 }] });
  assert.equal(photos?.pill, null);
  assert.equal(photos?.heading, "Add more photos for a recommendation");
  assert.deepEqual(photos?.reasons, ["Add at least one more photo"]);
  assert.equal(photos?.sequencing, false);
  assert.equal(importanceView(null), null);
  assert.equal(importanceView({ status: "done", level: null, reasons: [] }), null);
});

test("a Low with no reasons says nothing stands out, and one with reasons keeps its own", () => {
  const low = (basis: string | undefined, texts: string[] = []) => importanceView({
    status: "done", level: "low", basis, reasons: texts.map((text) => ({ code: "x", text, points: -1 })) })?.reasons;
  assert.deepEqual(low("species"), ["Nothing about this species or place makes it a priority to collect."]);
  for (const basis of ["genus", "area", undefined]) {
    assert.deepEqual(low(basis), ["Nothing stands out about the place. That does not mean it is not worth collecting."]);
  }
  assert.deepEqual(low("species", ["Well-collected area"]), ["Well-collected area"]);
  assert.deepEqual(importanceView({ status: "done", level: "medium", basis: "species", reasons: [] })?.reasons, [],
                   "only a Low says so");
});

test("the panel shows the top species and the runner-up apart, and hides with nothing to say", () => {
  const view: FindContextView = { records: [OR01, CA23], importance: null };
  const got = panelParts(view, "Russula sp. 'CA23'");
  assert.equal(got?.top?.taxon, "Russula sp. 'CA23'");
  assert.equal(got?.runnerUp?.taxon, "Lactarius sp. 'OR01'");
  assert.equal(got?.importance, null, "none sent: no recommendation card");
  // The top species has no numbers: only the runner-up's line.
  const onlyRunner = panelParts({ records: [OR01], importance: null }, "Russula sp. 'CA23'");
  assert.equal(onlyRunner?.top, null);
  assert.equal(onlyRunner?.runnerUp?.taxon, "Lactarius sp. 'OR01'");
  const empty = { ...CA23, county: null, state: null, country: null, continent: null };
  assert.equal(panelParts({ records: [empty], importance: null }, CA23.taxon), null);
  assert.equal(panelParts(null, CA23.taxon), null);
  assert.equal(panelParts({ records: [], importance: { status: "done", level: "low", reasons: [] } }, null)?.importance?.heading,
               "Probably not needed");
});
