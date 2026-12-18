// The general answer for a find with no fungus, and the Ecology note of a fungus find, in the
// real result card (Steve, 2026-12-17).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { InatSuggestions } from "./InatSuggestions";
import { ResultCard } from "../pages/Identify";
import { EXAMPLE_RUN } from "../lib/exampleRun.fixture";

const base = EXAMPLE_RUN.results[0] as any;
const empty = { family: [], genus: [], species: [] };
const LIFE = {
  answer: { rank: "genus", name: "Calystegia", common_name: "intermediate morning-glories", kind: "plant" },
  likely_genus: { name: "Calystegia", common_name: "intermediate morning-glories", sure: true },
  suggestions: [{ name: "Calystegia sepium", common_name: "hedge bindweed", kind: "plant", recorded_there: true },
                { name: "Sawadaea bicornis", common_name: null, kind: "fungus", recorded_there: false }],
  summary: "", region: "OH",
};
const notFungus = (over: object = {}) => ({
  ...base, ranks: empty, specimens: [], photos: 1, hints: [], likely: undefined,
  per_photo: [{ photo: 0, ranks: empty, specimens: [], overall_top: { family: null, genus: null, species: null },
                gate: { verdict: "not_fungus", p_fungus: 0.02 } }],
  gate: { verdict: "not_fungus", message: null, looks_like: null, left_out: [0], photos: [] },
  other_life: LIFE, ...over,
});

function html(r: any, underAnswer: any = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return renderToStaticMarkup(createElement(QueryClientProvider, { client },
    createElement(ResultCard, { r, urls: ["https://img/1.jpg"], photos: r.per_photo.length, underAnswer })));
}
const at = (h: string, id: string) => h.indexOf(`data-testid="${id}"`);

test("a find with no fungus shows the general answer after the notice, without a chance", () => {
  const h = html(notFungus());
  assert.ok(at(h, "gate-not_fungus") >= 0 && at(h, "gate-not_fungus") < at(h, "box-other-life"));
  assert.match(h, /Not a fungus\? Likely genus/);
  assert.match(h, /Calystegia/);
  assert.match(h, /a fungus/, "fungi in the list are marked");
  assert.match(h, /few records in OH/);
  assert.doesNotMatch(h.slice(at(h, "box-other-life")), /\d+%/, "no percentage in the general answer");
  assert.equal(at(h, "box-answer"), -1, "no MycoMap Vision answer box");
});

test("iNaturalist is compared with the general answer under it", () => {
  const inat = createElement(InatSuggestions, { initial: {
    lines: [], given: [], full: null,
    not_fungus: { share: 95, label: "x", named: { name: "Calystegia sepium", rank: "species", score: 93, label: "x" } },
  } as any });
  const h = html(notFungus(), inat);
  assert.ok(at(h, "box-other-life") < at(h, "section-inat-suggestions"));
  assert.match(h, /iNaturalist agrees and suggests/);
  assert.doesNotMatch(h, /May not be a fungus/, "the general answer already says what it is");
});

test("a fungus find never shows the general answer, even if one came with it", () => {
  const h = html({ ...base, other_life: LIFE, gate: { verdict: "fungus", message: null, looks_like: null, left_out: [], photos: [] } });
  assert.equal(at(h, "box-other-life"), -1);
  assert.ok(at(h, "box-answer") >= 0);
});

test("without the general answer, a find with no fungus reads as today", () => {
  const h = html(notFungus({ other_life: undefined }));
  assert.equal(at(h, "box-other-life"), -1);
  assert.match(h, /no name and no chance/);
});

test("a fungus find's left-out photo gets its Ecology note in the answer and under its tile", () => {
  const ecology = { kind: "plant", genus: { name: "Fagus", common_name: "beeches" },
                    species: { name: "Fagus grandifolia", common_name: "American beech" } };
  const r = { ...base, gate: { verdict: "fungus", message: null, looks_like: null, left_out: [2], photos: [] },
              per_photo: base.per_photo.map((p: any, i: number) => i === 2
                ? { ...p, overall_top: { family: null, genus: null, species: null }, gate: { verdict: "not_fungus", p_fungus: 0.02 }, ecology }
                : p) };
  const h = html(r);
  assert.ok(at(h, "box-ecology") > at(h, "box-answer"));
  assert.match(h, /Ecology note/);
  assert.match(h, /Photo 3 looks like Fagus \(beeches\), likely American beech \(Fagus grandifolia\)\./);
  assert.match(h, /not MycoMap Vision/);
  assert.ok(at(h, "photo-ecology-2") >= 0, "the tile's tag");
});
