// The context panel under a run's answer, rendered from its parts alone.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ContextPanelView } from "./ContextPanel";
import { panelParts, type ContextImportance } from "../lib/findContext";

const text = (importance: ContextImportance | null) => {
  const parts = panelParts({ importance, records: [{
    taxon: "Clitocybe subclavipes", county: null, state: { name: "Ohio", rank: 10 }, country: null, continent: null,
  }] }, "Clitocybe subclavipes");
  assert.ok(parts);
  return renderToStaticMarkup(createElement(ContextPanelView, { parts, cue: [] }))
    .replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
};

test("the recommendation box says it is the collection recommendation, whatever it recommends", () => {
  assert.match(text({ status: "done", level: "low", basis: "species", reasons: [] }),
               /Collection recommendation Low Probably not needed Nothing about this species or place makes it a priority/);
  assert.match(text({ status: "done", level: "high", basis: "species", reasons: [{ code: "a", text: "Few records", points: 5 }] }),
               /Collection recommendation High Worth collecting\? Few records/);
  assert.match(text({ status: "needs_photos", level: null, reasons: [] }),
               /Collection recommendation Add more photos for a recommendation/);
});

test("with no recommendation there is no label either", () => {
  assert.doesNotMatch(text(null), /Collection recommendation/);
});
