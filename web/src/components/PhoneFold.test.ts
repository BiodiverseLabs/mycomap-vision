// The result on a phone (Steve, 2026-12-16: "Shorten the phone result"): the answer and four
// closest specimens show, the rest is one line each until tapped. Wider screens show it all.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ResultCard } from "../pages/Identify";
import { EXAMPLE_RUN } from "../lib/exampleRun.fixture";
import type { IdentifyResult } from "../lib/api";

const base = EXAMPLE_RUN.results[0] as IdentifyResult;
const six = Array.from({ length: 6 }, (_, i) => ({ ...base.specimens[0], observation_id: String(9000 + i), photo_url: `https://e/${i}.jpg`, photo_owner: `finder-${i}` }));
const photo = (n: number) => ({ ...(base.per_photo[0] ?? { ranks: base.ranks, specimens: base.specimens }), photo: n });
const R = { ...base, specimens: six, per_photo: [photo(0), photo(1)] } as IdentifyResult;

function render(phone: boolean): string {
  const g = globalThis as { matchMedia?: unknown };
  g.matchMedia = () => ({ matches: phone, addEventListener() {}, removeEventListener() {} });
  try {
    return renderToStaticMarkup(createElement(QueryClientProvider, { client: new QueryClient() },
      createElement(ResultCard, { r: R, urls: [], photos: 2 })));
  } finally {
    delete g.matchMedia;
  }
}
const at = (h: string, s: string) => { const i = h.indexOf(s); assert.ok(i >= 0, `${s} is on the page`); return i; };
const specimens = (h: string) => six.filter((s) => h.includes(s.photo_owner)).length;

test("a phone shows four specimens before the folded sections, and says how many there are", () => {
  const h = render(true);
  assert.equal(specimens(h), 4);
  assert.match(h, /Show all 6 specimens/);
  assert.ok(at(h, "section-specimens") < at(h, "fold-photos"), "the specimens come first");
  assert.match(h, /data-testid="fold-photos"><button[^>]*aria-expanded="false"/);
  assert.match(h, /aria-expanded="false"[^>]*data-testid="button-every-rank"/);
  assert.ok(at(h, "Never eat a mushroom") < at(h, "section-specimens"), "the safety note is never folded");
});

test("a wider screen shows every section open, as before", () => {
  const h = render(false);
  assert.equal(specimens(h), 6);
  assert.doesNotMatch(h, /fold-photos|fold-best-per-photo|Show all 6 specimens/);
  assert.match(h, /aria-expanded="true"[^>]*data-testid="button-every-rank"/);
});
