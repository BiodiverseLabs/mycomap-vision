// iNaturalist's second opinion right under Vision's answer, in its card (Steve, 2026-12-15),
// and the note that offers the connection to members without one.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ConnectNote, InatSecondOpinion, InatSuggestions, VisionHeadline } from "./InatSuggestions";
import { ResultCard } from "../pages/Identify";
import { EXAMPLE_RUN } from "../lib/exampleRun.fixture";
import type { InatView } from "../lib/inatSuggestions";

const LINE = { taxon_id: 1, name: "Russula emetica", rank: "species", score: 82.4, label: "iNaturalist suggests \u00b7 82%" };
const FULL = [{ results: [{ name: "Laetiporus sulphureus", rank: "species", score: 91 }] }];
type Shown = Extract<InatView, { lines: unknown }>;
const view = (over: Partial<Shown>): Shown => ({ lines: [], not_fungus: null, full: null, ...over });

function html(el: Parameters<typeof renderToStaticMarkup>[0], me?: { id: string; name: string }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  if (me) client.setQueryData(["me"], { user: me });
  return renderToStaticMarkup(createElement(QueryClientProvider, { client }, el));
}

test("iNaturalist's section comes right after Vision's answer and before everything else in the card", () => {
  const r = EXAMPLE_RUN.results[0];
  const h = html(createElement(ResultCard, {
    r, urls: ["https://img/1.jpg"], photos: 3,
    underAnswer: createElement(InatSuggestions, { initial: view({ lines: [LINE] }) }),
  }));
  const at = (id: string) => { const i = h.indexOf(`data-testid="${id}"`); assert.ok(i >= 0, id); return i; };
  assert.ok(at("box-answer") < at("section-inat-suggestions"), "never before Vision's answer");
  assert.ok(at("section-inat-suggestions") < at("button-every-rank"));
  assert.ok(at("section-inat-suggestions") < at("section-specimens"));
});

test("the section is labelled as iNaturalist's, with its names", () => {
  const h = html(createElement(InatSecondOpinion, { view: view({ lines: [LINE] }) }));
  assert.match(h, /Second opinion from iNaturalist/);
  assert.match(h, /Russula emetica/);
  assert.doesNotMatch(h, /text-inat-quiet/);
});

const GIVEN = { name: "Laetiporus sulphureus", rank: "species", score: 94.2, keys: ["laetiporus sulphureus"] };
const under = (headline: { name: string; rank: string } | null, over: Partial<Shown>) =>
  html(createElement(VisionHeadline.Provider, { value: headline },
    createElement(InatSuggestions, { initial: view({ full: FULL, ...over }) })));

test("when iNaturalist agrees, one quiet line says so, with no heading", () => {
  const h = under({ name: "Laetiporus sulphureus", rank: "species" }, { given: [GIVEN] });
  assert.match(h, /iNaturalist agrees · 94%/);
  assert.doesNotMatch(h, /Second opinion from iNaturalist/);
  assert.match(h, /Full iNaturalist response/);
});

test("when iNaturalist isn't sure, it says so rather than that it agrees", () => {
  const h = under({ name: "Laetiporus", rank: "genus" }, { given: [] });
  assert.match(h, /iNaturalist isn&#x27;t sure of a fungus name/);
  assert.doesNotMatch(h, /agrees/);
});

test("the result card hands iNaturalist's section the name at the top of Vision's answer", () => {
  const h = html(createElement(ResultCard, {
    r: EXAMPLE_RUN.results[0], urls: ["https://img/1.jpg"], photos: 3,
    underAnswer: createElement(InatSuggestions, { initial: view({ given: [GIVEN], full: FULL }) }),
  }));
  assert.match(h, /iNaturalist agrees · 94%/);
});

test("the answer says it is MycoMap Vision's, at its rank, with the photos under the name", () => {
  const h = html(createElement(ResultCard, { r: EXAMPLE_RUN.results[0], urls: ["https://img/1.jpg"], photos: 3 }));
  assert.match(h, /Likely species from MycoMap Vision/);
  assert.match(h, /From your 3 photos/);
});

test("a find that may not be a fungus shows what iNaturalist says it is", () => {
  const nf = { share: 92, label: "iNaturalist suggests this may not be a fungus \u00b7 92%" };
  const h = html(createElement(InatSecondOpinion, { view: view({ full: FULL, not_fungus: {
    ...nf, named: { name: "Quercus", rank: "genus", score: 88, label: "iNaturalist suggests \u00b7 88%" } } }) }));
  assert.match(h, /Second opinion from iNaturalist/);
  assert.match(h, /Quercus<\/span>.*iNaturalist suggests · 88%.*May not be a fungus/);
  assert.doesNotMatch(h, /this may not be a fungus/);
  assert.doesNotMatch(h, /text-inat-quiet/);
  // Without a name, the warning as it was.
  assert.match(html(createElement(InatSecondOpinion, { view: view({ not_fungus: nf }) })), /this may not be a fungus · 92%/);
});

test("a member without iNaturalist connected sees how to connect it, with a way to close it", () => {
  const h = html(createElement(InatSuggestions, { initial: view({ connect: "none" }) }), { id: "m1", name: "A" });
  assert.match(h, /Connect iNaturalist for a second opinion/);
  assert.match(h, /aria-label="Hide this note"/);
  assert.doesNotMatch(h, /section-inat-suggestions/);
});

test("the connect link opens in a new tab, so the answer stays on screen", () => {
  const h = html(createElement(ConnectNote, { why: "sign_in_only", onClose: () => {} }));
  assert.match(h, /target="_blank"/);
  assert.match(h, /for sign-in only/);
});

test("nothing is shown when the server sends nothing", () => {
  assert.equal(html(createElement(InatSuggestions, { initial: null })), "");
});
