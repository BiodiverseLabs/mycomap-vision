// iNaturalist's second opinion right under Vision's answer, in its card (Steve, 2026-12-15),
// and the note that offers the connection to members without one.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ConnectNote, InatSecondOpinion, InatSuggestions } from "./InatSuggestions";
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
  assert.doesNotMatch(h, /text-inat-nothing-new/);
});

test("with no new name, the section says so beside the full response", () => {
  const h = html(createElement(InatSecondOpinion, { view: view({ full: FULL }) }));
  assert.match(h, /No confident fungus name that MycoMap Vision didn&#x27;t already give/);
  assert.match(h, /Full iNaturalist response/);
});

test("a not-a-fungus warning is never followed by 'no confident fungus name'", () => {
  const h = html(createElement(InatSecondOpinion, {
    view: view({ not_fungus: { share: 92, label: "iNaturalist suggests this may not be a fungus \u00b7 92%" }, full: FULL }) }));
  assert.match(h, /may not be a fungus/);
  assert.doesNotMatch(h, /text-inat-nothing-new/);
});

test("when Vision failed, the section never says Vision gave a name", () => {
  const h = html(createElement(InatSecondOpinion, { view: view({ full: FULL }), visionFailed: true }));
  assert.match(h, /No confident fungus name\./);
  assert.doesNotMatch(h, /Vision didn/);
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
