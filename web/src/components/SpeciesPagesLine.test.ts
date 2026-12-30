import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { speciesPageLinks, type SpeciesPages } from "@/lib/speciesPages";
import { SpeciesPagesView } from "./SpeciesPagesLine";

const PAGES: Record<string, SpeciesPages> = {
  "Amanita muscaria": { library: "https://library.mycomap.org/names/1", atlas: "https://atlas.mycomap.org/taxa/Amanita%20muscaria" },
  "Amanita x": { atlas: "javascript:alert(1)" },
  Amanita: { atlas: "https://atlas.mycomap.org/taxa/Amanita" },
};
const html = (rank: string, name: string, pages: Record<string, SpeciesPages> | undefined = PAGES) =>
  renderToStaticMarkup(createElement(SpeciesPagesView, { links: speciesPageLinks(pages, { rank, name }) }));

test("a species in the answer links to the pages it has elsewhere on MycoMap, and names no others", () => {
  const line = html("species", "Amanita muscaria");
  assert.equal(line.replace(/<[^>]+>/g, ""), "Habitat map · Original description");
  assert.match(line, /href="https:\/\/atlas\.mycomap\.org\/taxa\/Amanita%20muscaria"/);
});

test("nothing shows before the answer comes, for a genus, for an unknown species or for a bad address", () => {
  assert.equal(renderToStaticMarkup(createElement(SpeciesPagesView, { links: speciesPageLinks(undefined, { rank: "species", name: "Amanita muscaria" }) })), "");
  assert.equal(html("genus", "Amanita"), "");
  assert.equal(html("species", "Amanita y"), "");
  assert.equal(html("species", "Amanita x"), "");
  assert.equal(html("species", "constructor"), "");
});
