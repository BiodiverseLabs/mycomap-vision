import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { PAGE_PHOTOS, pageImages, pageProblems } from "./whereItFits";
import { WhereItFits } from "../pages/whereItFits/Body";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "pages", "whereItFits");
const FILES = readdirSync(DIR).filter((f) => f.endsWith(".jpg")).sort();
const page = (urls: Record<string, string>) => renderToStaticMarkup(createElement(WhereItFits, { urls }));
/** Every photo at a stand-in address, so the rendered page names each by file. */
const PAGE = page(Object.fromEntries(FILES.map((f) => [f, `img/${f}`])));

test("the public page carries no script, private link, old-site mention or draft tag", () => {
  assert.deepEqual(pageProblems(PAGE), []);
});

test("every photo on the page is Creative Commons and credited by name, with its licence", () => {
  const shown = pageImages(PAGE);
  assert.equal(shown.length, 8);
  for (const file of shown) {
    const p = PAGE_PHOTOS[file];
    assert.ok(p, file);
    assert.ok(PAGE.includes(`${p.credit}, ${p.licence}`), `${file}: credit and licence beside it`);
    assert.ok(PAGE.includes(`https://www.inaturalist.org/photos/${p.photoId}`), `${file}: links to its photo`);
  }
});

test("every image the page shows ships beside it, and nothing unshown does", () => {
  assert.deepEqual(FILES, [...new Set(pageImages(PAGE))].sort());
  assert.deepEqual(Object.keys(PAGE_PHOTOS).sort(), FILES);
});

test("a photo with no built address is left out, never shown as a broken image", () => {
  const html = page({ "feat-boletus.jpg": "img/feat-boletus.jpg" });
  assert.deepEqual(pageImages(html), ["feat-boletus.jpg"]);
  assert.equal(html.match(/<img\b/g)?.length, 1, "one image, no empty frames");
  assert.doesNotMatch(html, /src=""/);
});

test("an uncredited or unlisted photo, a script or a private link is caught", () => {
  assert.match(pageProblems('<img src="img/new.jpg">').join(), /no licence on record/);
  assert.match(pageProblems('<img src="img/feat-boletus.jpg">').join(), /no credit/);
  assert.match(pageProblems('<a href="https://claude.ai/artifact/x">x</a>').join(), /claude\.ai/);
  assert.match(pageProblems("<script>alert(1)</script>").join(), /script/);
  assert.match(pageProblems('<img src="x" onerror="alert(1)">').join(), /event handler/);
});

test("the page is built from the site's explainer sections, with its charts drawn in place", () => {
  for (const id of ["section-collect", "section-goal", "section-jobs", "section-loop", "section-sees",
                    "section-features-to-vision", "section-vision-to-features", "section-rounds",
                    "section-principles", "section-status"]) {
    assert.match(PAGE, new RegExp(`data-testid="${id}"`), id);
  }
  for (const id of ["bars-share", "bars-blur", "bars-features", "bars-marked", "bars-tree"]) {
    assert.match(PAGE, new RegExp(`data-testid="${id}"`), id);
  }
  assert.match(PAGE, /max-w-\[1080px\]/, "the site's page width");
});
