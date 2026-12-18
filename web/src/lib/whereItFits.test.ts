import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { PAGE_PHOTOS, pageImages, pageProblems, withImageUrls } from "./whereItFits";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "pages", "whereItFits");
const PAGE = readFileSync(join(DIR, "page.html"), "utf8");

test("the public page carries no script, private link, old-site mention or draft tag", () => {
  assert.deepEqual(pageProblems(PAGE), []);
});

test("every photo on the page is Creative Commons and credited by name", () => {
  const shown = pageImages(PAGE);
  assert.equal(shown.length, 8);
  for (const file of shown) {
    assert.ok(PAGE_PHOTOS[file], file);
    assert.ok(PAGE.includes(PAGE_PHOTOS[file].credit), `${file}: credit`);
    assert.ok(PAGE.includes(PAGE_PHOTOS[file].licence), `${file}: licence`);
  }
});

test("every image the page names ships beside it, and nothing unnamed does", () => {
  const files = readdirSync(DIR).filter((f) => f.endsWith(".jpg")).sort();
  assert.deepEqual(files, [...new Set(pageImages(PAGE))].sort());
});

test("an uncredited or all-rights-reserved photo is caught", () => {
  assert.match(pageProblems('<img src="img/new.jpg">').join(), /no licence on record/);
  const noCredit = '<img src="img/feat-boletus.jpg">';
  assert.match(pageProblems(noCredit).join(), /no credit/);
  assert.match(pageProblems('<a href="https://claude.ai/artifact/x">x</a>').join(), /claude\.ai/);
  assert.match(pageProblems("<script>alert(1)</script>").join(), /script/);
  assert.match(pageProblems('<img src="x" onerror="alert(1)">').join(), /event handler/);
});

test("images take their built address; one with no address is dropped, not left broken", () => {
  const html = '<figure><img src="img/a.jpg" alt="a"></figure><figure><img src="img/b.jpg" alt="b"></figure>';
  const out = withImageUrls(html, { "a.jpg": "/assets/a-123.jpg" });
  assert.equal(out, '<figure><img src="/assets/a-123.jpg" alt="a"></figure>');
});

test("the page's charts are drawn in the page, not by a script", () => {
  assert.match(PAGE, /<div class="bars" id="bars"><div class="bar">/);
  assert.match(PAGE, /<div class="groups" id="groups"><div class="g">/);
});
