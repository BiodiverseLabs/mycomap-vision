import { test } from "node:test";
import assert from "node:assert/strict";

import type { FindGate, OtherLife, PhotoResult } from "./api";
import { gateBanner, WHAT_NEXT, whatNext } from "./gate";
import {
  called, ecologyLine, ecologyPhotos, ecologyShort, kindLabel, LIFE_FOOTNOTE, LIFE_NEXT, LIFE_TITLE, lifeHint, lifeInat,
  findContextShown, lifeInatLine, lifeOthers, lifeSpecies, lifeSureAbove, otherLifeForInat, otherLifeShown, recordsNote,
} from "./otherLife";

const s = (name: string, kind = "plant", common: string | null = null, there: boolean | null = true) =>
  ({ name, common_name: common, kind, recorded_there: there });
const gate = (verdict: FindGate["verdict"], looks_like: string | null = null): FindGate =>
  ({ verdict, message: null, looks_like, left_out: [], photos: [] });

const BINDWEED: OtherLife = {
  answer: { rank: "genus", name: "Calystegia", common_name: "intermediate morning-glories", kind: "plant" },
  likely_genus: { name: "Calystegia", common_name: "intermediate morning-glories", sure: true },
  suggestions: [s("Calystegia sepium", "plant", "hedge bindweed"), s("Convolvulus arvensis", "plant", "field bindweed", false)],
  summary: "", region: "OH",
};
const SPIDER: OtherLife = {
  answer: { rank: "species", name: "Pholcus opilionoides", common_name: "harvestman cellar spider", kind: "spider" },
  likely_genus: { name: "Pholcus", common_name: "cellar spiders", sure: true },
  suggestions: [s("Pholcus opilionoides", "spider"), s("Pholcus phalangioides", "spider", "skull spider")],
  summary: "", region: null,
};
const MILDEW: OtherLife = {
  answer: null, likely_genus: { name: "Rubus", common_name: "brambles", sure: false },
  suggestions: [s("Sawadaea bicornis", "fungus"), s("Rubus ursinus", "plant"), s("Podosphaera rubi-spectabilis", "fungus")],
  summary: "", region: "BC",
};
const LICHEN: OtherLife = {
  answer: { rank: "class", name: "Lecanoromycetes", common_name: "common lichens", kind: "lichen" },
  likely_genus: { name: "Lecanora", common_name: "rim lichens", sure: false },
  suggestions: [s("Lecanora caesiorubella", "lichen")], summary: "", region: null,
};

test("the label never calls the general answer MycoMap Vision's", () => {
  assert.equal(LIFE_TITLE, "Not a fungus? Likely genus");
  assert.doesNotMatch(LIFE_TITLE, /MycoMap/);
});

test("the general answer shows where no photo shows a fungus, a slime mould, or the gate is unsure", () => {
  assert.equal(otherLifeShown({ gate: gate("not_fungus"), other_life: BINDWEED }), BINDWEED);
  assert.equal(otherLifeShown({ gate: gate("unsure", "slime"), other_life: BINDWEED }), BINDWEED);
  assert.equal(otherLifeShown({ gate: gate("fungus"), other_life: BINDWEED }), null);
  assert.equal(otherLifeShown({ gate: gate("unsure"), other_life: BINDWEED }), BINDWEED);
  assert.equal(otherLifeShown({ gate: gate("not_fungus"), other_life: null }), null);
  assert.equal(otherLifeShown({ gate: null, other_life: BINDWEED }), null);
});

test("the species line is given only when the species is sure", () => {
  assert.equal(lifeSpecies(SPIDER)?.name, "Pholcus opilionoides");
  assert.equal(lifeSpecies(BINDWEED), null);
  assert.deepEqual(lifeOthers(SPIDER).map((x) => x.name), ["Pholcus phalangioides"], "not listed twice");
  assert.equal(lifeOthers(BINDWEED).length, 2);
});

test("a rank above the genus is said when only it is sure", () => {
  assert.deepEqual(lifeSureAbove(LICHEN), { rank: "class", text: "Lecanoromycetes (common lichens)" });
  assert.equal(lifeSureAbove(BINDWEED), null);
  assert.equal(lifeSureAbove(SPIDER), null);
});

test("what it is goes by the answer, else by the likely genus, not by fungi leading the list", () => {
  assert.equal(kindLabel(SPIDER), "A spider");
  assert.equal(kindLabel(MILDEW), "A plant", "a mildew's leaf is a bramble");
  assert.equal(kindLabel({ ...MILDEW, likely_genus: null }), "Possibly a fungus");
});

test("fungi among the names ask for a photo of just the fungus", () => {
  assert.match(lifeHint(MILDEW)!, /^Two of these names are fungi/);
  assert.match(lifeHint(MILDEW)!, /close, sharp photo of just the fungus/);
  assert.equal(lifeHint(BINDWEED), null);
  const fungus = { ...BINDWEED, answer: { ...BINDWEED.answer!, kind: "fungus" } };
  assert.match(lifeHint(fungus)!, /general model reads a fungus/);
});

test("few records are noted only with a place", () => {
  assert.equal(recordsNote({ recorded_there: false }, "OH"), "few records in OH");
  assert.equal(recordsNote({ recorded_there: true }, "OH"), null);
  assert.equal(recordsNote({ recorded_there: null }, null), null);
  assert.equal(called({ name: "Rubus", common_name: "brambles" }), "Rubus (brambles)");
});

// --- iNaturalist beside it --------------------------------------------------------------------

const view = (named: { name: string; rank: string; score: number | null } | null, lines: { name: string; rank: string }[] = []) => ({
  lines: lines.map((l, i) => ({ taxon_id: i + 1, name: l.name, rank: l.rank, score: 80, label: "iNaturalist suggests · 80%" })),
  not_fungus: named ? { share: 95, label: "x", named: { ...named, label: `iNaturalist suggests · ${named.score}%` } } : null,
  given: [], full: null,
}) as any;

test("iNaturalist naming the same species or genus is one quiet line", () => {
  const sp = lifeInat(view({ name: "Pholcus opilionoides", rank: "species", score: 96 }), SPIDER)!;
  assert.deepEqual(sp, { kind: "agrees", rank: "species", name: "Pholcus opilionoides", score: 96 });
  assert.deepEqual(lifeInatLine(sp), { lead: "iNaturalist agrees", species: null, score: " · 96%" });
  const g = lifeInat(view({ name: "Calystegia sepium", rank: "species", score: 93 }), BINDWEED)!;
  assert.deepEqual(lifeInatLine(g), { lead: "iNaturalist agrees and suggests", species: "Calystegia sepium", score: " · 93%" });
  const genusOnly = lifeInat(view({ name: "Calystegia", rank: "genus", score: 90 }), BINDWEED)!;
  assert.equal(lifeInatLine(genusOnly)?.lead, "iNaturalist agrees on the genus");
});

test("another name from iNaturalist gets its heading; a mildew's fungus too", () => {
  const other = lifeInat(view({ name: "Podosphaera", rank: "genus", score: 84 }), MILDEW)!;
  assert.equal(other.kind, "differs");
  assert.equal(lifeInatLine(other), null, "not a quiet line");
  assert.equal(lifeInat(view(null, [{ name: "Ipomoea", rank: "genus" }]), BINDWEED)?.kind, "differs");
});

test("iNaturalist with no name isn't sure; nothing is said before it answers", () => {
  assert.deepEqual(lifeInat(view(null), BINDWEED), { kind: "unsure" });
  assert.equal(lifeInatLine({ kind: "unsure" })?.lead, "iNaturalist isn't sure of a name");
  assert.equal(lifeInat({ pending: true, ref: "x" }, BINDWEED), null);
  assert.equal(lifeInat(null, BINDWEED), null);
});

test("iNaturalist is compared with the general names except on an unsure find", () => {
  assert.equal(otherLifeForInat({ gate: gate("not_fungus"), other_life: BINDWEED }), BINDWEED);
  assert.equal(otherLifeForInat({ gate: gate("unsure", "slime"), other_life: BINDWEED }), BINDWEED);
  assert.equal(otherLifeForInat({ gate: gate("unsure"), other_life: BINDWEED }), null);
  assert.equal(otherLifeForInat({ gate: gate("fungus"), other_life: BINDWEED }), null);
});

test("an unsure find the general names call a plant, moss or animal shows no record-firsts panel", () => {
  const MOSS: OtherLife = { ...BINDWEED, answer: { rank: "species", name: "Leucobryum glaucum", common_name: "Pincushion Moss", kind: "moss_or_liverwort" } };
  assert.equal(findContextShown({ gate: gate("unsure"), other_life: MOSS }), false);
  assert.equal(findContextShown({ gate: gate("unsure"), other_life: SPIDER }), false);
  assert.equal(findContextShown({ gate: gate("unsure", "slime"), other_life: BINDWEED }), false);
  // The general names read the photos as a fungus, or give none: the panel stays.
  const FUNGUS: OtherLife = { ...BINDWEED, answer: { rank: "genus", name: "Amanita", common_name: null, kind: "fungus" } };
  assert.equal(findContextShown({ gate: gate("unsure", "slime"), other_life: FUNGUS }), true);
  assert.equal(findContextShown({ gate: gate("unsure"), other_life: null }), true);
  // A fungus find keeps it whatever the general names say.
  assert.equal(findContextShown({ gate: gate("fungus"), other_life: BINDWEED }), true);
  assert.equal(findContextShown({ gate: null, other_life: null }), true);
});

// --- the notice and next steps -----------------------------------------------------------------

test("with general names below it, the notice leads into them", () => {
  const plain = gateBanner({ gate: gate("not_fungus") })!;
  const led = gateBanner({ gate: gate("not_fungus"), other_life: BINDWEED })!;
  assert.match(plain.body, /no name and no chance/);
  assert.match(led.body, /Below is what a general model of living things makes/);
  assert.match(led.body, /gives no fungus name/);
  const slime = gateBanner({ gate: gate("unsure", "slime"), other_life: BINDWEED })!;
  assert.match(slime.body, /then MycoMap's closest DNA-verified look-alikes/);
  const unsure = gateBanner({ gate: gate("unsure"), other_life: BINDWEED })!;
  assert.equal(unsure.verdict, "unsure");
  assert.match(unsure.body, /general model of living things makes of these photos, then MycoMap's closest/);
  assert.match(gateBanner({ gate: gate("unsure") })!.body, /^No chance is stated/);
});

test("next steps under general names: compare on iNaturalist, or start over", () => {
  assert.equal(whatNext([{ gate: gate("not_fungus"), other_life: BINDWEED }]), LIFE_NEXT);
  assert.equal(whatNext([{ gate: gate("not_fungus") }]), WHAT_NEXT.not_fungus);
  assert.equal(whatNext([{ gate: gate("fungus"), other_life: BINDWEED }]), WHAT_NEXT.fungus);
  // Unsure keeps its own steps: check it's a fungus first.
  assert.equal(whatNext([{ gate: gate("unsure"), other_life: BINDWEED }]), WHAT_NEXT.unsure);
});

// --- Ecology notes ---------------------------------------------------------------------------

const photo = (i: number, ecology: PhotoResult["ecology"] = null) =>
  ({ photo: i, ranks: { family: [], genus: [], species: [] }, overall_top: { family: null, genus: null, species: null },
     specimens: [], ecology }) as PhotoResult;
const BEECH = { kind: "plant", genus: { name: "Fagus", common_name: "beeches" },
                species: { name: "Fagus grandifolia", common_name: "American beech" } };

test("an Ecology note names the photo, the genus and the species when sure", () => {
  assert.equal(ecologyLine(photo(2, BEECH)), "Photo 3 looks like Fagus (beeches), likely American beech (Fagus grandifolia).");
  assert.equal(ecologyLine(photo(0, { ...BEECH, species: null })), "Photo 1 looks like Fagus (beeches).");
  assert.equal(ecologyShort(photo(2, BEECH)), "beeches");
  assert.equal(ecologyShort(photo(2, { ...BEECH, genus: { name: "Fagus", common_name: null } })), "Fagus");
  assert.equal(ecologyLine(photo(1)), null);
});

test("only the photos with a note are listed, and none for a find with no fungus", () => {
  const per_photo = [photo(0), photo(1), photo(2, BEECH)];
  assert.deepEqual(ecologyPhotos({ per_photo, gate: gate("fungus") }).map((p) => p.photo), [2]);
  assert.deepEqual(ecologyPhotos({ per_photo, gate: gate("not_fungus") }), []);
});

test("the general answer's own words never name the model underneath", async () => {
  const { readFileSync } = await import("node:fs");
  const text = [LIFE_TITLE, LIFE_FOOTNOTE, JSON.stringify(LIFE_NEXT),
                readFileSync(new URL("../components/OtherLife.tsx", import.meta.url), "utf-8")].join("\n");
  assert.doesNotMatch(text, /bioclip|fine-?tun/i);
});
