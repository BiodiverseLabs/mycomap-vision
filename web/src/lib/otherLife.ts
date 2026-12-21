// Names for finds that aren't fungi (Steve, 2026-12-17): when no photo of a find shows a
// fungus, or it looks like a slime mould, the server adds what BioCLIP 2.5's own reading of the
// photos makes of them (`other_life`, life.py), and in a fungus find a photo left out as no
// fungus (the host tree, the moss) gets an Ecology note. Never called MycoMap Vision, never a
// percentage: the general model's chances ran too high when measured.

import type { IdentifyResult, LifeName, OtherLife, PhotoResult } from "./api";
import type { InatView } from "./inatSuggestions";

/** The label above the genus (Steve, 2026-12-17: "Not a fungus? Likely genus"). */
export const LIFE_TITLE = "Not a fungus? Likely genus";

/** The footnote under the general answer. */
export const LIFE_FOOTNOTE =
  "From a public model of all living things, not MycoMap's DNA-trained model. No " +
  "chance is stated: about 1 species in 10 it names is wrong. US and Canada species only.";

const genusOf = (name: string) => name.trim().split(/\s+/)[0].toLowerCase();

const KIND: Record<string, string> = {
  plant: "A plant", moss_or_liverwort: "A moss or liverwort", lichen: "A lichen",
  fungus: "Possibly a fungus", slime_mold: "A slime mould", insect: "An insect", spider: "A spider",
  animal: "An animal", other: "Another living thing",
};

/** What the find is: the answer's kind, else that of the likeliest suggestion in the likely
 *  genus (a mildew's leaf is a plant though fungi lead the list), else the likeliest one's. */
export function lifeKind(life: OtherLife): string {
  const genus = life.likely_genus?.name.toLowerCase();
  const inGenus = genus ? life.suggestions.find((s) => genusOf(s.name) === genus) : undefined;
  return life.answer?.kind ?? inGenus?.kind ?? life.suggestions[0]?.kind ?? "other";
}

/** "A plant" */
export function kindLabel(life: OtherLife): string {
  return KIND[lifeKind(life)] ?? KIND.other;
}

/** "Calystegia (intermediate morning-glories)" */
export function called(n: Pick<LifeName, "name" | "common_name">): string {
  return n.common_name ? `${n.name} (${n.common_name})` : n.name;
}

/** The general answer, shown where the gate found no fungus, a slime mould, or wasn't sure
 *  (the server leaves it out of an unsure find it reads as a fungus; Steve, 2026-12-20). */
export function otherLifeShown(r: Pick<IdentifyResult, "gate" | "other_life">): OtherLife | null {
  const g = r.gate;
  if (!r.other_life || !g) return null;
  return g.verdict === "not_fungus" || g.verdict === "unsure" || g.looks_like === "slime"
    ? r.other_life : null;
}

/** The general answer iNaturalist's suggestions are compared with: not on an unsure find, where
 *  MycoMap's look-alikes stay the answer they are compared with. */
export function otherLifeForInat(r: Pick<IdentifyResult, "gate" | "other_life">): OtherLife | null {
  const life = otherLifeShown(r);
  return life && r.gate?.verdict === "unsure" && r.gate.looks_like !== "slime" ? null : life;
}

/** Whether the find's context panel (which number record the top fungus would be, the runner-up,
 *  the collection recommendation) shows: not on an unsure find the general names call something
 *  other than a fungus, where every line of it is about a fungus the photos don't show
 *  (Steve, 2026-12-21). */
export function findContextShown(r: Pick<IdentifyResult, "gate" | "other_life">): boolean {
  const life = otherLifeShown(r);
  return !(life && r.gate?.verdict === "unsure" && lifeKind(life) !== "fungus");
}

/** The species line: only when the general model is sure of the species. */
export function lifeSpecies(life: OtherLife): LifeName | null {
  return life.answer?.rank === "species" ? life.answer : null;
}

/** "sure only of the class Lecanoromycetes (common lichens)": a rank above genus that is sure
 *  while the genus isn't. */
export function lifeSureAbove(life: OtherLife): { rank: string; text: string } | null {
  const a = life.answer;
  if (!a || a.rank === "species" || a.rank === "genus") return null;
  return { rank: a.rank, text: called(a) };
}

/** The suggestions to list under the answer: the species line's own name left out. */
export function lifeOthers(life: OtherLife): OtherLife["suggestions"] {
  const species = lifeSpecies(life)?.name;
  return life.suggestions.filter((s) => s.name !== species);
}

/** The hint when fungi are among the names (a mildew or rust on a leaf names the leaf), or
 *  when the general model itself reads a fungus. */
export function lifeHint(life: OtherLife): string | null {
  const fungi = life.suggestions.filter((s) => s.kind === "fungus").length;
  if (lifeKind(life) === "fungus") {
    return "The general model reads a fungus here. Try clear, close photos of the cap from above, " +
      "the underside and the stem: MycoMap Vision may then name it.";
  }
  if (fungi === 0) return null;
  return `${fungi === 1 ? "One of these names is a fungus" : `${spell(fungi)} of these names are fungi`} ` +
    "that grow on plants. If you photographed a mildew, rust or other fungus on this plant, a close, " +
    "sharp photo of just the fungus may get an answer from MycoMap Vision.";
}

function spell(n: number): string {
  return ["No", "One", "Two", "Three", "Four", "Five"][n] ?? String(n);
}

/** "few records in OH" beside a suggestion not recorded there; null without a place. */
export function recordsNote(s: { recorded_there: boolean | null }, region: string | null): string | null {
  return region && s.recorded_there === false ? `few records in ${region}` : null;
}

/** The page's next steps under a general answer. */
export const LIFE_NEXT = {
  title: "What next",
  steps: [
    "Compare with photos of the names above on iNaturalist before you rely on one.",
    "If it is a fungus after all, start over with close photos of the cap from above, the underside and the stem.",
  ],
};

// --- iNaturalist beside the general answer -----------------------------------------------------

export type LifeInat =
  | { kind: "agrees"; rank: "species" | "genus"; name: string; score: number | null }
  | { kind: "differs"; name: string; rank: string; label: string }
  | { kind: "unsure" };

/**
 * How iNaturalist stands beside the general answer. Its own non-fungus name (`not_fungus.named`)
 * is what it says the photos show: the same species or genus is agreement, said in one line;
 * another name gets the heading. A fungus name iNat is sure of (a mildew on the leaf) is shown
 * too. No name at all: it isn't sure. Null while there is nothing to say yet.
 */
export function lifeInat(view: InatView | null | undefined, life: OtherLife): LifeInat | null {
  if (!view || view.pending || view.connect) return null;
  const named = view.not_fungus?.named;
  const species = lifeSpecies(life);
  const genus = life.likely_genus;
  if (named) {
    const key = named.name.trim().toLowerCase();
    if (species && key === species.name.toLowerCase()) {
      return { kind: "agrees", rank: "species", name: named.name, score: named.score };
    }
    if (genus && genusOf(named.name) === genus.name.toLowerCase()) {
      return { kind: "agrees", rank: "genus", name: named.name, score: named.score };
    }
    return { kind: "differs", name: named.name, rank: named.rank, label: named.label };
  }
  const line = view.lines[0];
  if (line) return { kind: "differs", name: line.name, rank: line.rank, label: line.label };
  return { kind: "unsure" };
}

/** The one line for an agreeing or unsure iNaturalist, in parts: the lead, the species it
 *  suggests within the genus (italic) or null, and the score. */
export function lifeInatLine(i: LifeInat): { lead: string; species: string | null; score: string } | null {
  if (i.kind === "unsure") return { lead: "iNaturalist isn't sure of a name", species: null, score: "" };
  if (i.kind !== "agrees") return null;
  const score = i.score == null ? "" : ` · ${Math.round(i.score)}%`;
  if (i.rank === "species") return { lead: "iNaturalist agrees", species: null, score };
  // Agreeing on the genus by naming a species in it: "agrees and suggests Calystegia sepium".
  return i.name.includes(" ")
    ? { lead: "iNaturalist agrees and suggests", species: i.name, score }
    : { lead: "iNaturalist agrees on the genus", species: null, score };
}

// --- Ecology notes ---------------------------------------------------------------------------

/** The photos of a fungus find with an Ecology note, in order. */
export function ecologyPhotos(r: Pick<IdentifyResult, "per_photo" | "gate">): PhotoResult[] {
  if (r.gate && r.gate.verdict === "not_fungus") return [];   // the general answer says it all
  return r.per_photo.filter((p) => p.ecology);
}

/** "Quercus (oaks)" under a photo's tile. */
export function ecologyShort(p: Pick<PhotoResult, "ecology">): string | null {
  return p.ecology ? (p.ecology.genus.common_name ?? p.ecology.genus.name) : null;
}

/** "Ecology note: photo 3 looks like Quercus (oaks), likely white oak (Quercus alba)." */
export function ecologyLine(p: Pick<PhotoResult, "photo" | "ecology">): string | null {
  const e = p.ecology;
  if (!e) return null;
  const species = e.species
    ? `, likely ${e.species.common_name ? `${e.species.common_name} (${e.species.name})` : e.species.name}`
    : "";
  return `Photo ${p.photo + 1} looks like ${called(e.genus)}${species}.`;
}
