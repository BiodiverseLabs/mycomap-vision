// "Where Vision fits" (Steve, 2026-12-18): why Vision exists beyond naming a photo. It is
// also the field app's collect-or-skip call, one line of evidence in a DNA-first taxonomy, and
// half of a loop with the Features model. The page is built from the site's explainer pieces
// (pages/whereItFits/Body.tsx); this module holds the photos it shows and the rules it keeps.

export const WHERE_IT_FITS_PATH = "/where-it-fits";
export const WHERE_IT_FITS_TITLE = "Where MycoMap Vision fits";

/** Every photo the page shows, with its licence. Only Creative Commons photos may be shown
 *  publicly (identify.SHOWN_LICENSES: "open" and "nc"); each is credited on the page. */
export const PAGE_PHOTOS: Record<string, { photoId: number; species: string; credit: string; licence: string; alt: string }> = {
  "att-222661230.jpg": { photoId: 222661230, species: "Pluteus deceptivus", credit: "Stephen Russell", licence: "CC BY-NC", alt: "Pluteus deceptivus on a ruler, and Vision's map: brightest on the gills and cap, not the stem or ruler" },
  "att-23872818.jpg": { photoId: 23872818, species: "Entoloma setastipes", credit: "Stephen Russell", licence: "CC BY-NC", alt: "Entoloma setastipes on a field slip, and Vision's map: bright on the cap, dark on the printed numbers" },
  "att-554818809.jpg": { photoId: 554818809, species: "Pluteus longistriatus", credit: "Robert Bosiljevac", licence: "CC BY-NC", alt: "Pluteus longistriatus in a field slip bag, and Vision's map: bright on the mushroom only" },
  "feat-laccaria.jpg": { photoId: 442620353, species: "Laccaria amethystina", credit: "Dwayne Sabine", licence: "CC BY-NC", alt: "Laccaria amethystina, and the Features model's map: caps red, gills blue, stems green" },
  "feat-amanita.jpg": { photoId: 441442382, species: "Amanita amerivirosa", credit: "Matthew Rozanoff", licence: "CC BY", alt: "Amanita amerivirosa, and the Features model's map: cap and stem colored, a few base squares at the bottom" },
  "feat-daedaleopsis.jpg": { photoId: 439901558, species: "Daedaleopsis confragosa", credit: "Leanne Stacy Reitan", licence: "CC0", alt: "Daedaleopsis confragosa, and the Features model's map: the whole pore surface colored as pores" },
  "feat-boletus.jpg": { photoId: 602608877, species: "Boletus edulis", credit: "Elora", licence: "CC BY-NC", alt: "Boletus edulis, and the Features model's map: cap and pores right, but the stem also colored as pores" },
  "feat-lycoperdon.jpg": { photoId: 572968914, species: "Lycoperdon perlatum", credit: "Kevin Halgren", licence: "CC BY-NC", alt: "Lycoperdon perlatum puffballs, and the Features model's map: colored as spore surface and stem" },
};

export const SHOWABLE_LICENCES = new Set(["CC0", "CC BY", "CC BY-NC", "CC BY-SA", "CC BY-NC-SA"]);

const IMG_SRC = /src="img\/([^"]+)"/g;

/** The images a rendered page names (`src="img/<file>"` in tests), in order. */
export function pageImages(html: string): string[] {
  return [...html.matchAll(IMG_SRC)].map((m) => m[1]);
}


/** What a public page must never carry: private links, the old site, a script. */
export function pageProblems(html: string): string[] {
  const out: string[] = [];
  if (/<script\b/i.test(html)) out.push("a <script> tag");
  if (/\son[a-z]+\s*=/i.test(html)) out.push("an inline event handler");
  if (/claude\.ai/i.test(html)) out.push("a private claude.ai link");
  if (/mycomap\.com/i.test(html)) out.push("a mycomap.com mention");
  if (/Draft for/i.test(html)) out.push("the draft tag");
  for (const file of pageImages(html)) {
    const p = PAGE_PHOTOS[file];
    if (!p) out.push(`an image with no licence on record: ${file}`);
    else if (!SHOWABLE_LICENCES.has(p.licence)) out.push(`a photo that may not be shown: ${file}`);
    else if (!html.includes(p.credit)) out.push(`a photo with no credit: ${file}`);
  }
  return out;
}
