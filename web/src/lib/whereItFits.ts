// "Where Vision fits" (Steve, 2026-12-18): why Vision exists beyond naming a photo. It is
// also the field app's collect-or-skip call, one line of evidence in a DNA-first taxonomy, and
// half of a loop with the Features model. The page is a fixed, hand-written fragment
// (pages/whereItFits/page.html); this module holds the rules it must keep.

export const WHERE_IT_FITS_PATH = "/where-it-fits";
export const WHERE_IT_FITS_TITLE = "Where MycoMap Vision fits";

/** Every photo the page shows, with its licence. Only Creative Commons photos may be shown
 *  publicly (identify.SHOWN_LICENSES: "open" and "nc"); each is credited on the page. */
export const PAGE_PHOTOS: Record<string, { photoId: number; species: string; credit: string; licence: string }> = {
  "att-222661230.jpg": { photoId: 222661230, species: "Pluteus deceptivus", credit: "Stephen Russell", licence: "CC BY-NC" },
  "att-23872818.jpg": { photoId: 23872818, species: "Entoloma setastipes", credit: "Stephen Russell", licence: "CC BY-NC" },
  "att-554818809.jpg": { photoId: 554818809, species: "Pluteus longistriatus", credit: "Robert Bosiljevac", licence: "CC BY-NC" },
  "feat-laccaria.jpg": { photoId: 442620353, species: "Laccaria amethystina", credit: "Dwayne Sabine", licence: "CC BY-NC" },
  "feat-amanita.jpg": { photoId: 441442382, species: "Amanita amerivirosa", credit: "Matthew Rozanoff", licence: "CC BY" },
  "feat-daedaleopsis.jpg": { photoId: 439901558, species: "Daedaleopsis confragosa", credit: "Leanne Stacy Reitan", licence: "CC0" },
  "feat-boletus.jpg": { photoId: 602608877, species: "Boletus edulis", credit: "Elora", licence: "CC BY-NC" },
  "feat-lycoperdon.jpg": { photoId: 572968914, species: "Lycoperdon perlatum", credit: "Kevin Halgren", licence: "CC BY-NC" },
};

export const SHOWABLE_LICENCES = new Set(["CC0", "CC BY", "CC BY-NC", "CC BY-SA", "CC BY-NC-SA"]);

const IMG_SRC = /src="img\/([^"]+)"/g;

/** The images the fragment names, in order. */
export function pageImages(html: string): string[] {
  return [...html.matchAll(IMG_SRC)].map((m) => m[1]);
}

/** The fragment with each `img/<file>` swapped for the built file's address. A file with no
 *  built address is left out (its <img> dropped), never pointed at a path that 404s. */
export function withImageUrls(html: string, urls: Record<string, string>): string {
  return html
    .replace(/<img\b[^>]*src="img\/([^"]+)"[^>]*>/g, (tag, file: string) =>
      urls[file] ? tag.replace(`src="img/${file}"`, `src="${urls[file]}"`) : "")
    .replace(/<figure>\s*<\/figure>/g, "");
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
