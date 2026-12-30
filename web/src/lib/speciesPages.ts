/**
 * A species' pages on MycoMap's other sites, as small links under its name in the answer
 * (GET /api/runs/{id}/elsewhere, species_links.py). Pure helper; the line is
 * components/SpeciesPagesLine.tsx.
 */

export interface SpeciesPages { atlas?: string; datamine?: string; library?: string }

const TEXT: [keyof SpeciesPages, string][] = [
  ["atlas", "Habitat map"], ["datamine", "DNA finds"], ["library", "Original description"],
];

/** The links to show for one name, in a fixed order: https addresses only, none for a genus. */
export function speciesPageLinks(pages: Record<string, SpeciesPages> | undefined, n: { rank: string; name: string }) {
  const own = n.rank === "species" && pages && Object.hasOwn(pages, n.name) ? pages[n.name] : {};
  return TEXT.flatMap(([site, text]) => {
    const url = own[site];
    return typeof url === "string" && url.startsWith("https://") ? [{ site, text, url }] : [];
  });
}
