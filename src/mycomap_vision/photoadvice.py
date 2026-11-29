"""When an answer should ask for more photos first (Steve, 2026-11-29).

On 50 records DNA-validated after v2's cut, one photo named the species about half the time
and several about two thirds; on one photo, an answer at 90% or more was right 95% of the
time and one below it was not to be relied on. A habitat photo alone named almost nothing.

`photo_request` is the answer's top-level request, shown at the top of the answer box (not
among the hints):
  one_photo     one photo answered and no species at ONE_PHOTO_SPECIES_MIN or more
  habitat_only  every photo that answered is a habitat photo (photo types), however many
None otherwise.
"""

from __future__ import annotations

from .settled import ONE_PHOTO_SPECIES_MIN

ONE_PHOTO_TEXT = ("One photo isn't enough to be sure: add the cap from above, the underside "
                  "(gills, pores or teeth) and the stem.")
HABITAT_TEXT = ("These photos show the place more than the fungus: add the cap from above, the "
                "underside (gills, pores or teeth) and the stem, close up.")
# improvement_hints' own one-photo line, dropped when the request says it at the top.
ONE_PHOTO_HINT_START = "Add more photos:"


def photo_request(n_photos: int | None, ranks: dict | None, types: list[str | None] | None = None
                  ) -> dict | None:
    """The request for this answer, or None. `types`: the answered photos' photo types."""
    kinds = [t for t in (types or []) if t]
    if kinds and len(kinds) == (n_photos or len(kinds)) and all(t == "habitat" for t in kinds):
        return {"why": "habitat_only", "text": HABITAT_TEXT}
    if n_photos == 1:
        species = (ranks or {}).get("species") or []
        top = species[0].get("confidence") if species else None
        if top is None or top < ONE_PHOTO_SPECIES_MIN:
            return {"why": "one_photo", "text": ONE_PHOTO_TEXT}
    return None


def without_repeat(hints: list[str], request: dict | None) -> list[str]:
    """The hints, less the one-photo line when the request already says it."""
    if not request:
        return hints
    return [h for h in hints if not h.startswith(ONE_PHOTO_HINT_START)]
