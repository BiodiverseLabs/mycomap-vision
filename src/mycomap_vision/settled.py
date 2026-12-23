"""When a rank's top name is settled: the one rule behind the website's answer headline,
the API's `confident` flags and `answer` (apiv1.mark_confident), and the "the genus looks
settled" hint (identify.improvement_hints). web/src/lib/answer.ts holds the same rule for
the page; tests/data/settled_rule_cases.json is the case table both sides are tested on.

A rank's top name is settled when its calibrated chance reaches the rank's bar:

- Species: SPECIES_AT (0.85), and ONE_PHOTO_SPECIES_MIN (0.90) from one photo.
- Genus: GENUS_AT (0.80).
- Family: FAMILY_AT (0.70).

Steve, 2026-12-22: Vision should be right, or stop at the genus. Before that, species and
genus settled at 0.70 (2026-10-11), and a species also settled on its lead over the
runner-up: at 0.50 with the runner-up below 0.20 (2026-10-18), then at any chance with a
30-point lead (2026-12-20), its own genus at 0.70 (2026-12-21).

The mobile app's Vision card ("likely") reads Vision's own `confident`/`answer`, so it
follows. mycomap.org's collection importance rates a find High when Vision isn't sure of its
species, so it reads `rating_species` instead: the species the rule before 2026-12-22 named.
Raising the bar for showing a species then doesn't raise every rating (Steve, 2026-12-22).
A withheld chance (None) is never settled.

One caller keeps the names from before 2026-12-22: a build of the mobile app that doesn't say
it knows this rule (apiv1.ANSWER_RULE_HEADER). Those builds rate a find on the species Vision
names, so for them a species is named on the `rating_species` line and a genus at
OLDER_APP_GENUS_AT (Steve, 2026-12-23). It ends with the last such build in use.
"""

from __future__ import annotations

SPECIES_AT = 0.85             # Steve, 2026-12-22
GENUS_AT = 0.80               # Steve, 2026-12-22
FAMILY_AT = 0.70              # Steve, 2026-10-11
# From one photo a species is settled only at this (Steve, 2026-11-29: on one photo an answer
# at 90% or more was right 95% of the time, one below it often was not).
ONE_PHOTO_SPECIES_MIN = 0.90
SETTLED_AT = {"family": FAMILY_AT, "genus": GENUS_AT, "species": SPECIES_AT}
SETTLED_RANKS = tuple(SETTLED_AT)    # coarse to fine


def settled(rank: str, top: float | None, photos: int | None = None) -> bool:
    """Whether a rank's top name is settled. `top`: its calibrated chance; `photos`: how many
    photos answered (None: not known). From one photo a species needs ONE_PHOTO_SPECIES_MIN."""
    if rank not in SETTLED_AT or top is None:
        return False
    if rank == "species" and photos == 1:
        return top >= ONE_PHOTO_SPECIES_MIN
    return top >= SETTLED_AT[rank]


# The species rule from 2026-12-20/21, kept for ratings only (rating_species).
RATING_SPECIES_AT = 0.70
RATING_LEAD_MIN = 0.30
RATING_LEAD_GENUS_MIN = 0.70
# The genus line from 2026-10-11 to 2026-12-22, for the app's older builds only.
OLDER_APP_GENUS_AT = 0.70
# Chances are floats: 0.62 - 0.32 is 0.2999...; a lead this close to the line counts as on it.
_LEAD_EPS = 1e-9


def _candidates(result: dict, rank: str) -> list[dict]:
    """A rank's names with a chance: the ranking's, then its likely set's."""
    likely = ((result.get("likely") or {}).get(rank) or {}).get("names") or []
    return [c for c in [*((result.get("ranks") or {}).get(rank) or []), *likely]
            if c.get("name") and c.get("confidence") is not None]


def rating_species(result: dict) -> dict | None:
    """The species a rating may count this find as (`{name, confidence}`), or None: the top
    species at RATING_SPECIES_AT, or leading every other by RATING_LEAD_MIN with its own genus
    at RATING_LEAD_GENUS_MIN; ONE_PHOTO_SPECIES_MIN from one photo. As with the answer, only
    when the photos show a fungus, and never a species far from its known records. It is not
    Vision's answer and is never shown as one."""
    gate = result.get("gate")
    if gate is not None and gate.get("verdict") != "fungus":
        return None
    ranked = (result.get("ranks") or {}).get("species") or []
    if not ranked or ranked[0].get("confidence") is None:
        return None
    top, chance = ranked[0], ranked[0]["confidence"]
    if (top.get("place") or {}).get("far_from_known") is True:
        return None
    if result.get("photos") == 1:
        ok = chance >= ONE_PHOTO_SPECIES_MIN
    else:
        others = [c["confidence"] for c in _candidates(result, "species") if c["name"] != top["name"]]
        genus = [c["confidence"] for c in _candidates(result, "genus")
                 if c["name"] == top["name"].split(" ", 1)[0]]
        ok = chance >= RATING_SPECIES_AT or (
            max(genus, default=0.0) >= RATING_LEAD_GENUS_MIN
            and chance - max(others, default=0.0) >= RATING_LEAD_MIN - _LEAD_EPS)
    return {"name": top["name"], "confidence": chance} if ok else None


def rule() -> dict:
    """The rule as GET /api/v1/models states it (`confident_rule`)."""
    return {"species": {"outright": SPECIES_AT, "one_photo": ONE_PHOTO_SPECIES_MIN},
            "genus": GENUS_AT, "family": FAMILY_AT}
