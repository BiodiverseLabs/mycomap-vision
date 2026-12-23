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

The mobile app's Vision card ("likely") and mycomap.org's collection importance read
Vision's own `confident`/`answer`, so they follow. A withheld chance (None) is never settled.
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


def rule() -> dict:
    """The rule as GET /api/v1/models states it (`confident_rule`)."""
    return {"species": {"outright": SPECIES_AT, "one_photo": ONE_PHOTO_SPECIES_MIN},
            "genus": GENUS_AT, "family": FAMILY_AT}
