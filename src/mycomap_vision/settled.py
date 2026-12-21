"""When a rank's top name is settled: the one rule behind the website's answer headline,
the API's `confident` flags and `answer` (apiv1.mark_confident), and the "the genus looks
settled" hint (identify.improvement_hints). web/src/lib/answer.ts holds the same rule for
the page; tests/data/settled_rule_cases.json is the case table both sides are tested on.

- Genus and family: the top name's calibrated chance is at least SETTLED_AT (Steve's
  answer-headline rule, 2026-10-11).
- Species: the top name is at least SETTLED_AT outright, or it leads the runner-up species
  by at least SPECIES_LEAD_MIN, at any chance (Steve, 2026-12-20: a species at 49% with the
  next at 2% is the answer). From 2026-10-18 it was at least 0.50 with the runner-up
  strictly below 0.20; every species that rule settled has a lead of 0.30 or more, so it
  still settles. A species named by its lead alone (under SETTLED_AT) also needs its own
  genus at SPECIES_LEAD_GENUS_MIN or more (Steve, 2026-12-21: a 43% species under a genus
  at 50%, its runner-up in another genus, is not the answer). The mobile app's Vision card ("likely") and mycomap.org's collection
  importance read Vision's own `confident`/`answer`, so they follow.

A withheld chance (None) is never settled.
"""

from __future__ import annotations

from typing import Iterable

SETTLED_AT = 0.70             # genus and family (Steve, 2026-10-11)
# Species: SETTLED_AT outright, or a lead of SPECIES_LEAD_MIN over the runner-up species at
# any chance (Steve, 2026-12-20; was 0.50 with the runner-up below 0.20, 2026-10-18).
SPECIES_LEAD_MIN = 0.30
# A species settled by its lead alone needs its own genus at this or more (Steve, 2026-12-21).
SPECIES_LEAD_GENUS_MIN = SETTLED_AT
# Chances are floats: 0.62 - 0.32 is 0.2999...; a lead this close to the line counts as on it.
_LEAD_EPS = 1e-9
# From one photo a species is settled only at this (Steve, 2026-11-29: on one photo an answer
# at 90% or more was right 95% of the time, one below it often was not).
ONE_PHOTO_SPECIES_MIN = 0.90
SETTLED_RANKS = ("family", "genus", "species")    # coarse to fine


def settled(rank: str, top: float | None, runner_up: float | None = None,
            photos: int | None = None, genus: float | None = None) -> bool:
    """Whether a rank's top name is settled. `top`: its calibrated chance; `runner_up`: the
    best other name's at the same rank (None when no other name is known: the lead is then
    `top` itself); `photos`: how many photos answered (None: not known); `genus`: for a
    species, its own genus's chance (genus_chance; None: not known, and then a lead alone
    never settles it). From one photo a species needs ONE_PHOTO_SPECIES_MIN."""
    if rank not in SETTLED_RANKS or top is None:
        return False
    if rank == "species" and photos == 1:
        return top >= ONE_PHOTO_SPECIES_MIN
    if top >= SETTLED_AT:
        return True
    return (rank == "species" and genus is not None and genus >= SPECIES_LEAD_GENUS_MIN
            and top - (runner_up or 0.0) >= SPECIES_LEAD_MIN - _LEAD_EPS)


def genus_chance(species: str, *lists: Iterable[dict]) -> float | None:
    """The chance of a species' own genus (its name's first word) in these genus candidate
    lists (the genus rank's `ranks` and `likely` names); None when it is in none of them."""
    genus = (species or "").split(" ", 1)[0]
    found = [c.get("confidence") for names in lists for c in (names or [])
             if genus and c.get("name") == genus and c.get("confidence") is not None]
    return max(found) if found else None


def runner_up(top_name: str, *lists: Iterable[dict]) -> float | None:
    """The best chance of any name other than `top_name` in these candidate lists (a rank's
    `ranks` and `likely` names); None when there is none."""
    others = [c.get("confidence") for names in lists for c in (names or [])
              if c.get("name") != top_name and c.get("confidence") is not None]
    return max(others) if others else None


def rule() -> dict:
    """The rule as GET /api/v1/models states it (`confident_rule`)."""
    return {"species": {"outright": SETTLED_AT, "lead_at_least": SPECIES_LEAD_MIN,
                        "lead_needs_genus": SPECIES_LEAD_GENUS_MIN, "one_photo": ONE_PHOTO_SPECIES_MIN},
            "genus": SETTLED_AT, "family": SETTLED_AT}
