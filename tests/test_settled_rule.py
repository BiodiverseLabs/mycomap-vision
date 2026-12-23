"""The settled rule (settled.py): the API's `confident`/`answer` and the "genus looks
settled" hint follow it, on the same case table the website's headline is tested on
(tests/data/settled_rule_cases.json, read by web/src/lib/answer.test.ts too)."""

import json
import re
from pathlib import Path

import pytest

from mycomap_vision import apiv1, settled
from mycomap_vision.identify import improvement_hints

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "data" / "settled_rule_cases.json")
                   .read_text("utf-8"))["cases"]


def names(pairs):
    return [{"name": n, "confidence": c} for n, c in pairs]


def as_result(case: dict) -> dict:
    out = {"ranks": {rank: names(pairs) for rank, pairs in case["ranks"].items()},
           "gate": {"verdict": "fungus"}}
    if case.get("likely"):
        out["likely"] = {rank: {"names": names(pairs)} for rank, pairs in case["likely"].items()}
    if case.get("photos") is not None:
        out["photos"] = case["photos"]
    for rank in case.get("far") or []:
        for names_ in (out["ranks"].get(rank), (out.get("likely", {}).get(rank) or {}).get("names")):
            if names_:
                names_[0]["place"] = {"far_from_known": True}
    return out


@pytest.mark.parametrize("case", CASES, ids=[c["why"][:50] for c in CASES])
def test_the_api_answer_is_the_headline_the_website_shows(case):
    r = apiv1.mark_confident(as_result(case))
    assert (r["answer"] or {}).get("rank") == case["headline"]
    for rank, cands in r["ranks"].items():
        # Only a top name is ever confident, and the answer's rank's top name always is.
        assert not any(c["confident"] for c in cands[1:])
        if rank == case["headline"]:
            assert cands[0]["confident"]


def test_each_rank_has_its_own_bar():
    # Steve, 2026-12-22: right, or stop at the genus.
    ok = settled.settled
    assert ok("species", 0.85) and not ok("species", 0.849)
    assert ok("genus", 0.80) and not ok("genus", 0.799)
    assert ok("family", 0.70) and not ok("family", 0.699)
    assert not ok("order", 0.99), "no confidence fitted above family"
    assert not ok("species", None), "a withheld chance is never settled"


def test_one_photo_still_needs_90_percent_at_species_only():
    ok = settled.settled
    assert not ok("species", 0.89, 1) and ok("species", 0.90, 1)
    assert ok("species", 0.85, 2) and ok("species", 0.85, None), "photos not known: the usual bar"
    assert ok("genus", 0.80, 1) and ok("family", 0.70, 1)


def test_a_lead_over_the_next_species_never_names_it():
    # The 2026-12-20 rule named a species at any chance when it led by 30 points.
    r = apiv1.mark_confident({"ranks": {"species": names([["Deconica montana", 0.84], ["Deconica inquilina", 0.01]]),
                                        "genus": names([["Deconica", 0.99]])}, "gate": {"verdict": "fungus"}})
    assert r["answer"] == {"rank": "genus", "name": "Deconica", "confidence": 0.99}
    assert not r["ranks"]["species"][0]["confident"]


def test_the_hint_never_calls_a_settled_species_open():
    def hints(top, nxt, genus, photos=3):
        return improvement_hints(photos, {"species": names([["A a", top], ["A b", nxt]]), "genus": names([["A", genus]])}, 10)
    assert not any("genus looks settled" in h for h in hints(0.86, 0.05, 0.95))
    assert any("A a and A b are close" in h for h in hints(0.45, 0.35, 0.90))
    assert not any("genus looks settled" in h for h in hints(0.45, 0.35, 0.79)), "genus under its bar"


def test_the_hint_never_calls_a_clear_leader_close_to_the_next():
    ranks = {"species": names([["A a", 0.80], ["A b", 0.05]]), "genus": names([["A", 0.95]])}
    [hint] = [h for h in improvement_hints(3, ranks, 10) if "genus looks settled" in h]
    assert "A a isn't certain enough to name." in hint and "close" not in hint and "A b" not in hint


def rated(species, genus=(("Deconica", 0.9),), **kw):
    got = settled.rating_species({"ranks": {"species": names(species), "genus": names(genus)},
                                  "gate": {"verdict": "fungus"}, **kw})
    return got and got["name"]


@pytest.mark.parametrize("case", CASES, ids=[c["why"][:50] for c in CASES])
def test_a_species_answer_is_always_the_species_a_rating_counts(case):
    r = apiv1.mark_confident(as_result(case))
    if (r["answer"] or {}).get("rank") == "species":
        assert r["rating_species"] == {k: r["answer"][k] for k in ("name", "confidence")}


def test_a_rating_keeps_the_species_line_from_before_the_higher_bars():
    m, i = "Deconica montana", "Deconica inquilina"
    assert rated([(m, 0.70), (i, 0.25)]) == m, "70% outright"
    assert rated([(m, 0.70), (i, 0.25)], genus=(("Deconica", 0.4),)) == m, "and then no genus line"
    assert rated([(m, 0.49), (i, 0.02)]) == m, "a 47-point lead"
    assert rated([(m, 0.62), (i, 0.32)]) == m, "exactly 30 points, despite float error"
    assert rated([(m, 0.62), (i, 0.33)]) is None, "29 points"
    assert rated([(m, 0.49), (i, 0.02)], genus=(("Deconica", 0.69),)) is None, "its genus under 70%"
    assert rated([(m, 0.49), (i, 0.02)], genus=(("Psilocybe", 0.9),)) is None, "another genus"
    assert rated([(m, 0.60)], likely={"species": {"names": names([(m, 0.60), (i, 0.31)])}}) is None, \
        "the runner-up is read from the likely set too"


def test_a_rating_counts_no_species_where_the_answer_could_not():
    m = "Deconica montana"
    assert rated([(m, 0.89)], photos=1) is None and rated([(m, 0.90)], photos=1) == m
    for verdict in ("unsure", "not_fungus"):
        assert rated([(m, 0.99)], gate={"verdict": verdict}) is None
    far = {"ranks": {"species": [{"name": m, "confidence": 0.99, "place": {"far_from_known": True}}]}}
    assert settled.rating_species(far) is None
    assert settled.rating_species({"ranks": {"species": [{"name": m, "confidence": None}]}}) is None
    assert settled.rating_species({"ranks": {}}) is None


def test_the_models_doc_states_the_rule_and_keeps_confident_at():
    [model] = apiv1.models_doc({"name": "MycoMap Vision"}, {}, {}, {})["models"]
    assert model["confident_at"] == 0.80
    assert model["confident_rule"] == {"species": {"outright": 0.85, "one_photo": 0.9},
                                       "genus": 0.8, "family": 0.7}


def test_the_website_holds_the_same_numbers():
    src = (ROOT / "web" / "src" / "lib" / "answer.ts").read_text("utf-8")

    def const(name):
        return float(re.search(rf"export const {name} = ([0-9.]+);", src).group(1))
    assert const("SPECIES_AT") == settled.SPECIES_AT
    assert const("GENUS_AT") == settled.GENUS_AT
    assert const("FAMILY_AT") == settled.FAMILY_AT
    assert const("ONE_PHOTO_SPECIES_MIN") == settled.ONE_PHOTO_SPECIES_MIN
