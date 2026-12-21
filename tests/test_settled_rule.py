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


def test_the_screenshot_case_headlines_the_species():
    r = apiv1.mark_confident(as_result(CASES[0]))
    assert r["answer"] == {"rank": "species", "name": "Deconica montana", "confidence": 0.62}
    assert [c["confident"] for c in r["ranks"]["species"]] == [True, False, False]


def test_the_species_rule_and_the_genus_rule():
    # Steve, 2026-12-20: a species leading the next by 30 points is settled at any chance;
    # 2026-12-21: when its own genus is at 0.70 or more.
    def lead(top, nxt, photos=None, genus=0.9):
        return settled.settled("species", top, nxt, photos, genus)
    assert lead(0.62, 0.07)
    assert lead(0.49, 0.02), "the 2026-12-19 screenshot: 49% against 2%"
    assert lead(0.35, 0.05), "a 30-point lead under 50%"
    assert not lead(0.35, 0.06), "a 29-point lead"
    assert lead(0.62, 0.32), "exactly 30 points, despite float error"
    assert not lead(0.55, 0.26)
    assert lead(0.55, 0.20), "the runner-up may now reach 20%"
    assert lead(0.72, 0.45), "0.70 is settled outright"
    assert lead(0.3, None), "no other name known: the lead is the top"
    assert not lead(0.29, None)
    assert not lead(0.85, 0.01, photos=1), "one photo still needs 0.90"
    assert not settled.settled("genus", 0.69, 0.01), "genus still needs 0.70"
    assert not settled.settled("genus", 0.6, 0.01) and not settled.settled("family", 0.6, None)
    assert settled.settled("genus", 0.70, 0.29) and settled.settled("family", 0.70, None)
    assert not settled.settled("order", 0.99, None), "no confidence fitted above family"
    assert not settled.settled("species", None, None), "a withheld chance is never settled"


def test_a_species_named_by_its_lead_needs_its_genus_at_70():
    # Steve, 2026-12-21: iNat 387202243, Hyphodontia sp. 'arguta-IN01' at 43% against 9%,
    # under a genus at 50%, was not to be the answer.
    def lead(top, nxt, genus):
        return settled.settled("species", top, nxt, None, genus)
    assert not lead(0.43, 0.09, 0.50), "387202243: genus at 50%"
    assert not lead(0.49, 0.04, 0.69), "400553901: genus at 69%"
    assert lead(0.49, 0.04, 0.70), "genus at exactly 70%"
    assert not lead(0.49, 0.02, None), "its genus not known: a lead alone never settles it"
    assert settled.settled("species", 0.72, 0.45, None, 0.40), "70% outright needs no genus"
    assert settled.settled("species", 0.72, 0.45), "nor does it need the genus given"
    assert settled.settled("species", 0.92, 0.01, 1, None), "nor does one photo at 90%"


def test_the_genus_chance_is_the_species_own_genus():
    ranking = [{"name": "Xylodon", "confidence": 0.3}, {"name": "Hyphodontia", "confidence": 0.5}]
    likely = [{"name": "Hyphodontia", "confidence": 0.55}]
    assert settled.genus_chance("Hyphodontia sp. 'arguta-IN01'", ranking, likely) == 0.55
    assert settled.genus_chance("Hyphodontia sp. 'arguta-IN01'", ranking) == 0.5
    assert settled.genus_chance("Mycena galericulata", ranking) is None, "not listed"
    assert settled.genus_chance("", ranking) is None and settled.genus_chance("A b") is None


def test_the_hint_never_calls_a_settled_species_open():
    hint = "The genus looks settled"
    screenshot = {rank: names(pairs) for rank, pairs in CASES[0]["ranks"].items()}
    assert not any(hint in h for h in improvement_hints(3, screenshot, 10))
    close = {rank: names(pairs) for rank, pairs in CASES[1]["ranks"].items()}   # 0.55 / 0.21
    assert any("Deconica montana and Deconica inquilina are close" in h
               for h in improvement_hints(3, close, 10))
    loose = {"species": names([["A a", 0.4], ["A b", 0.35]]), "genus": names([["A", 0.69]])}
    assert not any(hint in h for h in improvement_hints(3, loose, 10)), "genus at 0.69"


def test_the_models_doc_states_the_rule_and_keeps_confident_at():
    [model] = apiv1.models_doc({"name": "MycoMap Vision"}, {}, {}, {})["models"]
    assert model["confident_at"] == 0.70
    assert model["confident_rule"] == {"species": {"outright": 0.7, "lead_at_least": 0.3,
                                                   "lead_needs_genus": 0.7, "one_photo": 0.9},
                                       "genus": 0.7, "family": 0.7}


def test_the_website_holds_the_same_numbers():
    src = (ROOT / "web" / "src" / "lib" / "answer.ts").read_text("utf-8")

    def const(name):
        return float(re.search(rf"export const {name} = ([0-9.]+);", src).group(1))
    assert const("SETTLED") == settled.SETTLED_AT
    assert const("SPECIES_LEAD_MIN") == settled.SPECIES_LEAD_MIN
    assert const("SPECIES_LEAD_GENUS_MIN") == settled.SPECIES_LEAD_GENUS_MIN
    assert const("ONE_PHOTO_SPECIES_MIN") == settled.ONE_PHOTO_SPECIES_MIN
