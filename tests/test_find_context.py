"""The context panel under a run's answer (find_context.py; Steve, 2026-11-29, layout B):
mycomap.org is asked, server to server, which number DNA-validated record the find would be
for its top species and runner-up, and the collection recommendation, which everyone who can
see the run sees (Steve, 2026-11-30). Only the run's 0.1-degree place, the two species names,
the photo count, Vision's own top names and the run owner's id go; never the id of whoever is
looking. Off by default; a failure shows no panel."""

import json

import pytest
from fastapi.testclient import TestClient
from test_api import open_limits, png
from test_models_and_scoreboard import Const, seed_two_species
from test_run_links import Roles, identify, person
from test_signin import HERE, ISSUER, PUBLIC_KEY, SECRET

from mycomap_vision import find_context as fc
from mycomap_vision import runs
from mycomap_vision.api import create_app
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.signin import SigninConfig

RECORDS = {"records": [{"taxon": "A x", "county": {"name": "Lucas County", "rank": 1},
                        "state": {"name": "Ohio", "rank": 4}, "country": {"name": "the US", "rank": 19},
                        "continent": {"name": "North America", "rank": 19}}],
           "importance": None}


class FakeOrg:
    def __init__(self, answer=None, fail=False):
        self.calls, self.answer, self.fail = [], answer, fail

    def __call__(self, body):
        self.calls.append(json.loads(json.dumps(body)))
        if self.fail:
            raise ConnectionError("down")
        if self.answer is not None:
            return self.answer
        out = json.loads(json.dumps(RECORDS))
        if body.get("org_user_id"):
            out["importance"] = {"status": "done", "level": "high", "basis": "area",
                                 "rulesVersion": "2026-11-28", "reasons": []}
        return out


def site(conn, tmp_path, org):
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    embed_photos(conn, store, Const("m1"), photos_to_embed(conn, "m1", "large", store.location,
                                                           "local"), root / "m1", log=lambda s: None)
    conn.commit()
    run_store = runs.RunStore(runs.DirObjects(tmp_path / "bucket"), write=lambda job: job(),
                              note=lambda s: None, index=runs.OwnerIndex(tmp_path / "idx.sqlite"))
    signin = SigninConfig(mode="all", origin=HERE, issuer=ISSUER, public_key=PUBLIC_KEY,
                          secret=SECRET)
    finder = fc.FindContext(org, note=lambda s: None) if org is not None else False
    return create_app(tmp_path / "manifest.sqlite", root, backbone_loader=lambda n: Const(n),
                      limits=open_limits(), signin=signin, background=False, fungus_gate=None,
                      run_store=run_store, feedback_org=Roles(), note=lambda s: None,
                      find_context=finder)


TWO = (("a.png", png(247), "image/png"), ("b.png", png(12), "image/png"))


def test_a_run_s_panel_sends_only_the_tenth_degree_place_the_names_and_the_photo_count(conn, tmp_path):
    org = FakeOrg()
    app = site(conn, tmp_path, org)
    owner = person(app, "user-1")
    rid = identify(owner, photos=TWO, lat="40.12345", lng="-82.98765",
                   observed_on="2026-10-11").json()["run"]["id"]
    res = person(app, "user-2").get(f"/api/runs/{rid}/context")   # mode "all": signed in to look
    assert res.status_code == 200, res.text
    assert res.json()["records"][0]["state"] == {"name": "Ohio", "rank": 4}
    sent = org.calls[0]
    assert (sent["latitude"], sent["longitude"]) == (40.1, -83.0)
    assert sent["photoCount"] == 2
    assert sent["org_user_id"] == "user-1", "the run owner's id, whoever is looking"
    raw = json.dumps(sent)
    assert "2026-10-11" not in raw and "40.12345" not in raw and "user-2" not in raw
    assert set(sent) == {"latitude", "longitude", "names", "photoCount", "vision", "org_user_id"}
    assert all(len(n.split()) >= 2 for n in sent["names"]) and len(sent["names"]) <= 2


def test_everyone_who_can_see_the_run_gets_the_recommendation_not_only_its_owner(conn, tmp_path):
    org = FakeOrg()
    app = site(conn, tmp_path, org)
    owner = person(app, "user-1")
    rid = identify(owner, photos=TWO, lat="40.1", lng="-83.0").json()["run"]["id"]
    other = person(app, "user-2").get(f"/api/runs/{rid}/context").json()
    assert other["importance"]["level"] == "high"
    mine = owner.get(f"/api/runs/{rid}/context").json()
    assert mine == other, "the owner sees the same panel as anyone else"
    assert len(org.calls) == 1, "one answer kept per run, not per viewer"


def test_no_place_asks_nothing_and_shows_no_panel(conn, tmp_path):
    org = FakeOrg()
    app = site(conn, tmp_path, org)
    owner = person(app, "user-1")
    rid = identify(owner).json()["run"]["id"]                    # no place given
    assert owner.get(f"/api/runs/{rid}/context").status_code == 204
    assert org.calls == [], "nothing is asked without a place"


@pytest.mark.parametrize("org", [FakeOrg(fail=True), FakeOrg(answer={"records": [], "importance": None})],
                         ids=["mycomap.org down", "nothing to show"])
def test_a_failure_or_an_empty_answer_shows_no_panel(conn, tmp_path, org):
    app = site(conn, tmp_path, org)
    who = person(app, "user-1")
    rid = identify(who, lat="40.1", lng="-83.0").json()["run"]["id"]
    assert who.get(f"/api/runs/{rid}/context").status_code == 204
    assert org.calls


def test_off_the_route_is_404(conn, tmp_path):
    app = site(conn, tmp_path, None)
    who = person(app, "user-1")
    rid = identify(who, lat="40.1", lng="-83.0").json()["run"]["id"]
    assert who.get(f"/api/runs/{rid}/context").status_code == 404


RUN = {"context_used": {"latitude": 41.5, "longitude": -83.8}, "photos": 3,
       "owner": {"id": "u-9"},
       "models": [{"result": {"gate": {"verdict": "fungus"},
                              "answer": {"rank": "genus", "name": "Russula", "confidence": 0.9},
                              "ranks": {"species": [{"name": "Russula sp. 'CA23'", "confidence": 0.41},
                                                    {"name": "Russula emetica", "confidence": 0.2},
                                                    {"name": "Russula fragilis", "confidence": 0.1},
                                                    {"name": "Russula nobilis", "confidence": 0.05}],
                                        "genus": [{"name": "Russula", "confidence": 0.9}]}}}]}


def test_the_body_names_the_top_two_species_and_vision_s_top_three_per_rank():
    body = fc.request_body(RUN, None)
    assert body["names"] == ["Russula sp. 'CA23'", "Russula emetica"]
    tops = body["vision"]["visionTop"]
    assert [t["name"] for t in tops if t["rank"] == "species"] == \
        ["Russula sp. 'CA23'", "Russula emetica", "Russula fragilis"]
    assert {"name": "Russula", "rank": "genus", "score": 0.9} in tops
    assert body["vision"]["answerRank"] == "genus" and body["vision"]["gateVerdict"] == "fungus"
    assert "org_user_id" not in body
    assert fc.request_body(RUN, "u-9")["org_user_id"] == "u-9"


def test_the_body_says_which_species_a_rating_counts_even_without_an_answer():
    # A website run's result has no `answer`; its recommendation called every species unsure.
    run = json.loads(json.dumps(RUN))
    result = run["models"][0]["result"]
    assert fc.request_body(run, None)["vision"]["ratingSpecies"] is None, "41% against 20%"
    del result["answer"]
    result["ranks"]["species"][0]["confidence"] = 0.72
    vision = fc.request_body(run, None)["vision"]
    assert vision["ratingSpecies"] == "Russula sp. 'CA23'" and vision["answerRank"] is None
    assert fc.request_body({**run, "photos": 1}, None)["vision"]["ratingSpecies"] is None, "one photo"


def test_not_a_fungus_or_no_place_asks_nothing():
    gone = json.loads(json.dumps(RUN))
    gone["models"][0]["result"]["gate"]["verdict"] = "not_fungus"
    assert fc.request_body(gone, None) is None
    nowhere = {**RUN, "context_used": {"latitude": None, "longitude": None}}
    assert fc.request_body(nowhere, None) is None


def test_answers_are_kept_a_while_per_run():
    org = FakeOrg()
    now = [0.0]
    finder = fc.FindContext(org, note=lambda s: None, clock=lambda: now[0])
    assert finder.for_run("r1", RUN)["importance"]["level"] == "high"
    finder.for_run("r1", RUN)
    assert len(org.calls) == 1
    assert org.calls[0]["org_user_id"] == "u-9"
    finder.for_run("r2", RUN)
    assert len(org.calls) == 2, "each run is asked for on its own"
    now[0] = fc.KEEP_SECONDS + 1
    finder.for_run("r1", RUN)
    assert len(org.calls) == 3


def test_a_run_without_an_owner_sends_no_id_and_gets_no_recommendation():
    org = FakeOrg()
    ownerless = {k: v for k, v in RUN.items() if k != "owner"}
    got = fc.FindContext(org, note=lambda s: None).for_run("r1", ownerless)
    assert "org_user_id" not in org.calls[0] and got["importance"] is None


def test_records_without_any_number_are_left_out():
    got = fc.shown({"records": [{"taxon": "A x", "county": None, "state": None, "country": None,
                                 "continent": None}, RECORDS["records"][0]], "importance": None})
    assert [r["taxon"] for r in got["records"]] == ["A x"] and got["records"][0]["county"]["rank"] == 1
    assert len(got["records"]) == 1


def test_off_unless_mv_find_context(monkeypatch):
    monkeypatch.delenv("MV_FIND_CONTEXT", raising=False)
    assert fc.FindContext.from_settings(note=lambda s: None) is None
    monkeypatch.setenv("MV_FIND_CONTEXT", "1")
    monkeypatch.delenv("MV_ORG_BASE_URL", raising=False)
    notes = []
    assert fc.FindContext.from_settings(note=notes.append) is None and notes
