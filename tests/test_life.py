"""Names for other living things: life.py's answer and POST /api/v1/identify/life."""

import dataclasses
import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import open_limits, png
from test_api_v1_identify import DEV_KEY, SERVER_KEY, FakeOrg, app_token, bearer
from test_models_and_scoreboard import Const, seed_two_species
from test_signin import HERE, PUBLIC_KEY

from mycomap_vision import api, apidocs, apiv1, inat_suggest, life, life_api, workqueue
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.trees import unit

DIM = 16
# species -> its line of taxon ids at life.RANKS, kind, finest rank
LINES = [([11, 110, 1100, 5, 4, 3, 1], life.INSECT, 0),        # two beetles of one genus
         ([12, 110, 1100, 5, 4, 3, 1], life.INSECT, 0),
         ([21, 210, 2100, 25, 24, 23, 2], life.SLIME, 2),      # a slime mold
         ([31, 310, 3100, 35, 34, 33, 3], life.FUNGUS, 1),
         ([0, 110, 1100, 5, 4, 3, 1], life.INSECT, 0)]         # a name iNaturalist lacks
NAMES = [0, 0, 1, 2, 3, 4]                                     # the first has a synonym
BEETLE, TWO_BEETLES, SLIME, MUSHROOM = 200, 150, 100, 50       # test photos by red value


def photo(**at) -> np.ndarray:
    """A photo's frozen vector, by how much it looks like each name n0..n5."""
    v = np.zeros(DIM, np.float32)
    for name, value in at.items():
        v[int(name[1:])] = value
    return unit(v[None])[0]


def identifier() -> life.LifeIdentifier:
    rule = {k: [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, life.OFF] for k in life.KINDS}
    ids = {i for line, _, _ in LINES for i in line if i}
    return life.LifeIdentifier(
        vectors=np.eye(len(NAMES), DIM, dtype=np.float16), name_of=np.array(NAMES, np.int32),
        lines=np.array([line for line, _, _ in LINES]),
        kind=np.array([life.KINDS.index(k) for _, k, _ in LINES], np.int8),
        finest=np.array([f for _, _, f in LINES], np.int8),
        taxa={i: (f"Taxon {i}", "a beetle" if i == 11 else None) for i in ids},
        regions={"IN": "Indiana", "HI": "Hawaii"},
        counts=(np.array([0, 0], np.int16), np.array([1, 0], np.int32), np.array([900, 2])),
        scale=20.0, plain=life.Rule(1.0, rule), placed=life.Rule(1.0, rule, 0.6, 9.0),
        card={"species": 4, "covers": "species recorded in the United States or Canada"})


# --- the answer -----------------------------------------------------------------------------

def test_a_clear_photo_is_named_to_species_with_up_to_five_suggestions():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n0=1.0)[None])
    assert out["answer"] == {"rank": "species", "name": "Taxon 11", "common_name": "a beetle",
                             "inat_taxon_id": 11, "kind": "insect"}
    assert [s["inat_taxon_id"] for s in out["suggestions"]][0] == 11
    assert len(out["suggestions"]) == 4 and out["message"] is None


def test_species_it_can_t_tell_apart_are_named_at_the_rank_they_share():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n0=1.0, n2=1.0)[None])
    assert (out["answer"]["rank"], out["answer"]["inat_taxon_id"]) == ("genus", 110)


def test_a_kind_is_never_named_finer_than_it_was_shown_to_bear():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n3=1.0)[None])
    assert (out["answer"]["rank"], out["answer"]["inat_taxon_id"]) == ("family", 2100)
    assert out["suggestions"][0]["inat_taxon_id"] == 21, "the species is still suggested"


def test_a_name_inaturalist_lacks_is_never_given_but_counts_for_its_genus():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n5=1.0)[None])
    assert (out["answer"]["rank"], out["answer"]["inat_taxon_id"]) == ("genus", 110)
    assert all(s["inat_taxon_id"] for s in out["suggestions"])


def test_an_unclear_photo_gets_no_answer_but_the_closest_names():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n0=1.0, n3=1.0, n4=1.0)[None])
    assert out["answer"] is None and out["message"] == life.UNSURE and out["suggestions"]


def test_the_state_moves_the_answer_to_the_species_recorded_there():
    pytest.importorskip("torch")
    like_both = photo(n0=1.0, n2=0.98)[None]
    assert identifier().identify(like_both)["suggestions"][0]["inat_taxon_id"] == 11
    there = identifier().identify(like_both, "IN")["suggestions"]
    assert there[0]["inat_taxon_id"] == 12 and there[0]["recorded_there"] is True
    assert there[1]["recorded_there"] is False, "2 records are too few to say so"


def test_a_species_never_recorded_there_is_not_ruled_out():
    pytest.importorskip("torch")
    assert identifier().identify(photo(n3=1.0)[None], "IN")["answer"]["inat_taxon_id"] == 2100


def test_several_photos_make_one_answer():
    pytest.importorskip("torch")
    out = identifier().identify(np.stack([photo(n0=1.0, n2=1.0), photo(n0=1.0)]))
    assert out["answer"]["inat_taxon_id"] == 11


def test_a_fungus_is_sent_to_the_fungus_route():
    pytest.importorskip("torch")
    assert identifier().identify(photo(n4=1.0)[None])["hint"] == life.USE_FUNGUS
    assert identifier().identify(photo(n0=1.0)[None])["hint"] is None


@pytest.mark.parametrize("ancestors, trees, kind, finest", [
    ({1, 47158, 47201, 47336, 9}, set(), life.INSECT, "genus"),          # an ant
    ({1, 47158, 47201, 9}, set(), life.INSECT, "family"),                # a bee
    ({1, 47158, 9}, set(), life.INSECT, "species"),
    ({47126, 9}, {9}, life.PLANT, "species"),                            # a tree
    ({47126, 9}, set(), life.PLANT, "genus"),
    ({47126, 311249, 9}, set(), life.MOSS, "species"),
    ({47170, 54743, 9}, set(), life.LICHEN, "genus"),
    ({47686, 9}, set(), life.SLIME, "family"),
    ({9}, set(), life.OTHER, "order")])
def test_each_kind_has_the_finest_rank_it_was_measured_to(ancestors, trees, kind, finest):
    assert life.kind_of(ancestors) == kind
    assert life.RANKS[life.finest_of(9, ancestors, kind, trees)] == finest


def test_a_folder_made_for_another_model_is_refused(tmp_path):
    (tmp_path / life.CARD_FILE).write_text(json.dumps({"format": life.FORMAT, "base": "other"}))
    with pytest.raises(ValueError):
        life.LifeIdentifier.load(tmp_path)


# --- the route ------------------------------------------------------------------------------

# --- the likely genus -------------------------------------------------------------------------

def test_the_genus_is_said_first_and_the_species_shown_with_it():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n0=1.0, n2=1.0)[None])
    assert out["likely_genus"] == {"name": "Taxon 110", "common_name": None,
                                   "inat_taxon_id": 110, "sure": True}
    assert out["summary"] == "Likely genus Taxon 110."
    assert {s["inat_taxon_id"] for s in out["suggestions"][:2]} == {11, 12}


def test_a_sure_species_is_said_after_its_genus():
    pytest.importorskip("torch")
    assert identifier().identify(photo(n0=1.0)[None])["summary"] == (
        "Likely genus Taxon 110. Likely species Taxon 11 (a beetle).")


def test_a_genus_it_can_t_be_sure_of_says_so():
    pytest.importorskip("torch")
    out = identifier().identify(photo(n3=1.0)[None])            # a slime mold: family at most
    assert out["likely_genus"]["inat_taxon_id"] == 210 and out["likely_genus"]["sure"] is False
    assert out["summary"] == "Likely genus Taxon 210, not certain. Sure only of the family: Taxon 2100."


# --- iNaturalist's second opinion ---------------------------------------------------------------

GIVEN = ["Asclepias syriaca", "Asclepias"]


SYRIACA = {"rank": "species", "inat_taxon_id": 1}
ASCLEPIAS = {"inat_taxon_id": 2}


@pytest.mark.parametrize("species, genus, answer, agrees", [
    (95.0, 99.0, SYRIACA, "species"),
    (95.0, 99.0, {"rank": "genus", "inat_taxon_id": 2}, "genus"),   # no species was answered
    (40.0, 99.0, SYRIACA, "genus"),
    (40.0, 60.0, SYRIACA, None)])                                   # iNaturalist isn't sure
def test_inaturalist_agreeing_is_told_apart_from_not_being_sure(species, genus, answer, agrees):
    out = life.second_opinion([inat(("Asclepias syriaca", "species", species),
                                    ("Asclepias", "genus", genus))], GIVEN, answer, ASCLEPIAS)
    assert out["agrees_on"] == agrees and out["names"] == []


def inat(*results, status="ok"):
    return {"status": status, "full_response": {"common_ancestor": None, "results": [
        {"taxon_id": i, "name": n, "rank": r, "score": s}
        for i, (n, r, s) in enumerate(results, start=1)]}}


def names(*photos):
    return [n["name"] for n in life.second_opinion(list(photos), GIVEN)["names"]]


def test_inaturalist_is_heard_only_where_it_disagrees():
    assert names(inat(("Asclepias syriaca", "species", 95.0), ("Asclepias", "genus", 99.0))) == []
    assert names(inat(("Apocynum cannabinum", "species", 82.0), ("Apocynum", "genus", 90.0),
                      ("Gentianales", "order", 99.0))) == ["Apocynum cannabinum"]


def test_a_species_of_the_same_genus_is_a_disagreement():
    assert names(inat(("Asclepias speciosa", "species", 88.0))) == ["Asclepias speciosa"]


def test_a_name_inaturalist_isn_t_confident_of_is_left_out():
    assert names(inat(("Apocynum cannabinum", "species", 69.0))) == []


def test_a_name_is_taken_at_its_best_photo_and_labelled_as_for_fungi():
    out = life.second_opinion([inat(("Apocynum cannabinum", "species", 71.0)), None,
                               inat(("Apocynum cannabinum", "species", 82.4))], GIVEN)
    assert out["status"] == "ok" and out["names"] == [
        {"rank": "species", "name": "Apocynum cannabinum", "inat_taxon_id": 1, "score": 82.4,
         "label": "iNaturalist suggests · 82%"}]


@pytest.mark.parametrize("bodies, status", [
    ([], "unavailable"), ([None], "unavailable"),
    ([{"status": "inat_unavailable"}], "unavailable"),
    ([{"status": "no_inat_account"}], "not_connected"),
    ([{"status": "inat_reconnect"}], "not_connected")])
def test_no_second_opinion_says_why(bodies, status):
    out = life.second_opinion(bodies, GIVEN)
    assert out["status"] == status and out["names"] == []


def test_the_answer_gives_the_names_it_states_and_those_at_five_percent():
    pytest.importorskip("torch")
    given = identifier().identify(photo(n0=1.0, n2=1.0)[None])["given"]
    assert given == ["Taxon 11", "Taxon 110", "Taxon 12"]


class OnBase(Const):
    """A fungus fine-tune on BioCLIP 2.5 whose frozen vectors are life by colour."""

    def encode_base(self, items):
        shown = {BEETLE: photo(n0=1.0), TWO_BEETLES: photo(n0=1.0, n2=1.0),
                 SLIME: photo(n3=1.0), MUSHROOM: photo(n4=1.0)}
        return np.stack([shown[int(round(float(np.asarray(i)[..., 0].mean())))] for i in items])


def make(conn, tmp_path, monkeypatch, loader=OnBase, life_identifier="stub",
         inat_suggestions=None, org=None, **kw):
    store = seed_two_species(conn, tmp_path)
    embed_photos(conn, store, Const("m1"),
                 photos_to_embed(conn, "m1", "large", store.location, "local"),
                 tmp_path / "emb" / "m1", log=lambda s: None)
    conn.commit()
    monkeypatch.setattr(api.servedbases.Readers, "base", lambda self, b: api.trees.BASE)
    return TestClient(api.create_app(
        tmp_path / "manifest.sqlite", tmp_path / "emb", backbone_loader=loader,
        limits=open_limits(), background=False, server_key=SERVER_KEY, api_v1=True,
        app_tokens=apiv1.AppTokens(PUBLIC_KEY, HERE), introspect=org or FakeOrg(),
        note=lambda s: None,
        inat_suggestions=inat_suggestions,
        life_identifier=identifier() if life_identifier == "stub" else life_identifier, **kw))


def APP():
    """An app token lasts a minute: made for each request, not once for the file."""
    return bearer(app_token())


def MEMBER():
    return bearer(app_token(uid="member-7"))


DEVELOPER, ORG = bearer(DEV_KEY), {"X-API-Key": SERVER_KEY}


def ask(client, *reds, headers=DEVELOPER, path=life_api.PATH, **fields):
    return client.post(path, headers=headers() if callable(headers) else headers, data=fields,
                       files=[("photos", (f"{r}.png", png(r), "image/png")) for r in reds])


@pytest.fixture
def client(conn, tmp_path, monkeypatch):
    return make(conn, tmp_path, monkeypatch)


def test_a_developer_and_the_app_get_names(client):
    pytest.importorskip("torch")
    for who in (DEVELOPER, APP):
        r = ask(client, BEETLE, region="in", headers=who)
        assert r.status_code == 200, r.text
        assert r.json()["answer"]["name"] == "Taxon 11" and r.json()["region"] == "IN"


def test_nobody_without_a_token_does(client):
    assert ask(client, BEETLE, headers={}).status_code == 401


def test_no_chance_unless_asked_for_and_no_place_finer_than_a_state_is_ever_given(client):
    pytest.importorskip("torch")
    r = ask(client, TWO_BEETLES, region="IN", latitude="39.7684", longitude="-86.1581")
    text = json.dumps({k: v for k, v in r.json().items() if k != "timing"}).lower()
    assert r.status_code == 200 and "39.7" not in text and "86.1" not in text
    assert not any(w in text for w in ("confidence", "chance", "score", "percent", "probab"))


def test_a_caller_that_asks_gets_each_name_s_chance_and_the_same_names(client):
    pytest.importorskip("torch")
    plain = ask(client, TWO_BEETLES).json()
    asked = ask(client, TWO_BEETLES, chances="true").json()
    names = [s["chance"] for s in asked["suggestions"] if s["kind"] != "fungus"]
    assert names == sorted(names, reverse=True) and 0 < sum(names) <= 1.001
    # A genus holds its species: never less likely than one of them.
    assert 1 >= asked["likely_genus"]["chance"] >= names[0]
    assert 0 < asked["answer"]["chance"] <= 1
    for block in (asked["answer"], asked["likely_genus"], *asked["suggestions"]):
        block.pop("chance", None)
    for k in ("answer", "likely_genus", "suggestions", "summary", "message", "hint"):
        assert asked[k] == plain[k]


def test_a_fungus_has_no_chance_also_when_asked_for(client):
    pytest.importorskip("torch")
    plain = ask(client, MUSHROOM).json()
    asked = ask(client, MUSHROOM, chances="true").json()
    assert asked["answer"]["kind"] == "fungus" and asked["likely_genus"]["name"] == "Taxon 310"
    assert "chance" not in asked["answer"] and "chance" not in asked["likely_genus"]
    assert {s["kind"]: "chance" in s for s in asked["suggestions"]} == {
        "fungus": False, "insect": True, "slime_mold": True}
    for k in ("answer", "likely_genus", "summary", "message", "hint"):
        assert asked[k] == plain[k]


def test_a_fungus_named_only_above_genus_has_no_chance_and_a_lichen_has_one():
    pytest.importorskip("torch")
    lines = identifier()
    above = dataclasses.replace(lines, finest=np.array([0, 0, 2, 2, 0], np.int8))
    out = above.identify(photo(n4=1.0)[None], with_chances=True)
    assert out["answer"]["rank"] == "family" and "chance" not in out["answer"]
    lichen = dataclasses.replace(lines, kind=np.where(
        lines.kind == life.KINDS.index(life.FUNGUS), life.KINDS.index(life.LICHEN), lines.kind))
    out = lichen.identify(photo(n4=1.0)[None], with_chances=True)
    assert out["answer"]["kind"] == "lichen"
    assert all("chance" in b for b in (out["answer"], out["likely_genus"], *out["suggestions"]))


def test_it_never_calls_itself_mycomap_s_model_or_names_the_one_underneath(client):
    pytest.importorskip("torch")
    text = ask(client, BEETLE).text
    assert apiv1.PUBLIC_MODEL_NAME not in text
    assert not any(w in text.lower() for w in apiv1.INTERNAL_MARKERS)


@pytest.mark.parametrize("reds, fields, code", [
    ([], {}, "too_many_photos"), ([BEETLE] * 6, {}, "too_many_photos"),
    ([BEETLE], {"region": "ZZ"}, "bad_request"), ([BEETLE], {"client_ref": "x" * 65}, "bad_request")])
def test_bad_requests_are_refused_with_a_code(client, reds, fields, code):
    r = ask(client, *reds, **fields)
    assert r.status_code == 400 and r.json()["code"] == code


def test_a_file_that_is_not_a_photo_is_refused(client):
    r = client.post(life_api.PATH, headers=DEVELOPER,
                    files={"photos": ("a.jpg", b"no", "image/jpeg")})
    assert r.status_code == 415


def test_it_is_off_unless_a_list_is_there(conn, tmp_path, monkeypatch):
    monkeypatch.delenv("MV_LIFE_DIR", raising=False)
    client = make(conn, tmp_path, monkeypatch, life_identifier=True)
    assert ask(client, BEETLE).status_code == 404
    assert "other_life" not in ask(client, 247, path="/api/v1/identify").json()


def test_a_bad_list_leaves_the_fungus_site_running(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("MV_LIFE_DIR", str(tmp_path / "nothing"))
    client = make(conn, tmp_path, monkeypatch, life_identifier=True)
    assert ask(client, BEETLE).status_code == 404
    assert ask(client, 247, path="/api/v1/identify").status_code == 200


def test_a_model_without_the_frozen_vectors_answers_503(conn, tmp_path, monkeypatch):
    r = ask(make(conn, tmp_path, monkeypatch, loader=Const), BEETLE)
    assert r.status_code == 503 and r.json()["code"] == "not_served"


def test_it_reads_one_photo_at_a_time_behind_people_identifying_fungi(client, monkeypatch):
    pytest.importorskip("torch")
    jobs = []
    run = workqueue.ModelQueue.run

    def spy(self, job, *a, **kw):
        jobs.append((job.rank, len(job.steps)))
        return run(self, job, *a, **kw)
    monkeypatch.setattr(workqueue.ModelQueue, "run", spy)
    for who in (DEVELOPER, APP, ORG):
        assert ask(client, BEETLE, BEETLE, headers=who).status_code == 200
    assert jobs == [(workqueue.AUTOMATIC, 2), (workqueue.TREE, 2), (workqueue.TREE, 2)]


def test_a_find_the_fungus_route_counted_is_not_counted_again(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("MV_QUOTAS", "count")
    client = make(conn, tmp_path, monkeypatch)

    def used():
        return client.get("/api/v1/usage", headers=DEVELOPER).json()["usage"]["used"]
    ask(client, BEETLE, client_ref="find-1")
    assert used() == 1
    ask(client, BEETLE, client_ref="find-1")
    assert used() == 1
    ask(client, BEETLE)
    assert used() == 2


class FakeInat:
    """mycomap.org's forward, played in the test."""

    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def __call__(self, fields, jpeg):
        self.sent.append(fields)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


SAYS_11 = {"status": "ok", "full_response": {"results": [
    {"taxon_id": 11, "name": "Taxon 11", "rank": "species", "score": 82.0},
    {"taxon_id": 110, "name": "Taxon 110", "rank": "genus", "score": 91.0}]}}
SAYS_ELSE = inat(("Taxon 77", "species", 82.0))


def with_inat(conn, tmp_path, monkeypatch, answer, **kw):
    fake = FakeInat(answer)
    return fake, make(conn, tmp_path, monkeypatch,
                      inat_suggestions=inat_suggest.Suggestions(fake, note=lambda s: None), **kw)


def test_a_member_gets_inaturalist_s_opinion_from_their_own_account(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_ELSE)
    body = ask(client, BEETLE, headers=MEMBER, region="IN").json()
    assert [n["name"] for n in body["second_opinion"]["names"]] == ["Taxon 77"]
    assert body["answer"]["inat_taxon_id"] == 11, "the answer is never changed by it"
    (sent,) = fake.sent
    assert sent["org_user_id"] == "member-7" and sent["full"] == "1"
    assert "lat" not in sent and "IN" not in sent.values(), "no place goes with the photo"


def test_an_inaturalist_that_agrees_says_nothing(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11)
    assert ask(client, BEETLE, headers=MEMBER).json()["second_opinion"] == {
        "source": "iNaturalist", "status": "ok", "agrees_on": "species", "names": []}


def test_at_most_three_photos_go_to_inaturalist(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11)
    ask(client, *[BEETLE] * 5, headers=MEMBER)
    assert len(fake.sent) == 3


def test_a_caller_can_turn_the_second_opinion_off(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11)
    body = ask(client, BEETLE, headers=MEMBER, second_opinion="false").json()
    assert body["second_opinion"] is None and fake.sent == []


def test_nothing_goes_to_inaturalist_for_a_credential_with_nobody_to_ask_as(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11)
    for who in (APP, ORG):
        assert ask(client, BEETLE, headers=who).json()["second_opinion"] is None
    assert fake.sent == []


def test_a_developer_token_is_asked_for_by_its_id_never_by_a_member(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    org = FakeOrg()
    org.answers[DEV_KEY]["uid"] = "member-9"      # not sent today, and not used if it ever is
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11, org=org)
    assert ask(client, BEETLE).json()["second_opinion"]["status"] == "ok"
    assert fake.sent[0]["key_id"] == str(org.answers[DEV_KEY]["keyId"])
    assert "org_user_id" not in fake.sent[0] and "member-9" not in str(fake.sent)


def test_a_member_is_asked_for_by_their_id_and_no_token_id_goes_along(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake, client = with_inat(conn, tmp_path, monkeypatch, SAYS_11)
    ask(client, BEETLE, headers=MEMBER)
    assert fake.sent[0]["org_user_id"] == "member-7" and "key_id" not in fake.sent[0]


def test_inaturalist_failing_or_slow_never_breaks_or_holds_the_answer(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _, client = with_inat(conn, tmp_path, monkeypatch, ConnectionError("down"))
    body = ask(client, BEETLE, headers=MEMBER).json()
    assert body["answer"] and body["second_opinion"]["status"] == "unavailable"


def test_a_slow_inaturalist_is_not_waited_for(conn, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(life_api, "INAT_WAIT", 0.05)
    held = threading.Event()
    client = make(conn, tmp_path, monkeypatch, inat_suggestions=inat_suggest.Suggestions(
        lambda fields, jpeg: held.wait(20) and None, note=lambda s: None))
    try:
        body = ask(client, BEETLE, headers=MEMBER).json()
    finally:
        held.set()
    assert body["answer"] and body["second_opinion"]["status"] == "unavailable"


# --- the pointer ----------------------------------------------------------------------------

@pytest.mark.parametrize("gate, points", [
    (None, False), ({"verdict": "fungus"}, False), ({"verdict": "unsure"}, False),
    ({"verdict": "not_fungus"}, True), ({"verdict": "unsure", "looks_like": "slime"}, True)])
def test_a_fungus_answer_points_here_only_when_no_photo_shows_a_fungus(gate, points):
    assert bool(life_api.pointer(gate)) is points


def test_a_fungus_answer_says_null_for_a_fungus_while_the_route_is_on(client):
    body = ask(client, 247, path="/api/v1/identify").json()
    assert body["other_life"] is None


def test_the_public_docs_list_it_as_available_only_while_it_is_on(client):
    pytest.importorskip("torch")
    doc = client.get("/api/docs/v1.json").json()
    entry = next(e for e in apidocs.endpoints(doc) if e["path"] == "/identify/life")
    assert entry["status"] == "available"
    example = json.loads(entry["response"])
    assert set(ask(client, BEETLE).json()) == set(example)
