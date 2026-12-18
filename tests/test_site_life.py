"""The website names other life (site_life.py; Steve, 2026-12-17): a find with no fungus, or a
slime mould, gets `other_life`; a photo of a fungus find left out as no fungus, or tagged a
habitat photo, gets an Ecology note when the general names are sure of its genus. Off unless
MV_SITE_LIFE is set; never on the developer API's fungus route; the state comes from the
reference records' own grid."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import open_limits, png
from test_api_v1_identify import SERVER_KEY, FakeOrg, bearer
from test_life import BEETLE, MUSHROOM, SLIME, identifier, photo
from test_models_and_scoreboard import Const, seed_two_species
from test_signin import HERE, PUBLIC_KEY

from mycomap_vision import api, apiv1, life, site_life, trees
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.phototypes import PhotoTagger
from test_api_photo_types import BANDS, CLASSES

HABITAT_BEETLE = 201            # a beetle photo the tagger calls a habitat photo


def life_vector(red: int) -> np.ndarray:
    """The general names' reading of a test photo, by its red value."""
    return {BEETLE: photo(n0=1.0), HABITAT_BEETLE: photo(n0=1.0, n1=0.3), SLIME: photo(n3=1.0),
            MUSHROOM: photo(n4=1.0)}[red]


def red_of(item) -> int:
    return int(round(float(np.asarray(item)[..., 0].mean())))


class OnBase(Const):
    """A fungus fine-tune on BioCLIP 2.5: its own vectors as Const's, its base vectors the
    general names' reading of the photo."""
    base_name = trees.BASE

    def encode_with_base(self, items):
        return self.encode(items), np.stack([life_vector(red_of(i)) for i in items])


class Gate:
    """The not-a-fungus gate on BioCLIP 2.5 vectors: a fungus, no fungus, or a slime mould by
    which name the photo reads as."""
    base = trees.BASE

    def fingerprint(self):
        return "gate-life"

    def summary(self):
        return {"fingerprint": "gate-life"}

    def judge(self, base_vectors):
        out = []
        for v in np.asarray(base_vectors):
            if v[4] > 0.5 or v[1] > 0.1:          # a mushroom, or the habitat photo kept in
                out.append({"verdict": "fungus", "p_fungus": 0.97, "message": None})
            elif v[3] > 0.5:
                out.append({"verdict": "not_fungus", "p_fungus": 0.1, "message": None,
                            "looks_like": "slime"})
            else:
                out.append({"verdict": "not_fungus", "p_fungus": 0.02, "message": None})
        return out


class Tagger(PhotoTagger):
    """The tagger's rules with a stubbed head on BioCLIP 2.5 vectors: HABITAT_BEETLE is a
    habitat photo (tagged, kept in the answer), every other photo a specimen."""

    def __init__(self):
        super().__init__(np.zeros((2, len(CLASSES)), np.float32), np.zeros(len(CLASSES)),
                         CLASSES, BANDS, 0.35, trees.BASE, "stub")

    def probs(self, base_vectors):
        out = []
        for v in np.asarray(base_vectors, np.float64):
            kind = "habitat" if v[1] > 0.1 else "specimen"
            row = np.full(len(CLASSES), 0.05 / (len(CLASSES) - 1))
            row[CLASSES.index(kind)] = 0.95
            out.append(row)
        return np.asarray(out)


def make(conn, tmp_path, monkeypatch, *, on=True, ident="stub", places=None, tagger=None,
         run_store=None):
    if on:
        monkeypatch.setenv(site_life.SWITCH, "1")
    else:
        monkeypatch.delenv(site_life.SWITCH, raising=False)
    folder = tmp_path / "life"
    folder.mkdir(exist_ok=True)
    if places is not None:
        places.save(folder / site_life.PLACES)
    monkeypatch.setenv("MV_LIFE_DIR", str(folder))
    store = seed_two_species(conn, tmp_path)
    embed_photos(conn, store, Const("m1"),
                 photos_to_embed(conn, "m1", "large", store.location, "local"),
                 tmp_path / "emb" / "m1", log=lambda s: None)
    conn.commit()
    monkeypatch.setattr(api.servedbases.Readers, "base", lambda self, b: trees.BASE)
    notes: list[str] = []
    client = TestClient(api.create_app(
        tmp_path / "manifest.sqlite", tmp_path / "emb", backbone_loader=lambda n: OnBase(n),
        limits=open_limits(), background=False, server_key=SERVER_KEY, api_v1=True,
        app_tokens=apiv1.AppTokens(PUBLIC_KEY, HERE), introspect=FakeOrg(),
        fungus_gate=Gate(), photo_tagger=tagger, note=notes.append, run_store=run_store,
        life_identifier=identifier() if ident == "stub" else ident))
    client.notes = notes
    return client


def upload(client, *reds, **data):
    files = [("photos", (f"p{i}.png", png(r), "image/png")) for i, r in enumerate(reds)]
    res = client.post("/api/identify", files=files, data={"models": "m1/nearest", **data})
    assert res.status_code == 200, res.text
    [result] = res.json()["results"]
    return result


# --- the rules, on their own ------------------------------------------------------------------

class Named:
    """A stand-in name list: its answer for every call, and the vectors it was asked about."""
    regions = {"IN": "Indiana", "ON": "Ontario"}

    def __init__(self, out):
        self.out, self.asked = out, []

    def identify(self, vectors, region=None):
        self.asked.append((np.asarray(vectors).shape[0], region))
        return {**self.out, "region": region, "names_compared": 9, "given": [], "hint": None,
                "message": None}


TREE = {"summary": "Likely genus Quercus (oaks).",
        "answer": {"rank": "species", "name": "Quercus alba", "common_name": "white oak",
                   "inat_taxon_id": 54779, "kind": "plant"},
        "likely_genus": {"name": "Quercus", "common_name": "oaks", "inat_taxon_id": 47851,
                         "sure": True},
        "suggestions": [{"name": "Quercus alba", "common_name": "white oak", "inat_taxon_id": 54779,
                         "kind": "plant", "recorded_there": None}]}


def find(verdict, photos, looks_like=None):
    return {"gate": {"verdict": verdict, "looks_like": looks_like}, "per_photo": photos}


def p(i, verdict="fungus", kind=None):
    return {"photo": i, "gate": {"verdict": verdict},
            "photo_type": {"type": kind} if kind else None}


VEC = np.ones(4, np.float32)


def test_a_find_with_no_fungus_gets_the_general_names_from_all_its_photos():
    names = Named(TREE)
    out = site_life.SiteLife(names).add(find("not_fungus", [p(0, "not_fungus"), p(1, "not_fungus")]),
                                        [VEC, VEC])
    assert set(out["other_life"]) == set(site_life.LIFE_KEYS)
    assert out["other_life"]["likely_genus"]["name"] == "Quercus"
    assert names.asked == [(2, None)], "one answer from both photos together"


def test_a_slime_mould_gets_them_too():
    out = site_life.SiteLife(Named(TREE)).add(find("unsure", [p(0, "unsure")], "slime"), [VEC])
    assert "other_life" in out


@pytest.mark.parametrize("verdict", ["unsure", None])
def test_a_find_the_gate_is_unsure_of_or_didn_t_judge_gets_nothing(verdict):
    names = Named(TREE)
    out = site_life.SiteLife(names).add(find(verdict, [p(0, "unsure")]), [VEC])
    assert "other_life" not in out and "ecology" not in out["per_photo"][0] and not names.asked


def test_a_fungus_find_gets_ecology_notes_only_on_its_left_out_and_habitat_photos():
    names = Named(TREE)
    out = site_life.SiteLife(names).add(
        find("fungus", [p(0), p(1, "not_fungus"), p(2, kind="habitat"), p(3, kind="micrograph")]),
        [VEC] * 4)
    assert "other_life" not in out
    assert [("ecology" in ph) for ph in out["per_photo"]] == [False, True, True, False]
    assert out["per_photo"][1]["ecology"] == {
        "kind": "plant", "genus": {"name": "Quercus", "common_name": "oaks", "inat_taxon_id": 47851},
        "species": {"name": "Quercus alba", "common_name": "white oak", "inat_taxon_id": 54779}}
    assert names.asked == [(1, None), (1, None)], "each such photo on its own"


def test_no_ecology_note_when_the_genus_isn_t_sure_or_reads_as_a_fungus():
    unsure = {**TREE, "answer": None, "likely_genus": {**TREE["likely_genus"], "sure": False}}
    fungus = {**TREE, "answer": {**TREE["answer"], "kind": "fungus"}}
    for out in (unsure, fungus):
        got = site_life.SiteLife(Named(out)).add(find("fungus", [p(0, "not_fungus")]), [VEC])
        assert "ecology" not in got["per_photo"][0]


def test_a_genus_only_note_takes_its_kind_from_the_suggestion_in_that_genus():
    genus_only = {**TREE, "answer": {"rank": "genus", "name": "Quercus", "common_name": "oaks",
                                     "inat_taxon_id": 47851, "kind": "plant"}}
    note = site_life.ecology_note(genus_only)
    assert note["species"] is None and note["kind"] == "plant"
    assert site_life.ecology_note({**TREE, "answer": None})["kind"] == "plant"


def test_nothing_is_added_without_the_photos_bioclip_2_5_vectors():
    names = Named(TREE)
    for bases in ([None], []):
        out = site_life.SiteLife(names).add(find("not_fungus", [p(0, "not_fungus")]), bases)
        assert "other_life" not in out
    out = site_life.SiteLife(names).add(find("fungus", [p(0, "not_fungus")]), [None])
    assert "ecology" not in out["per_photo"][0] and not names.asked


# --- the state from the reference records' grid -----------------------------------------------

REGIONS = {"IN": "Indiana", "OH": "Ohio", "ON": "Ontario", "HI": "Hawaii"}


def test_each_cell_takes_the_state_most_of_its_records_name():
    places = site_life.build_places([(39.7, -86.2, "Indiana"), (39.8, -86.1, "Indiana"),
                                     (39.9, -86.3, "Ohio"), (43.7, -79.4, "ON"),
                                     (40.0, -86.0, "Atlantis"), (None, -86.0, "Indiana")],
                                    REGIONS, step=0.5, reach=0)
    assert places.at(39.75, -86.15) == "IN"
    assert places.at(43.6, -79.3) == "ON", "a code is read as well as a name"
    assert places.at(10.0, -86.0) is None and places.at(None, None) is None


def test_an_empty_cell_borrows_its_nearest_state_within_reach_never_round_the_edge():
    places = site_life.build_places([(39.7, -86.2, "Indiana"), (15.1, -50.6, "Ohio")], REGIONS,
                                    step=0.5, reach=2)
    assert places.at(39.7, -85.4) == "IN", "two cells east"
    assert places.at(39.7, -84.4) is None, "beyond reach"
    assert places.at(15.1, -169.9) is None, "the grid's far edge is not next to its near one"


def test_the_grid_saves_and_loads(tmp_path):
    places = site_life.build_places([(39.7, -86.2, "Indiana")], REGIONS, reach=0)
    places.save(tmp_path / "p.npz")
    assert site_life.Places.load(tmp_path / "p.npz").at(39.7, -86.2) == "IN"


# --- through the website's Identify ---------------------------------------------------------

def test_a_photo_with_no_fungus_is_answered_with_the_general_names(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch), BEETLE)
    assert r["gate"]["verdict"] == "not_fungus"
    life_out = r["other_life"]
    assert life_out["answer"]["name"] == "Taxon 11" and life_out["likely_genus"]["sure"]
    text = json.dumps(life_out).lower()
    assert not any(w in text for w in ("confidence", "chance", "score", "percent", "probab"))
    assert apiv1.PUBLIC_MODEL_NAME.lower() not in text


def test_a_slime_mould_is_answered_with_them_too(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch), SLIME)
    assert r["gate"]["looks_like"] == "slime"
    assert r["other_life"]["answer"]["inat_taxon_id"] == 2100


def test_a_fungus_find_has_no_general_answer_and_notes_its_left_out_photo(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch), MUSHROOM, MUSHROOM, BEETLE)
    assert r["gate"]["verdict"] == "fungus" and "other_life" not in r
    notes = [ph.get("ecology") for ph in sorted(r["per_photo"], key=lambda ph: ph["photo"])]
    assert notes[0] is None and notes[1] is None
    assert notes[2]["genus"]["name"] == "Taxon 110" and notes[2]["kind"] == "insect"


def test_a_habitat_photo_kept_in_a_fungus_find_gets_a_note(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch, tagger=Tagger()), MUSHROOM, HABITAT_BEETLE)
    by = {ph["photo"]: ph for ph in r["per_photo"]}
    assert r["gate"]["verdict"] == "fungus" and by[1]["gate"]["verdict"] == "fungus"
    assert by[1]["photo_type"]["type"] == "habitat"
    assert "ecology" not in by[0] and by[1]["ecology"]["genus"]["name"] == "Taxon 110"


def test_the_state_comes_from_the_place_given(conn, tmp_path, monkeypatch):
    places = site_life.build_places([(39.7, -86.2, "Indiana")], {"IN": "Indiana", "HI": "Hawaii"},
                                    reach=0)
    client = make(conn, tmp_path, monkeypatch, places=places)
    assert upload(client, BEETLE, lat="39.7", lng="-86.2")["other_life"]["region"] == "IN"
    assert upload(client, BEETLE)["other_life"]["region"] is None


def test_without_the_grid_names_are_not_ranked_by_state(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch), BEETLE, lat="39.7", lng="-86.2")
    assert r["other_life"]["region"] is None


def test_switched_off_the_answer_is_today_s(conn, tmp_path, monkeypatch):
    r = upload(make(conn, tmp_path, monkeypatch, on=False), BEETLE)
    assert "other_life" not in r and r["gate"]["verdict"] == "not_fungus"
    r = upload(make(conn, tmp_path, monkeypatch, on=False), MUSHROOM, BEETLE)
    assert all("ecology" not in ph for ph in r["per_photo"])


def test_the_developer_api_s_fungus_route_never_names_other_life(conn, tmp_path, monkeypatch):
    client = make(conn, tmp_path, monkeypatch)
    res = client.post("/api/v1/identify", headers=bearer(SERVER_KEY),
                      files=[("photos", ("p.png", png(BEETLE), "image/png"))])
    assert res.status_code == 200, res.text
    body = res.json()
    assert "answer" not in (body.get("other_life") or {}), "only the pointer to /identify/life"
    assert all("ecology" not in ph for ph in body.get("per_photo") or [])


class Broken:
    regions = {}

    def identify(self, *a, **kw):
        raise RuntimeError("list unreadable")


def test_a_failing_name_list_leaves_the_fungus_answer_as_it_is(conn, tmp_path, monkeypatch):
    broken = identifier()
    monkeypatch.setattr(broken, "identify", Broken().identify)
    client = make(conn, tmp_path, monkeypatch, ident=broken)
    r = upload(client, BEETLE)
    assert "other_life" not in r and r["gate"]["verdict"] == "not_fungus"
    assert any("[site-life] not added" in n for n in client.notes)


def test_the_places_command_builds_the_grid_from_us_and_canadian_records(conn, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mycomap_vision import cli
    rows = [("1", 39.7, -86.2, "Indiana", "US"), ("2", 43.7, -79.4, "Ontario", "CA"),
            ("3", 19.4, -99.1, "Indiana", "MX"), ("4", None, None, "Indiana", "US")]
    conn.executemany("INSERT INTO records (observation_id, source, latitude, longitude, state, "
                     "country, north_america, exported_at) VALUES (?, 'inat', ?, ?, ?, ?, 1, 'x')",
                     rows)
    names = identifier()
    names.regions = {"IN": "Indiana", "ON": "Ontario"}
    monkeypatch.setattr(life.LifeIdentifier, "load", staticmethod(lambda folder: names))
    cli.cmd_life(conn, SimpleNamespace(action="places", folder=str(tmp_path)))
    got = site_life.Places.load(tmp_path / site_life.PLACES)
    assert got.at(39.7, -86.2) == "IN" and got.at(43.7, -79.4) == "ON"
    assert got.at(19.4, -99.1) is None, "only US and Canadian records place a state"


def test_the_names_are_compared_after_the_model_is_free_not_while_others_wait(
        conn, tmp_path, monkeypatch):
    from mycomap_vision import workqueue
    queues, held = [], []
    made = workqueue.ModelQueue.__init__

    def keep(self, *a, **kw):
        made(self, *a, **kw)
        queues.append(self)
    monkeypatch.setattr(workqueue.ModelQueue, "__init__", keep)
    add = site_life.SiteLife.add

    def spy(self, *a, **kw):
        held.append(any(q.lock.locked() for q in queues))
        return add(self, *a, **kw)
    monkeypatch.setattr(site_life.SiteLife, "add", spy)
    r = upload(make(conn, tmp_path, monkeypatch), BEETLE)
    assert r["other_life"] and queues and held == [False]


def test_a_shared_link_shows_the_general_answer_and_the_ecology_note_again(
        conn, tmp_path, monkeypatch):
    from mycomap_vision import runs
    store = runs.RunStore(runs.DirObjects(tmp_path / "bucket"), write=lambda job: job(),
                          note=lambda s: None, index=runs.OwnerIndex(tmp_path / "runs.sqlite"))
    client = make(conn, tmp_path, monkeypatch, run_store=store)
    files = [("photos", (f"p{i}.png", png(r), "image/png")) for i, r in enumerate([BEETLE])]
    first = client.post("/api/identify", files=files, data={"models": "m1/nearest"}).json()
    kept = client.get(f"/api/runs/{first['run']['id']}").json()["results"][0]
    assert kept["other_life"] == first["results"][0]["other_life"]
    files = [("photos", (f"p{i}.png", png(r), "image/png")) for i, r in enumerate([MUSHROOM, BEETLE])]
    first = client.post("/api/identify", files=files, data={"models": "m1/nearest"}).json()
    kept = client.get(f"/api/runs/{first['run']['id']}").json()["results"][0]
    by = {ph["photo"]: ph for ph in kept["per_photo"]}
    assert by[1]["ecology"]["genus"]["name"] == "Taxon 110"
