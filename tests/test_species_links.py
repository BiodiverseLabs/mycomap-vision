"""The small links beside a run's species names (species_links.py): Atlas, DataMine and
Library, where mycomap.org says the species has a page. mycomap.org is sent the species name
and nothing else; a failure or an unknown species shows no links, and never an error."""

import http.server
import json
import threading

import pytest
from fastapi.testclient import TestClient
from test_api import open_limits
from test_find_context import RUN
from test_models_and_scoreboard import Const, seed_two_species
from test_run_links import Roles, identify, person
from test_signin import HERE, ISSUER, PUBLIC_KEY, SECRET

from mycomap_vision import config, runs
from mycomap_vision import species_links as sl
from mycomap_vision.api import create_app
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.signin import SigninConfig

ATLAS = "https://atlas.mycomap.org/taxa/A%20x"
LIBRARY = "https://library.mycomap.org/names/1"
DATAMINE = "https://mycomap.org/species/A%20x?tab=datamine"


class FakeOrg:
    def __init__(self, answer=None, fail=False):
        self.asked, self.answer, self.fail = [], answer, fail

    def __call__(self, name):
        self.asked.append(name)
        if self.fail:
            raise ConnectionError("down")
        return self.answer if self.answer is not None else {
            "asked": name, "name": name, "atlasUrl": ATLAS, "dataMineUrl": None, "libraryUrl": LIBRARY}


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
    links = sl.SpeciesLinks(org, note=lambda s: None) if org is not None else False
    return create_app(tmp_path / "manifest.sqlite", root, backbone_loader=lambda n: Const(n),
                      limits=open_limits(), signin=signin, background=False, fungus_gate=None,
                      run_store=run_store, feedback_org=Roles(), note=lambda s: None,
                      find_context=False, species_links=links)


def test_anyone_who_can_open_a_run_gets_the_links_of_the_species_it_answered_with(conn, tmp_path):
    org = FakeOrg()
    app = site(conn, tmp_path, org)
    run = identify(person(app, "user-1"), lat="40.12345", lng="-82.98765").json()
    rid = run["run"]["id"]
    res = TestClient(app, base_url=HERE).get(f"/api/runs/{rid}/elsewhere")   # signed out, with the link
    assert res.status_code == 200, res.text
    names = res.json()["names"]
    assert names and set(names) == set(org.asked) and len(org.asked) <= sl.NAMES
    assert all(links == {"atlas": ATLAS, "library": LIBRARY} for links in names.values())
    assert "no-store" in res.headers["cache-control"]
    person(app, "user-2").get(f"/api/runs/{rid}/elsewhere")
    assert len(org.asked) == len(names), "each name is asked about once, whoever looks"


def test_a_failure_shows_no_links_and_the_run_opens_as_ever(conn, tmp_path):
    app = site(conn, tmp_path, FakeOrg(fail=True))
    who = person(app, "user-1")
    rid = identify(who).json()["run"]["id"]
    res = who.get(f"/api/runs/{rid}/elsewhere")
    assert (res.status_code, res.json()) == (200, {"names": {}})
    assert who.get(f"/api/runs/{rid}").status_code == 200


def test_off_the_route_is_404(conn, tmp_path):
    who = person(site(conn, tmp_path, None), "user-1")
    rid = identify(who).json()["run"]["id"]
    assert who.get(f"/api/runs/{rid}/elsewhere").status_code == 404


def test_a_name_that_is_not_in_a_kept_run_cannot_be_looked_up(conn, tmp_path):
    org = FakeOrg()
    who = person(site(conn, tmp_path, org), "user-1")
    assert who.get("/api/runs/AAAAAAAAAAAAAAAA/elsewhere?name=Amanita%20muscaria").status_code == 404
    assert org.asked == []


def test_only_the_top_species_are_asked_about_and_none_for_what_is_no_fungus():
    assert sl.names_of(RUN) == ["Russula sp. 'CA23'", "Russula emetica", "Russula fragilis"]
    gone = json.loads(json.dumps(RUN))
    gone["models"][0]["result"]["gate"]["verdict"] = "not_fungus"
    assert sl.names_of(gone) == [] and sl.names_of({}) == []


@pytest.mark.parametrize("url", ["javascript:alert(1)", "http://atlas.mycomap.org/taxa/x", "//atlas.mycomap.org/",
                                 "https://atlas.mycomap.org.example.com/", "https://x@example.com/", "https://[", 7, None])
def test_only_https_addresses_of_mycomaps_own_sites_become_links(url):
    assert sl.shown({"atlasUrl": url, "dataMineUrl": url, "libraryUrl": url}) == {}
    assert sl.shown({"dataMineUrl": DATAMINE}) == {"datamine": DATAMINE}


def test_answers_are_kept_and_after_a_failure_mycomap_org_gets_a_rest():
    now = [0.0]
    org = FakeOrg()
    links = sl.SpeciesLinks(org, note=lambda s: None, clock=lambda: now[0])
    assert links.of("A x") == links.of("A x") == {"atlas": ATLAS, "library": LIBRARY}
    assert org.asked == ["A x"]
    org.fail, now[0] = True, sl.KEEP_SECONDS + 1.0
    assert links.of("A x") == {"atlas": ATLAS, "library": LIBRARY}, "the last answer stays"
    assert links.of("B y") == {} and org.asked == ["A x", "A x"], "nothing more is asked for a while"
    org.fail, now[0] = False, now[0] + sl.REST_SECONDS + 1
    assert links.of("B y") == {"atlas": ATLAS, "library": LIBRARY}


@pytest.fixture
def org_site():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            server.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            self.send_response(server.status)
            self.end_headers()
            self.wfile.write(server.body)

        def log_message(self, *_):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.status, server.body = [], 200, b"{}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_mycomap_org_is_sent_the_species_name_and_no_key(org_site, monkeypatch):
    monkeypatch.setenv("MV_ORG_VISION_KEY", "a-secret-key")
    get = sl.org_getter(f"http://127.0.0.1:{org_site.server_port}/")
    org_site.body = json.dumps({"atlasUrl": ATLAS}).encode()
    assert get("Russula sp. 'CA23'") == {"atlasUrl": ATLAS}
    path, headers = org_site.seen[0]
    assert path == "/api/species-links?name=Russula+sp.+%27CA23%27"
    assert headers["user-agent"] == config.USER_AGENT
    assert not {"authorization", "cookie", "referer"} & set(headers) and "a-secret-key" not in str(headers)
    org_site.status, org_site.body = 404, b"<!doctype html>"
    assert get("Nothing here") == {}, "a species it doesn't have, or an address it doesn't have yet"
    for status, body in ((503, b"{}"), (200, b"<!doctype html>"), (200, b"[]"), (302, b"")):
        org_site.status, org_site.body = status, body
        with pytest.raises(Exception):
            get("Russula emetica")


def test_on_where_mycomap_org_is_set_and_off_with_the_setting(monkeypatch):
    monkeypatch.delenv("MV_ORG_BASE_URL", raising=False)
    monkeypatch.delenv("MV_SPECIES_LINKS", raising=False)
    assert sl.SpeciesLinks.from_settings() is None
    monkeypatch.setenv("MV_ORG_BASE_URL", "https://org.example")
    assert isinstance(sl.SpeciesLinks.from_settings(), sl.SpeciesLinks)
    monkeypatch.setenv("MV_SPECIES_LINKS", "0")
    assert sl.SpeciesLinks.from_settings() is None
