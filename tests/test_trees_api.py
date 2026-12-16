"""POST /api/trees/identify (trees_api.py): open to treebarkid.com's visitors, limited, behind
fungus identifications, and keeping nothing."""

import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import open_limits, png
from test_models_and_scoreboard import Const, seed_two_species
from test_signin import HERE, PUBLIC_KEY
from test_trees import identifier, photo

from mycomap_vision import api, guards, trees_api, workqueue
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.signin import CookieSigner, SigninConfig

SITE = {"Origin": "https://treebarkid.com"}
BEECH, OAKS, HAND = 200, 100, 50                 # test photos by red value


class OnTreeBase(Const):
    """A fungus fine-tune on BioCLIP 2.5 whose frozen vectors are tree photos by colour."""

    def encode_base(self, items):
        shown = {BEECH: photo(fg=1.0), OAKS: photo(qr=1.0, qv=0.99),
                 HAND: photo(thing=1.0)}
        return np.stack([shown[int(round(float(np.asarray(i)[..., 0].mean())))] for i in items])


def make(conn, tmp_path, monkeypatch, loader=OnTreeBase, tree_identifier="stub", base=None,
         **kw):
    store = seed_two_species(conn, tmp_path)
    embed_photos(conn, store, Const("m1"),
                 photos_to_embed(conn, "m1", "large", store.location, "local"),
                 tmp_path / "emb" / "m1", log=lambda s: None)
    conn.commit()
    monkeypatch.setattr(api.servedbases.Readers, "base",
                        lambda self, b: base or api.trees.BASE)
    return TestClient(api.create_app(
        tmp_path / "manifest.sqlite", tmp_path / "emb", backbone_loader=loader,
        limits=open_limits(), background=False, note=lambda s: None,
        tree_identifier=identifier() if tree_identifier == "stub" else tree_identifier, **kw))


def ask(client, *reds, region="", headers=SITE):
    return client.post(trees_api.PATH, headers=headers, data={"region": region},
                       files=[("photos", (f"{r}.png", png(r), "image/png")) for r in reds])


@pytest.fixture
def client(conn, tmp_path, monkeypatch):
    return make(conn, tmp_path, monkeypatch)


def test_a_bark_photo_gets_a_tree(client):
    r = ask(client, BEECH, region="in")
    assert r.status_code == 200
    assert r.json()["answer"]["name"] == "Fagus grandifolia" and r.json()["region"] == "IN"


def test_the_photos_are_read_as_one_tree(client):
    out = ask(client, OAKS, HAND).json()
    assert out["answer"]["common"] == "red oak group"
    assert [p["used"] for p in out["photos"]] == [True, False]


def test_it_is_off_unless_turned_on(conn, tmp_path, monkeypatch):
    monkeypatch.delenv("MV_TREES", raising=False)
    assert ask(make(conn, tmp_path, monkeypatch, tree_identifier=True), BEECH
               ).status_code in (404, 405)


def test_it_needs_no_account_where_every_other_route_does(conn, tmp_path, monkeypatch):
    signin = SigninConfig(mode="all", origin=HERE, public_key=PUBLIC_KEY, secret=b"s" * 32)
    client = make(conn, tmp_path, monkeypatch, signin=signin)
    assert ask(client, BEECH).status_code == 200
    assert client.post("/api/identify", files={"photos": ("a.png", png(1), "image/png")}
                       ).status_code == 401


def test_only_a_listed_site_s_pages_may_ask(client):
    ok = ask(client, BEECH)
    assert ok.headers["access-control-allow-origin"] == SITE["Origin"]
    other = ask(client, BEECH, headers={"Origin": "https://example.org"})
    assert other.status_code == 403 and "access-control-allow-origin" not in other.headers


def test_the_browser_s_first_question_is_answered_for_a_listed_site_only(client):
    assert client.options(trees_api.PATH, headers=SITE).status_code == 204
    r = client.options(trees_api.PATH, headers={"Origin": "https://example.org"})
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers


def test_a_refusal_can_be_read_by_the_page(client):
    r = ask(client, BEECH, region="ZZ")
    assert r.status_code == 400
    assert r.headers["access-control-allow-origin"] == SITE["Origin"]


def test_no_other_route_is_opened_to_the_other_site(client):
    assert "access-control-allow-origin" not in client.get("/api/health", headers=SITE).headers


def test_at_most_three_photos(client):
    assert ask(client, *[BEECH] * 3).status_code == 200
    assert ask(client, *[BEECH] * 4).status_code == 400


def test_a_file_that_is_not_a_photo_is_refused(client):
    r = client.post(trees_api.PATH, headers=SITE, files={"photos": ("a.jpg", b"no", "image/jpeg")})
    assert r.status_code == 400


def test_one_address_can_ask_only_so_often(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("MV_TREES_RATE", "2/600")
    client = make(conn, tmp_path, monkeypatch)
    assert [ask(client, BEECH).status_code for _ in range(3)] == [200, 200, 429]
    assert int(ask(client, BEECH).headers["retry-after"]) > 0


def test_everyone_together_can_ask_only_so_often_in_a_day(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("MV_TREES_DAILY", "1")
    client = make(conn, tmp_path, monkeypatch)
    assert [ask(client, BEECH).status_code for _ in range(2)] == [200, 429]


def test_it_gives_way_to_fungus_identifications(client, monkeypatch):
    seen = []

    def busy(interactive=True, rank=None):
        seen.append(interactive)
        raise workqueue.Busy(30)
    monkeypatch.setattr(client.app.state.model_queue, "admit", busy)
    r = ask(client, BEECH)
    assert r.status_code == 503 and int(r.headers["retry-after"]) >= 30
    assert seen == [False]


def test_it_waits_behind_fungus_identifications_already_in_the_queue(client, monkeypatch):
    queue, jobs = client.app.state.model_queue, []
    run = queue.run
    monkeypatch.setattr(queue, "run", lambda job: (jobs.append(job), run(job))[1])
    assert ask(client, BEECH).status_code == 200
    assert [(job.interactive, job.rank) for job in jobs] == [(False, workqueue.TREE)]


def test_a_fungus_identification_waits_for_one_tree_photo_at_most(client, monkeypatch):
    queue, order = client.app.state.model_queue, []
    run, waiting = queue.run, []

    def fungus():
        run(workqueue.Job(key="fungus", photos=1, embed=lambda: np.zeros((1, 2)),
                          search=lambda v: v, finish=lambda v, s: order.append("fungus")))

    def watch(job):
        embed = job.embed

        def embed_and_note():
            order.append("tree")
            if not waiting:                        # it arrives while the first photo is read
                waiting.append(threading.Thread(target=fungus))
                waiting[0].start()
                while not queue.state()["queued_jobs"]:
                    pass
            return embed()
        job.embed = embed_and_note
        return run(job)
    monkeypatch.setattr(queue, "run", watch)
    assert ask(client, *[BEECH] * 3).status_code == 200
    waiting[0].join(10)
    assert order == ["tree", "fungus", "tree", "tree"]


def test_its_time_does_not_count_as_a_fungus_identification_s(client):
    before = client.app.state.model_queue.state()
    ask(client, BEECH)
    after = client.app.state.model_queue.state()
    assert after["embed_seconds_per_photo"] == before["embed_seconds_per_photo"]
    assert after["search_seconds"] == before["search_seconds"]


def test_waiting_tree_requests_never_hold_more_than_a_few_threads(client):
    gate, release = threading.Event(), threading.Event()
    queue = client.app.state.model_queue
    run = queue.run

    def slow(job):
        gate.set()
        release.wait(10)
        return run(job)
    queue.run = slow
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(ask(client, BEECH).status_code))
               for _ in range(trees_api.MAX_WAITING)]
    for t in threads:
        t.start()
    gate.wait(10)
    while sum(t.is_alive() for t in threads) < trees_api.MAX_WAITING:
        pass
    import time
    time.sleep(0.5)                                # the others have reached the line
    assert ask(client, BEECH).status_code == 503
    release.set()
    for t in threads:
        t.join(20)
    assert codes == [200] * trees_api.MAX_WAITING


def test_no_second_model_is_loaded_for_trees(conn, tmp_path, monkeypatch):
    client = make(conn, tmp_path, monkeypatch, base="bioclip-2-336")
    assert ask(client, BEECH).status_code == 503


def test_a_model_that_cannot_give_the_frozen_vector_answers_no_tree(conn, tmp_path, monkeypatch):
    class NoFork(Const):
        def encode_base(self, items):
            return None
    client = make(conn, tmp_path, monkeypatch, loader=NoFork)
    assert ask(client, BEECH).status_code == 503


def test_nothing_of_a_request_is_kept(client, tmp_path):
    def files():
        return {p: p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()}
    before = files()
    ask(client, BEECH, region="IN")
    assert files() == before


def test_the_page_can_read_the_states_it_may_offer(client):
    r = client.get(trees_api.REGIONS_PATH, headers=SITE).json()
    assert r["regions"]["IN"] == "Indiana" and r["max_photos"] == 3
