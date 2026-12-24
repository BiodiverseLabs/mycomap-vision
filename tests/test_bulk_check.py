"""Check a list (POST /api/identify/bulk): one observation of a list, in short, with
mycomap.org's collection recommendation, never ahead of people waiting for one answer."""

import json
import threading

import pytest
from test_api_v1_by_observation import fetcher
from test_find_context import FakeOrg
from test_run_links import person, site as run_site, visitor

from mycomap_vision import api, find_context as fc, guards, identifylog, workqueue


@pytest.fixture
def org(monkeypatch):
    """mycomap.org's find-context route, turned on for every app made here."""
    fake = FakeOrg()
    monkeypatch.setattr(fc.FindContext, "from_settings",
                        classmethod(lambda cls, note=print: cls(fake, note=lambda s: None)))
    return fake


def site(conn, tmp_path, **kw):
    f = fetcher()
    app, store, _ = run_site(conn, tmp_path, by_observation=True, observation_fetcher=f, **kw)
    return app, store, f


def check(client, number, **body):
    return client.post("/api/identify/bulk", json={"source": "inat", "id": number, **body})


def test_a_check_gives_the_answer_its_link_and_the_recommendation_and_no_more(conn, tmp_path, org):
    app, store, _ = site(conn, tmp_path)
    res = check(person(app, "user-1"), "555")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["recommendation"]["status"] == "ready"
    assert body["recommendation"]["importance"]["level"] == "high"
    assert body["result"]["ranks"]["species"][0]["name"]
    assert store.get(body["run"]["id"])["owner"]["id"] == "user-1"
    assert set(body["result"]) == {"ranks", "likely", "gate", "photos", "other_life",
                                   "confidence_withheld"}
    assert body["observation"]["photo"] is None, "all rights reserved: never shown"
    assert "40.12" not in res.text and "latitude" not in res.text


def test_a_check_and_the_identify_page_share_one_kept_answer(conn, tmp_path, org):
    app, _, f = site(conn, tmp_path)
    who = person(app, "user-1")
    first = who.post("/api/identify/observation", json={"source": "inat", "id": "555"}).json()
    read = len(f.session.log)
    again = check(person(app, "user-2"), "555").json()
    assert again["cached"] is True and again["run"] == first["run"]
    assert len(f.session.log) == read, "nothing is read from iNaturalist again"
    assert check(who, "555", rerun=True).json()["cached"] is False


def test_checks_use_neither_the_identify_limit_nor_its_places(conn, tmp_path, org, monkeypatch):
    monkeypatch.setattr(guards.Gate, "enter", lambda self: False)
    app, _, _ = site(conn, tmp_path)
    who = person(app, "user-1")
    assert who.post("/api/identify/observation",
                    json={"source": "inat", "id": "555"}).status_code == 503
    assert check(who, "555").status_code == 200


def test_a_check_waits_behind_people(conn, tmp_path, org, monkeypatch):
    ranks = []
    run = workqueue.ModelQueue.run
    monkeypatch.setattr(workqueue.ModelQueue, "run",
                        lambda self, job, *a, **k: ranks.append(job.rank) or run(self, job, *a, **k))
    app, _, _ = site(conn, tmp_path)
    who = person(app, "user-1")
    assert check(who, "555").status_code == 200
    who.post("/api/identify/observation", json={"source": "inat", "id": "555", "rerun": True})
    assert ranks == [workqueue.AUTOMATIC, workqueue.PERSON]


def test_checks_are_limited_per_person(conn, tmp_path, org, monkeypatch):
    monkeypatch.setattr(api, "BULK_PER_HOUR", 1)
    app, _, _ = site(conn, tmp_path)
    who = person(app, "user-1")
    assert check(who, "555").status_code == 200
    refused = check(who, "555")
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
    assert check(person(app, "user-2"), "555").status_code == 200


def test_a_check_needs_sign_in(conn, tmp_path, org):
    app, _, _ = site(conn, tmp_path)
    assert check(visitor(app), "555").status_code == 401


@pytest.mark.parametrize("number,status", [("404404", 404), ("557", 422), ("558", 422), ("x", 400)])
def test_an_observation_that_cannot_be_checked_says_so(conn, tmp_path, org, number, status):
    app, _, _ = site(conn, tmp_path)
    assert check(person(app, "user-1"), number).status_code == status


def test_a_check_is_logged_on_its_own_path(conn, tmp_path, org, monkeypatch):
    paths = []
    log = identifylog.IdentifyLog.record
    monkeypatch.setattr(identifylog.IdentifyLog, "record",
                        lambda self, path, **k: paths.append((path, k.get("fresh"))) or log(self, path, **k))
    app, _, _ = site(conn, tmp_path)
    who = person(app, "user-1")
    check(who, "555")
    check(who, "555")
    assert paths == [("site_bulk", True), ("site_bulk", False)]


RUN = {"owner": {"id": "u"}, "context_used": {"latitude": 40.1, "longitude": -83.0}, "photos": 2,
       "models": [{"result": {"gate": {"verdict": "fungus"},
                              "ranks": {"species": [{"name": "A x", "confidence": 0.9}]}}}]}


@pytest.mark.parametrize("change,fail,status", [
    ({}, False, "ready"),
    ({"context_used": {}}, False, "no_place"),
    ({"owner": None}, False, "no_owner"),
    ({}, True, "unavailable"),
    ({"models": [{"result": {"gate": {"verdict": "not_fungus"}}}]}, False, "not_fungus"),
])
def test_a_missing_recommendation_says_why(change, fail, status):
    finder = fc.FindContext(FakeOrg(fail=fail), note=lambda s: None)
    assert finder.recommendation("r", {**json.loads(json.dumps(RUN)), **change})["status"] == status


def test_two_lists_take_turns_and_a_long_line_is_refused():
    line = guards.Line(max_waiting=1, seconds=5)
    order, inside, go = [], threading.Event(), threading.Event()

    def first():
        with line.turn():
            inside.set()
            go.wait(5)
            order.append("first")

    def second():
        with line.turn():
            order.append("second")
    a, b = threading.Thread(target=first), threading.Thread(target=second)
    a.start()
    assert inside.wait(5)
    b.start()
    while line.waiting < 1:
        pass
    with pytest.raises(guards.LineFull):
        with line.turn():
            pass
    go.set()
    a.join(5)
    b.join(5)
    assert order == ["first", "second"]
    short = guards.Line(max_waiting=1, seconds=0.01)
    with short.turn(), pytest.raises(guards.LineFull):
        with short.turn():
            pass
    with short.turn():
        pass
