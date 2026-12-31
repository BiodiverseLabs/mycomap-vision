"""A find's photos in one trip to the GPU worker (homegpu.Hub.ahead): the same vectors, the same
safeguards, and what the trips and the checks leave in the private records."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_api import post_photos
from test_homegpu import (KEY, Hybrid, Model, Running, T, hub_of, logged, photos, site,  # noqa: F401
                          weights)

from mycomap_vision import homegpu, homegpu_api, homeworker


class Gate(Model):
    """A second model, for the not-a-fungus check's own pass."""
    name = "g1"

    def encode_base(self, items):
        return self.encode(items) * 3


class Engines:
    """homeworker.Engine without torch, holding several models."""
    def __init__(self, weights, *models):
        self.models = {m.name: m for m in models}
        self.weights = {m.name: weights for m in models}
        self.sizes = []

    def run(self, backbone, kind, pixels):
        self.sizes.append(len(pixels))
        m = self.models[backbone]
        out = getattr(m, kind)([T(x) for x in homegpu.to_input(
            pixels, *homegpu.normalisation(m.transform))])
        names = homegpu.KINDS[kind]
        return {n: np.asarray(a, np.float32)
                for n, a in zip(names, out if len(names) > 1 else (out,))}


def pair(hub, weights):
    here, gate = Model(), Gate()
    return here, gate, [(hub.wrap(here), "encode_with_base"), (hub.wrap(gate), "encode_base")]


def read(wants, images):
    """As embed_one does: photo by photo, the model's pass and then the gate's."""
    out = []
    for im in images:
        for model, kind in wants:
            got = getattr(model, kind)([model.prepare(im)])
            out += list(got) if isinstance(got, tuple) else [got]
    return out


def trips(run):
    """The jobs the worker was given."""
    return [homegpu.unpack(out) for path, _, out in run.sent if path.endswith("/next") and out]


def same(a, b):
    return len(a) == len(b) and all((x == y).all() for x, y in zip(a, b))


# --- one trip ------------------------------------------------------------------------------------

def test_a_find_goes_in_one_trip_and_each_square_once(weights):
    hub, ims = hub_of(), photos(5)
    here, gate, wants = pair(hub, weights)
    want = read([(Model(), "encode_with_base"), (Gate(), "encode_base")], ims)
    eng = Engines(weights, Model(), Gate())
    with Running(hub, eng) as run:
        with hub.ahead(wants, ims):
            got = read(wants, ims)
        jobs = trips(run)
    assert same(got, want) and len(jobs) == 1
    header, arrays = jobs[0]
    assert len(arrays) == 5 and set(header) == {"id", "passes", "squares"}         # and no more
    assert [homegpu.unsqueeze(arrays[f"s{i}"], header["squares"][i]).tolist()
            for i in range(5)] == [p.tolist() for p in ims]
    assert header["passes"] == [["m1", "encode_with_base", [0, 1, 2, 3, 4]],
                                ["g1", "encode_base", [0, 1, 2, 3, 4]]]
    assert set(eng.sizes) == {1}                                   # a photo's vector is its own
    assert (here.calls, gate.calls) == (1, 1)                      # each pass's first, checked
    assert hub.used == 8 and hub.state()["checked"] == 2


def test_vectors_sent_ahead_are_gone_when_the_find_has_been_read(weights):
    hub, ims = hub_of(), photos(2)
    _, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        with hub.ahead(wants, ims):
            with hub.ahead(wants, ims):                            # embed_one's own, inside
                read(wants, ims)
        assert hub._ahead is None and len(trips(run)) == 1
        read(wants, ims[:1])
        assert len(trips(run)) == 3                                # two passes, asked one by one


def test_only_the_very_pixels_model_and_pass_are_picked_up(weights):
    hub, ims = hub_of(), photos(2)
    here, _, wants = pair(hub, weights)
    other = photos(1, seed=9)[0]
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        with hub.ahead(wants[:1], ims):
            assert same(read(wants[:1], [other]), read([(Model(), "encode_with_base")], [other]))
            model = wants[0][0]
            assert (model.encode([model.prepare(ims[0])]) == Model().encode([here.prepare(ims[0])])).all()
        assert len(trips(run)) == 3


def test_a_big_find_goes_as_several_jobs(weights, monkeypatch):
    hub, ims = hub_of(), photos(5)
    _, _, wants = pair(hub, weights)
    monkeypatch.setattr(homegpu, "MAX_JOB", 250)                  # two squares of 108 bytes
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        with hub.ahead(wants, ims):
            got = read(wants, ims)
        assert [len(a) for _, a in trips(run)] == [2, 2, 1]
    assert same(got, read([(Model(), "encode_with_base"), (Gate(), "encode_base")], ims))


def test_the_same_photo_twice_travels_once(weights):
    hub, (im,) = hub_of(), photos(1)
    _, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        with hub.ahead(wants, [im, im.copy()]):
            got = read(wants, [im, im.copy()])
        assert [len(a) for _, a in trips(run)] == [1]
    assert same(got[:3], got[3:])


# --- the squares arrive exactly --------------------------------------------------------------------

def test_a_square_survives_its_packing_and_a_changed_one_is_refused():
    pytest.importorskip("PIL")
    rng = np.random.default_rng(3)
    smooth = np.broadcast_to(np.arange(64, dtype=np.uint8) * 3, (3, 64, 64)).copy()
    for px in (smooth, rng.integers(0, 256, (3, 40, 50), dtype=np.uint8)):
        sent = homegpu.squeeze(px, True)
        assert (homegpu.unsqueeze(sent, homegpu.digest(px)) == px).all()
        assert homegpu.squeeze(px, False) is px
    small = homegpu.squeeze(smooth, True)
    assert small.ndim == 1 and small.nbytes < smooth.nbytes / 5
    grey = rng.integers(0, 256, (1, 8, 8), dtype=np.uint8)         # not three colours: as it is
    assert homegpu.squeeze(grey, True) is grey
    changed = smooth.copy()
    changed[0, 0, 0] ^= 1
    with pytest.raises(ValueError):
        homegpu.unsqueeze(homegpu.squeeze(changed, True), homegpu.digest(smooth))


# --- older sites and older workers ---------------------------------------------------------------

def test_an_older_worker_gets_one_pass_at_a_time(weights):
    hub, ims = hub_of(), photos(2)
    _, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        run.worker.can = []
        time.sleep(0.4)                                            # its first polls have closed
        while not hub.state()["waiting"]:
            time.sleep(0.005)
        hub._seen.clear()
        with hub.ahead(wants, ims):
            got = read(wants, ims)
        assert [set(h) for h, _ in trips(run)] == [{"id", "backbone", "kind"}] * 4
    assert same(got, read([(Model(), "encode_with_base"), (Gate(), "encode_base")], ims))


def test_an_older_worker_beside_a_newer_one_is_not_given_the_find(weights):
    hub, models = hub_of(poll_seconds=0.05), {"m1": weights}
    job = homegpu.Job("1", "m1", "", None, needs=models, asks=frozenset({homegpu.FIND}),
                      passes=[("m1", "encode", [0])])
    hub._todo.append(job)
    assert hub.next_job("old", models) is None
    assert hub.next_job("new", {"m1": "0" * 64}, frozenset({homegpu.FIND})) is None
    assert hub.next_job("new", models, frozenset({homegpu.FIND, homegpu.WEBP})) is job


def test_an_older_site_still_gets_its_passes(weights):
    """What a site from before whole finds sends, and what it reads of the answer."""
    sent = []

    def post(path, body, timeout):
        if path.endswith("/next"):
            assert json.loads(body)["models"]
            return 200, homegpu.pack({"id": "4", "backbone": "m1", "kind": "encode"},
                                     {"pixels": np.stack(photos(2))})
        sent.append((path, *homegpu.unpack(body)))
        return 200, b"{}"
    worker = homeworker.Worker("http://127.0.0.1", KEY, Engines(weights, Model()), post=post,
                               log=lambda s: None)
    assert worker.once()
    (path, header, arrays), = sent
    assert path.endswith("/result/4") and header["session"] == worker.session
    assert arrays["vector"].shape == (2, 4) and "error" not in header


def test_a_worker_without_the_gates_model_gets_the_rest(weights):
    hub, ims = hub_of(), photos(2)
    here, gate, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model())) as run:
        with hub.ahead(wants, ims):
            got = read(wants, ims)
        assert len(trips(run)) == 1 and len(trips(run)[0][0]["passes"]) == 1
    assert same(got, read([(Model(), "encode_with_base"), (Gate(), "encode_base")], ims))
    assert (here.calls, gate.calls) == (1, 2)


# --- it can't fail an identification ---------------------------------------------------------------

def test_with_nobody_there_nothing_is_prepared_twice_or_waited_for(weights):
    hub, ims = hub_of(), photos(3)
    here, gate, wants = pair(hub, weights)
    made = []
    here.prepare = lambda im, real=here.prepare: made.append(1) or real(im)
    t = time.monotonic()
    with hub.ahead(wants, ims):
        read(wants, ims)
    assert (here.calls, gate.calls, len(made)) == (3, 3, 3) and time.monotonic() - t < 0.2
    assert hub.state()["failed"] == 0 and hub._todo == []


@pytest.mark.parametrize("how", ["error", "short", "nan", "silent", "one of two"])
def test_a_failed_trip_rests_the_worker_once_and_all_is_made_here(weights, how, monkeypatch):
    hub, ims = hub_of(poll_seconds=2.0), photos(3)
    here, gate, wants = pair(hub, weights)
    real_wait = threading.Event.wait
    monkeypatch.setattr(threading.Event, "wait",                   # the limit, sooner
                        lambda self, t=None: real_wait(self, None if t is None else min(t, 0.3)))
    if how == "one of two":
        monkeypatch.setattr(homegpu, "MAX_JOB", 250)

    def bad():
        job = hub.next_job("s", {"m1": weights, "g1": weights}, frozenset({homegpu.FIND}))
        n = len(job.squares)
        good = {"0.vector": np.ones((n, 4), np.float32), "0.base": np.ones((n, 4), np.float32),
                "1.base": np.ones((n, 4), np.float32)}
        if how == "error":
            hub.finish(job.id, "s", None, "OutOfMemoryError")
        elif how == "short":
            hub.finish(job.id, "s", {**good, "1.base": good["1.base"][1:]}, None)
        elif how == "nan":
            hub.finish(job.id, "s", {**good, "1.base": good["1.base"] * np.nan}, None)
        elif how == "one of two":
            hub.finish(job.id, "s", good, None)
    t = threading.Thread(target=bad)
    t.start()
    while not hub.state()["waiting"]:
        time.sleep(0.005)
    start = time.monotonic()
    with hub.ahead(wants, ims):
        got = read(wants, ims)
    t.join(5)
    assert time.monotonic() - start < 1
    assert same(got, read([(Model(), "encode_with_base"), (Gate(), "encode_base")], ims))
    s = hub.state()
    assert s["failed"] == 1 and s["resting"] and (here.calls, gate.calls) == (3, 3)
    assert hub._todo == [] and hub._taken == {} and hub.used == 0


def test_a_photo_that_cannot_be_prepared_fails_as_it_always_did(weights):
    hub, ims = hub_of(), photos(2)
    _, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())):
        with pytest.raises(ValueError):
            with hub.ahead(wants, ["not a photo"]):                # said, and gone on
                read(wants, ["not a photo"])
        with hub.ahead(wants, ims):
            read(wants, ims)
    assert hub.state()["failed"] == 0 and hub._ahead is None


# --- the checks --------------------------------------------------------------------------------------

def test_a_wrong_worker_is_locked_out_and_nothing_else_it_sent_is_used(weights, tmp_path):
    lock, ims = tmp_path / "lock.json", photos(4)
    hub = hub_of(lock_file=lock)
    here, gate, wants = pair(hub, weights)
    bad = Engines(weights, Model(), Gate(off=5.0))                 # right for one model only
    with Running(hub, bad):
        with hub.ahead(wants, ims):
            first = read(wants, ims[:1])                           # m1 passes, g1 does not
            assert hub.locked_out() and hub.used == 0
            lock.unlink()                                          # let back in, in mid-find
            hub._rest_until = hub.clock() + 60                     # and asked nothing new
            rest = read(wants[:1], ims[1:])                        # not even its right ones
    good = [(Model(), "encode_with_base"), (Gate(), "encode_base")]
    assert same(first + rest, read(good, ims[:1]) + read(good[:1], ims[1:]))
    assert hub.used == 0 and (here.calls, gate.calls) == (4, 1)


def test_a_key_locked_out_in_mid_find_has_none_of_its_vectors_used(weights, tmp_path):
    lock, ims = tmp_path / "lock.json", photos(3)
    hub = hub_of(lock_file=lock)
    here, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())):
        with hub.ahead(wants, ims):
            read(wants, ims[:2])
            assert hub.used == 2
            lock.write_text("{}")
            read(wants, ims[2:])
    assert hub.used == 2 and here.calls == 2


def test_each_pass_of_each_photo_may_be_checked(weights):
    draws = iter([0.9, 0.9, 0.01, 0.9, 0.9, 0.9])                  # photo 3's first pass
    hub, ims = hub_of(draw=lambda: next(draws)), photos(4)
    here, gate, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())) as run:
        with hub.ahead(wants, ims):
            read(wants, ims)
        assert "check" not in json.dumps([h for h, _ in trips(run)])     # it is never told
    assert (here.calls, gate.calls) == (2, 1) and hub.used == 5


def test_how_close_a_passed_check_came_is_kept(weights):
    said = []
    hub, ims = hub_of(note=said.append), photos(2)
    _, _, wants = pair(hub, weights)
    assert hub.state()["checks_passed"] == {"lowest_cosine": None, "last": []}
    with Running(hub, Engines(weights, Model(), Gate(off=0.02))) as run:       # near, not equal
        with hub.ahead(wants, ims):
            read(wants, ims)
        name = homegpu.short(run.worker.session)
    kept = hub.state()["checks_passed"]
    assert [(c["model"], c["pass"], c["session"]) for c in kept["last"]] == [
        ("m1", "encode_with_base", name), ("g1", "encode_base", name)]
    assert kept["last"][0]["cosine"] == 1.0 and 0.999 <= kept["last"][1]["cosine"] < 1.0
    assert kept["lowest_cosine"] == kept["last"][1]["cosine"]
    assert sum("check passed" in s and "cosine" in s and name in s for s in said) == 2


def test_the_lockout_record_says_whose_answers_were_used(weights, tmp_path):
    lock = tmp_path / "lock.json"
    hub, ims = hub_of(lock_file=lock), photos(3)
    _, _, wants = pair(hub, weights)
    with Running(hub, Engines(weights, Model(), Gate())) as good:
        with hub.ahead(wants, ims):
            read(wants, ims)
    with Running(hub, Engines(weights, Model(off=5.0), Gate())) as bad:
        hub._seen.clear()
        with hub.ahead(wants, ims):
            read(wants, ims)
    said, a, b = json.loads(lock.read_text()), *(homegpu.short(r.worker.session) for r in (good, bad))
    assert said["session"] == b != a and said["session_last_check_passed"] is None
    assert said["answers_used_since"] == 4 and said["answers_used_since_from_this_session"] == 0
    assert list(said["answers_used_since_by_session"]) == [a]
    assert said["answers_used_since_by_session"][a]["answers"] == 4
    assert good.worker.session not in lock.read_text() and said["last_check_passed"]


# --- where the time went ---------------------------------------------------------------------------

def test_a_trip_tells_the_internet_from_the_worker_and_the_box(weights):
    hub, ims = hub_of(), photos(2)
    _, _, wants = pair(hub, weights)

    class Slow(Engines):
        def run(self, *a):
            time.sleep(0.03)
            return super().run(*a)
    with Running(hub, Slow(weights, Model(), Gate())) as run:
        real = run.worker._post

        def far(path, body, timeout):                              # 50 ms there, 50 ms back
            if path.endswith("/next"):
                got = real(path, body, timeout)
                time.sleep(0.05 if got[1] else 0)
                return got
            time.sleep(0.05)
            return real(path, body, timeout)
        run.worker._post = far
        time.sleep(0.4)
        for _ in range(3):
            with hub.ahead(wants, ims):
                read(wants, ims)
    t = hub.state()["trips"]
    assert t["count"] == 3 and len(t["last"]) == 3
    (typical,) = t["typical"]
    assert (typical["photos"], typical["trips"], t["last"][-1]["passes"]) == (2, 3, 2)
    assert 120 <= typical["worker_ms"] < 220 and 95 <= typical["internet_ms"] < 220
    assert typical["round_trip_ms"] >= typical["worker_ms"] + typical["internet_ms"] - 2


@pytest.mark.parametrize("ms", ["9", -1, 1e12, None, [1], float("nan")])
def test_a_time_that_makes_no_sense_is_left_out(ms):
    app, hub = FastAPI(), hub_of()
    homegpu_api.add_routes(app, hub)
    hub._taken["1"] = job = homegpu.Job("1", "m1", "encode", None, session="s")
    r = TestClient(app).post("/api/gpu-worker/result/1", content=homegpu.pack({"session": "s", "ms": ms}),
                             headers={"Authorization": f"Bearer {KEY}"})
    assert r.status_code == 200 and job.done.is_set() and job.worker_ms is None


def test_the_queue_plans_by_the_box_for_a_find_sent_ahead(weights, monkeypatch):
    """What the box alone would have taken: 3 s a pass, whatever the trip took."""
    now = [0.0]
    hub, ims = hub_of(clock=lambda: now[0]), photos(4)
    here, gate, wants = pair(hub, weights)
    monkeypatch.setattr(homegpu, "time", SimpleNamespace(
        monotonic=lambda: now[0], strftime=time.strftime, gmtime=time.gmtime))
    for m in (here, gate):
        def slow(items, real=m.encode):
            now[0] += 3.0 * len(items)
            return real(items)
        m.encode = slow
    there = Engines(weights, Model(), Gate())
    monkeypatch.setattr(hub, "_offer", lambda w: (w, frozenset({homegpu.FIND})))
    monkeypatch.setattr(hub, "_put", lambda jobs: put.extend(jobs) or True)
    put: list = []

    def wait(jobs, photos):
        now[0] += 0.5                                              # the trip
        w = homeworker.Worker("http://127.0.0.1", KEY, there, post=lambda *a: None)
        for j in jobs:
            j.session = "s"
            header, arrays = j.message()
            _, j.arrays = w._find(json.loads(json.dumps(header)), arrays)
        return None
    monkeypatch.setattr(hub, "_wait", wait)
    for _ in range(2):
        start, before = now[0], hub.displaced_seconds()
        with hub.ahead(wants, ims):
            read(wants, ims)
        took, alone = now[0] - start, now[0] - start + hub.displaced_seconds() - before
        assert alone == pytest.approx(4 * 2 * 3.0)
    assert took == pytest.approx(0.5)


# --- the site -----------------------------------------------------------------------------------------

def test_the_site_sends_a_find_in_one_trip_and_says_so_only_in_private(site):  # noqa: F811
    client, hub, engine = site
    alone = post_photos(client, [247, 240, 12], "m1/nearest").json()
    with Running(hub, engine) as run:
        post_photos(client, [30], "m1/nearest")                    # the first is checked
        n = len(trips(run))
        res = post_photos(client, [247, 240, 12], "m1/nearest")
        assert len(trips(run)) == n + 1 and len(trips(run)[-1][0]["squares"]) == 3

    def answer(d):
        return json.dumps({k: v for k, v in d.items() if "timing" not in k}, sort_keys=True)
    assert "worker" not in res.text and "trip" not in res.text and "cosine" not in res.text
    first, second = (r.get("results") or r.get("models") or [r] for r in (alone, res.json()))
    assert [m.get("ranks") for m in first] == [m.get("ranks") for m in second]
    assert logged(client) == [0, 0, 3]
    assert "gpu_worker" not in client.get("/api/health").text


def test_the_gates_pass_goes_along(weights):
    """The passes named ahead are the ones the reading makes (api.sent_ahead)."""
    from mycomap_vision.identify import Identifier
    ident = Identifier.__new__(Identifier)
    ident.backbone, ident.base_name = "m1", lambda: "b"
    assert Identifier.encode_kind(ident, Model()) == "encode_with_base"
    assert Identifier.encode_kind(ident, SimpleNamespace(base_name="b")) == "encode"
    ident.base_name = lambda: "another"
    assert Identifier.encode_kind(ident, Model()) == "encode"
    ident.base_name = lambda: None
    assert Identifier.encode_kind(ident, Model()) == "encode"


@pytest.mark.parametrize("n, slowest, limit", [(1, 0.9, 2.0), (5, 2.6, 4.0)])
def test_the_wait_for_a_lost_worker_is_short_but_not_for_a_slow_normal_trip(monkeypatch, n, slowest,
                                                                            limit):
    """`slowest`: the longest normal trips in the internet test of 2026-12-30."""
    hub, took = hub_of(), [slowest]
    job = homegpu.Job("1", "m1", "encode", None)
    monkeypatch.setattr(job.done, "wait", lambda t: t >= took[0])    # answered after so long
    assert hub._wait([job], n) is None
    took[0] = limit + 0.01
    assert hub._wait([job], n) == f"no answer in {limit:.1f} s"
