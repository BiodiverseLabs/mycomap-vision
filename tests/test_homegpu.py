"""Photos read on a trusted computer's GPU (homegpu.py, homeworker.py): an identification never
fails or changes because of it, and nothing but the model's input leaves the box."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_api import open_limits, post_photos
from test_models_and_scoreboard import Const, seed_two_species
from test_signin import HERE, PUBLIC_KEY

from mycomap_vision import finetune, homegpu, homegpu_api, homeworker
from mycomap_vision.api import create_app
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.signin import SigninConfig

KEY = "k" * 40
MEAN, STD = (0.48, 0.45, 0.40), (0.26, 0.26, 0.27)


class T:
    """A tensor stand-in (CI has no torch): what homegpu needs of one."""
    def __init__(self, a): self.a = np.asarray(a, np.float32)
    def numpy(self): return self.a


class Model:
    """A stand-in fine-tuned model: its vector is the photo's mean colour, plus `off`."""
    name, dim, base_name, device = "m1", 4, "b", "cpu"

    def __init__(self, off=0.0):
        self.off, self.calls = off, 0
        self.meta = {"weights": "m1.pt"}
        self.transform = SimpleNamespace(transforms=[SimpleNamespace(mean=MEAN, std=STD)])

    def prepare(self, image):
        px = np.asarray(image, np.uint8)
        mean, std = homegpu.normalisation(self.transform)
        return T(homegpu.to_input(px, mean, std))

    def encode(self, items):
        self.calls += 1
        x = np.stack([i.numpy() for i in items])
        return np.concatenate([x.mean((2, 3)) + self.off, np.ones((len(x), 1), np.float32)], 1)

    def encode_with_base(self, items):
        v = self.encode(items)
        return v, v * 2


class Engine:
    """homeworker.Engine without torch."""
    def __init__(self, model, weights):
        self.model, self.weights = model, {"m1": weights}

    def run(self, backbone, kind, pixels):
        mean, std = homegpu.normalisation(self.model.transform)
        out = getattr(self.model, kind)([T(x) for x in homegpu.to_input(pixels, mean, std)])
        names = homegpu.KINDS[kind]
        return {n: np.asarray(a, np.float32)
                for n, a in zip(names, out if len(names) > 1 else (out,))}


@pytest.fixture
def weights(tmp_path, monkeypatch):
    (tmp_path / "m1.pt").write_bytes(b"the weights")
    monkeypatch.setattr(finetune, "models_dir", lambda: tmp_path)
    return homegpu.file_sha256(tmp_path / "m1.pt")


def hub_of(**kw):
    kw = {"poll_seconds": 0.3, "note": lambda s: None, "draw": lambda: 1.0, **kw}
    return homegpu.Hub(KEY, **kw)


class Running:
    """A real Worker polling a real app through the test client."""
    def __init__(self, hub, engine, key=KEY):
        app = FastAPI()
        homegpu_api.add_routes(app, hub)
        self.sent = []
        client = TestClient(app)

        def post(path, body, timeout):
            r = client.post(path, content=body, headers={"Authorization": f"Bearer {key}"})
            self.sent.append((path, body, r.content))
            return r.status_code, r.content
        self.worker = homeworker.Worker("http://127.0.0.1", key, engine, post=post,
                                        log=lambda s: None)
        self.hub = hub

    def __enter__(self):
        self.thread = threading.Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        end = time.monotonic() + 5
        while not self.hub.state()["waiting"] and time.monotonic() < end and not self.worker.refused:
            time.sleep(0.01)
        return self

    def __exit__(self, *_):
        self.worker.stop.set()
        self.thread.join(5)
        end = time.monotonic() + 5                       # its last polls close
        while self.hub.state()["waiting"] and time.monotonic() < end:
            time.sleep(0.01)


def photos(n=2, seed=0):
    return list(np.random.default_rng(seed).integers(0, 256, (n, 3, 6, 6), dtype=np.uint8))


# --- exactness ---------------------------------------------------------------------------------

def test_every_8_bit_value_survives_the_trip_to_the_worker_exactly():
    mean, std = homegpu.normalisation(SimpleNamespace(transforms=[SimpleNamespace(mean=MEAN, std=STD)]))
    px = np.tile(np.arange(256, dtype=np.uint8).reshape(1, 1, 16, 16), (1, 3, 1, 1))
    x = homegpu.to_input(px, mean, std)
    back = homegpu.to_pixels(x, mean, std)
    assert (back == px).all()
    assert (homegpu.to_input(back, mean, std) == x).all()


def test_a_real_preprocessing_gives_the_same_input_on_both_sides():
    pytest.importorskip("torch")
    from PIL import Image
    from torchvision import transforms as tv
    t = tv.Compose([tv.Resize(32), tv.CenterCrop(32), tv.ToTensor(), tv.Normalize(MEAN, STD)])
    im = Image.fromarray(np.random.default_rng(1).integers(0, 256, (50, 70, 3), dtype=np.uint8))
    x, norm = t(im).numpy()[None], homegpu.normalisation(t)
    assert (homegpu.to_input(homegpu.to_pixels(x, *norm), *norm) == x).all()


def test_the_wire_format_refuses_what_it_did_not_write():
    a = {"vector": np.ones((2, 3), np.float32)}
    header, back = homegpu.unpack(homegpu.pack({"id": "1"}, a))
    assert header == {"id": "1"} and (back["vector"] == a["vector"]).all()
    whole = homegpu.pack({}, a)
    for bad in (b"", whole[:-1], whole + b"x",
                homegpu.pack({}, {"v": np.array([1.0])})):          # float64: not a type we send
        with pytest.raises((ValueError, KeyError)):
            homegpu.unpack(bad)


# --- the worker does the work, and the box checks it ---------------------------------------------

def test_a_worker_answers_and_its_first_answer_is_checked_here(weights):
    hub, here, there = hub_of(), Model(), Model()
    model = hub.wrap(here)
    items = [model.prepare(p) for p in photos()]
    want = Model().encode_with_base(items)
    with Running(hub, Engine(there, weights)):
        for i in range(3):
            got = model.encode_with_base(items)
            assert all((g == w).all() for g, w in zip(got, want))
            assert (here.calls, there.calls) == (1, i + 1)          # here: the first one only
        assert (model.encode(items) == want[0]).all() and here.calls == 2    # another pass kind
    assert hub.state()["checked"] == 2 and hub.state()["failed"] == 0


def test_a_worker_that_differs_is_locked_out_until_a_person_lets_it_back_in(
        weights, tmp_path, capsys):
    from mycomap_vision import cli
    lock, here = tmp_path / "state" / "lock.json", Model()
    items = [here.prepare(p) for p in photos()]
    want, bad = Model().encode(items), Model(off=5.0)
    hub = hub_of(lock_file=lock)
    with Running(hub, Engine(bad, weights)):
        for _ in range(3):
            assert (hub.wrap(here).encode(items) == want).all()
    assert (here.calls, bad.calls) == (3, 1) and hub.state()["locked_out"]
    good = Model()
    for later in (hub, hub_of(lock_file=lock)):                    # the worker, then the site,
        with Running(later, Engine(good, weights)) as run:         # start again
            run.thread.join(5)
            assert run.worker.refused
            assert (later.wrap(here).encode(items) == want).all()
    assert good.calls == 0
    assert not homegpu.Hub("n" * 40, lock_file=lock).locked_out()  # a new key is a new decision
    said = json.loads(lock.read_text())
    assert said["model"] == "m1" and said["cosine"] < 0.999 and KEY not in lock.read_text()
    assert cli.main(["gpu-worker", "--file", str(lock)]) == 0 and hub.locked_out()
    assert cli.main(["gpu-worker", "allow", "--file", str(lock)]) == 0
    assert "let back in" in capsys.readouterr().out and not hub.locked_out()
    with Running(hub, Engine(good, weights)):
        hub.wrap(here).encode(items)
    assert good.calls == 1


def test_a_poll_open_at_a_lockout_ends_and_gets_no_photo_after_being_let_back_in(
        weights, tmp_path):
    lock, here = tmp_path / "lock.json", Model()
    hub = hub_of(lock_file=lock, poll_seconds=20.0)                # as long as on the site
    model, items = hub.wrap(here), [here.prepare(p) for p in photos()]
    ended = []

    def poll():                                                    # either may get the photo
        try:
            job = hub.next_job("s", {"m1": weights})
            hub.finish(job.id, "s", {"vector": np.array([[1, -9, 5, 1]] * 2, np.float32)}, None)
            ended.append("answered")
        except homegpu.LockedOut:
            ended.append("locked out")
    polls = [threading.Thread(target=poll, daemon=True) for _ in range(2)]
    for p in polls:
        p.start()
    while hub.state()["waiting"] < 2:
        time.sleep(0.005)
    model.encode(items)
    assert hub.locked_out()
    lock.unlink()                                                  # let back in at once
    model.encode(items)                                            # nobody to give it to
    for p in polls:
        p.join(2)
    assert sorted(ended) == ["answered", "locked out"]
    assert here.calls == 2 and hub.state()["waiting"] == 0


def test_a_lock_that_cannot_be_read_or_written_still_locks_out(
        weights, tmp_path, monkeypatch):
    (tmp_path / "junk").write_text("not json")
    assert hub_of(lock_file=tmp_path / "junk").locked_out()

    def full(*a):
        raise OSError("disk full")
    monkeypatch.setattr(homegpu.os, "replace", full)
    hub, here = hub_of(lock_file=tmp_path / "lock.json"), Model()
    with Running(hub, Engine(Model(off=5.0), weights)):
        hub.wrap(here).encode([here.prepare(p) for p in photos()])
    assert hub.locked_out()


def test_checks_come_at_random_and_as_often_as_asked():
    import random
    job = homegpu.Job("1", "m1", "encode", np.zeros((1, 3, 2, 2), np.uint8), session="s")
    hub = hub_of(check_every=20, draw=random.Random(4).random)
    at = [i for i in range(20000) if hub.due_a_check(job)]
    assert at[0] == 0 and 850 < len(at) < 1150
    gaps = np.diff(at)
    assert len(set(gaps.tolist())) > 40 and (gaps == 1).any()              # no pattern to learn
    always = hub_of(check_every=1, draw=random.Random(4).random)
    assert all(always.due_a_check(job) for _ in range(50))
    assert homegpu.Hub(KEY)._draw.__self__.__class__.__name__ == "SystemRandom"


def test_a_worker_with_other_weights_gets_no_work(weights):
    hub, here, there = hub_of(), Model(), Model()
    with Running(hub, Engine(there, "0" * 64)):
        hub.wrap(here).encode([here.prepare(p) for p in photos()])
    assert (here.calls, there.calls) == (1, 0)


def test_only_the_models_input_is_sent(weights):
    hub, here = hub_of(), Model()
    ps = photos(1)
    with Running(hub, Engine(Model(), weights)) as run:
        hub.wrap(here).encode([here.prepare(ps[0])])
    jobs = [out for path, _, out in run.sent if path.endswith("/next") and out]
    header, arrays = homegpu.unpack(jobs[0])
    assert set(header) == {"id", "backbone", "kind"} and set(arrays) == {"pixels"}
    assert (arrays["pixels"][0] == ps[0]).all()


# --- it can't fail an identification ---------------------------------------------------------------

def test_with_no_worker_the_box_answers_at_once(weights):
    hub, here = hub_of(), Model()
    t = time.monotonic()
    hub.wrap(here).encode([here.prepare(p) for p in photos()])
    assert here.calls == 1 and time.monotonic() - t < 0.2


@pytest.mark.parametrize("answer", [
    {"error": "OutOfMemoryError"},
    {"arrays": {}},
    {"arrays": {"vector": np.ones((2, 3), np.float32)}},                 # wrong length
    {"arrays": {"vector": np.full((2, 4), np.nan, np.float32)}},
    {"arrays": {"vector": np.zeros((2, 4), np.float32)}},
    None,                                                                # never answers
])
def test_a_bad_or_missing_answer_is_computed_here_and_rests_the_worker(weights, answer, monkeypatch):
    now = [0.0]
    hub, here = hub_of(clock=lambda: now[0] + time.monotonic()), Model()
    model = hub.wrap(here)
    items = [model.prepare(p) for p in photos()]
    real_wait = threading.Event.wait
    monkeypatch.setattr(threading.Event, "wait",                         # the limit, sooner
                        lambda self, t=None: real_wait(self, None if t is None else min(t, 0.3)))

    def bad_worker():
        job = hub.next_job("s", {"m1": weights})
        if answer is not None and job:
            hub.finish(job.id, "s", answer.get("arrays"), answer.get("error"))
    t = threading.Thread(target=bad_worker)
    t.start()
    while not hub.state()["waiting"]:
        time.sleep(0.005)
    want = Model().encode(items)
    assert (model.encode(items) == want).all()
    t.join(5)
    s = hub.state()
    assert s["failed"] == 1 and s["resting"]
    with Running(hub, Engine(there := Model(), weights)):
        model.encode(items)
        assert there.calls == 0                                          # resting
        now[0] += homegpu.COOLDOWN + 1
        model.encode(items)
        assert there.calls == 1                                          # and back


def test_a_late_answer_or_another_workers_is_not_used(weights):
    hub = hub_of()
    assert hub.finish("7", "s", {}, None) is False
    hub._taken["8"] = homegpu.Job("8", "m1", "encode", np.zeros((1, 3, 2, 2), np.uint8), session="a")
    assert hub.finish("8", "b", {}, None) is False


def test_a_model_that_cannot_be_sent_exactly_is_left_alone(weights):
    plain = Const("m1")
    assert hub_of().wrap(plain) is plain
    other = Model()
    other.transform = SimpleNamespace(transforms=[])
    assert hub_of().wrap(other) is other


def test_reference_vectors_are_the_boxs_own(weights):
    here = Model()
    assert homegpu.local(hub_of().wrap(here)) is here and homegpu.local(here) is here


# --- who may connect ---------------------------------------------------------------------------------

def test_the_routes_need_the_workers_key():
    app = FastAPI()
    homegpu_api.add_routes(app, hub_of(poll_seconds=0.01))
    client = TestClient(app)
    ask = json.dumps({"session": "s", "models": {}})
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": KEY}):
        assert client.post("/api/gpu-worker/next", content=ask, headers=headers).status_code == 401
        assert client.post("/api/gpu-worker/result/1", content=b"", headers=headers).status_code == 401
    good = {"Authorization": f"Bearer {KEY}"}
    assert client.post("/api/gpu-worker/next", content=ask, headers=good).status_code == 204
    assert client.post("/api/gpu-worker/next", content=b"[]", headers=good).status_code == 400
    assert client.post("/api/gpu-worker/result/1", content=b"junk", headers=good).status_code == 400
    big = b"x" * (homegpu.MAX_BODY + 1)
    assert client.post("/api/gpu-worker/result/1", content=big, headers=good).status_code == 413


def test_a_short_key_is_refused_and_the_site_still_starts(monkeypatch, tmp_path):
    said = []
    monkeypatch.setenv("MV_GPU_WORKER_KEY", "short")
    assert homegpu.Hub.from_settings(note=said.append) is None and "off" in said[0]
    monkeypatch.delenv("MV_GPU_WORKER_KEY")
    assert homegpu.Hub.from_settings() is None
    (tmp_path / "key").write_text(KEY + "\n")
    monkeypatch.setenv("MV_GPU_WORKER_KEY_FILE", str(tmp_path / "key"))
    assert homegpu.Hub.from_settings().allowed(f"Bearer {KEY}")


def test_the_worker_only_talks_https_and_stops_when_refused(weights):
    with pytest.raises(ValueError):
        homeworker.Worker("http://vision.example.org", KEY, None)
    with Running(hub_of(), Engine(Model(), weights), key="w" * 40) as run:
        run.thread.join(5)
        assert run.worker.refused and not run.thread.is_alive()


def seeded_app(conn, tmp_path, **kw):
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    embed_photos(conn, store, Const("m1"), photos_to_embed(conn, "m1", "large", store.location,
                 "local"), root / "m1", log=lambda s: None)
    conn.commit()
    return create_app(tmp_path / "manifest.sqlite", root, backbone_loader=lambda n: Const(n),
                      limits=open_limits(), background=False, note=lambda s: None, web_dist=None, **kw)


def test_the_site_has_no_worker_routes_unless_turned_on(conn, tmp_path, monkeypatch):
    monkeypatch.delenv("MV_GPU_WORKER_KEY", raising=False)
    monkeypatch.delenv("MV_GPU_WORKER_KEY_FILE", raising=False)
    client = TestClient(seeded_app(conn, tmp_path))
    assert client.post("/api/gpu-worker/next", content=b"{}").status_code in (404, 405)


def test_the_worker_reaches_a_site_that_needs_a_sign_in_and_identifying_still_works(conn, tmp_path):
    app = seeded_app(conn, tmp_path, gpu_worker=hub_of(poll_seconds=0.01), 
                     signin=SigninConfig(mode="all", origin=HERE, issuer="https://mycomap.org",
                                         public_key=PUBLIC_KEY, secret=b"s" * 32))
    client = TestClient(app)
    ask = json.dumps({"session": "s", "models": {}})
    assert client.post("/api/gpu-worker/next", content=ask).status_code == 401
    assert client.post("/api/gpu-worker/next", content=ask,
                       headers={"Authorization": f"Bearer {KEY}"}).status_code == 204
    assert app.state.gpu_worker.state()["waiting"] == 0


def test_identifying_with_the_hub_on_and_nobody_connected(conn, tmp_path):
    client = TestClient(seeded_app(conn, tmp_path, gpu_worker=hub_of()))
    assert post_photos(client, [247]).status_code == 200


# --- which answers used a worker's vectors ---------------------------------------------------------

class Hybrid(Const):
    """Const as a fine-tuned model that can be sent: real pixels, the same colour vector."""
    def __init__(self, name):
        super().__init__(name)
        self.meta = {"weights": "m1.pt"}
        self.transform = SimpleNamespace(transforms=[SimpleNamespace(mean=(0, 0, 0), std=(1, 1, 1))])
        self.device = "cpu"

    def prepare(self, image):
        from PIL import Image
        px = np.asarray(image.convert("RGB").resize((8, 8), Image.NEAREST), np.uint8)
        return T(homegpu.to_input(px.transpose(2, 0, 1), *homegpu.normalisation(self.transform)))

    def encode(self, items):
        from PIL import Image
        if not items or not hasattr(items[0], "numpy"):
            return super().encode(items)
        px = [homegpu.to_pixels(i.numpy()[None], *homegpu.normalisation(self.transform))[0]
              for i in items]
        return np.asarray(super().encode([Image.fromarray(p.transpose(1, 2, 0)) for p in px]),
                          np.float32)


@pytest.fixture
def site(conn, tmp_path, weights):
    """(client, hub, engine) of a seeded site whose model a worker can run."""
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    embed_photos(conn, store, Const("m1"), photos_to_embed(conn, "m1", "large", store.location,
                 "local"), root / "m1", log=lambda s: None)
    conn.commit()
    hub = hub_of()
    app = create_app(tmp_path / "manifest.sqlite", root, backbone_loader=Hybrid,
                     limits=open_limits(), background=False, note=lambda s: None, web_dist=None,
                     gpu_worker=hub)
    return TestClient(app), hub, Engine(Hybrid("m1"), weights)


def logged(client):
    log = client.app.state.identify_log
    log.flush()
    return [r[0] for r in log.conn.execute("select worker_photos from identify_log order by id")]


def test_the_log_says_how_many_photos_a_worker_read_and_the_answer_never_does(site):
    client, hub, engine = site
    assert post_photos(client, [247], "m1/nearest").status_code == 200      # nobody connected
    with Running(hub, engine):
        for reds in ([247], [240, 12], [30]):                               # the first is checked
            res = post_photos(client, reds, "m1/nearest")
            assert res.status_code == 200 and "worker" not in res.text
    assert logged(client) == [0, 0, 2, 1]


def test_a_photo_sent_ahead_keeps_its_mark_until_it_is_answered():
    from mycomap_vision import heldphotos, sessions
    ident = SimpleNamespace(backbone="m1", gate=None, tagger=None, gate_pass=None)
    held = heldphotos.HeldPhotos().add("me", b"x")
    held.remember(ident, ("v", None, None, None, None, True))
    assert held.parts(ident)[5] is True
    v = np.zeros(2, np.float32)
    assert sessions.Photo("a", v, None, None, None, (None, None, None)).by_worker is False


@pytest.mark.parametrize("module,table,keep", [
    ("identifylog", "identify_log", lambda m, **k: m.make_row("site_upload", 1.0, fresh=True, **k)),
    ("early_answers", "early_answers", lambda m, **k: m.make_row(
        source="inat", observation_id="1", model="m", answered_at=1.0, path="v1_observation",
        lists={}, depth=5, **k))])
def test_a_log_from_before_the_mark_keeps_its_rows_and_gains_the_column(tmp_path, module, table, keep):
    import importlib
    import sqlite3
    m = importlib.import_module(f"mycomap_vision.{module}")
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    schema = "\n".join(ln for ln in m.SCHEMA.splitlines() if "worker_photos" not in ln)
    schema = schema.replace("not null,     -- identifylog.PROV", "not null      -- identifylog.PROV").replace(
        "recorded_at      real not null,", "recorded_at      real not null")
    old.executescript(schema)
    old.execute(m.INSERT.replace(", worker_photos", "").replace("?, ?)", "?)"), keep(m)[:-1])
    old.commit()
    old.close()
    for _ in range(2):                                                      # and only once
        conn = m.connect(path)
    conn.execute(m.INSERT, keep(m, worker_photos=2))
    assert [r[0] for r in conn.execute(f"select worker_photos from {table} order by id")] == [None, 2]
    with pytest.raises(sqlite3.DatabaseError):                              # still append-only
        conn.execute(f"update {table} set worker_photos = 0")


# --- the queue plans by the box alone -----------------------------------------------------------------

def test_the_queue_never_takes_in_more_than_the_box_alone_could_finish(weights, monkeypatch):
    from mycomap_vision.workqueue import Busy, Job, ModelQueue
    now = [0.0]
    monkeypatch.setattr(homegpu.time, "monotonic", lambda: now[0])

    class Slow(Model):
        def encode(self, items):
            now[0] += 3.0 * len(items)                                      # the box: 3 s a photo
            return super().encode(items)
    hub, here, there = hub_of(clock=lambda: now[0]), Slow(), Model()
    model = hub.wrap(here)

    def ask(backbone, w, kind, pixels, dim):                                # a worker: 0.1 s
        now[0] += 0.1
        job = homegpu.Job("1", backbone, kind, pixels, session="s")
        job.arrays = Engine(there, weights).run(backbone, kind, pixels)
        return job, job.arrays
    monkeypatch.setattr(hub, "ask", ask)
    q = ModelQueue(threading.Lock(), max_wait=20.0, embed_seconds=1.0, search_seconds=0.0,
                   clock=lambda: now[0], start=False, displaced=hub.displaced_seconds,
                   on_batch=lambda n, s: took.append(s))
    took: list = []
    items = [model.prepare(p) for p in photos(1)]
    for i in range(30):                                                     # whole, or in steps
        job = Job("k", 1, lambda: np.zeros((1, 4)) if i % 2 else model.encode(items), None,
                  lambda v, s: {}, steps=[lambda: model.encode(items)] if i % 2 else [])
        if job.steps:
            q.run_step(job)
        q.run_batch([job])
    assert took[-1] == pytest.approx(0.1)                                   # the chart: as it was
    assert q.embed_seconds == pytest.approx(3.0, abs=0.01)                  # the plan: the box's
    q._jobs = [Job("k", 7, None, None, None)]
    with pytest.raises(Busy):
        q.admit()


def with_worker(monkeypatch, module, hub):
    """A test module's own site, with this hub and a model a worker can run."""
    monkeypatch.setattr(module, "create_app", lambda *a, **k: create_app(
        *a, **{**k, "gpu_worker": hub, "backbone_loader": Hybrid}))


def test_a_find_by_number_is_marked_in_the_early_answers_and_whenever_it_is_served_again(
        conn, tmp_path, weights, monkeypatch):
    import test_run_links
    from test_early_answers import SERVER, kept
    hub = hub_of()
    with_worker(monkeypatch, test_run_links, hub)
    app, _, _ = test_run_links.site(conn, tmp_path, by_observation=True)
    c = test_run_links.visitor(app)
    url, again = "/api/v1/identify/inat/555", {"rerun": True}
    said = [c.post(url, headers=SERVER)]                                    # nobody connected
    with Running(hub, Engine(Hybrid("m1"), weights)):
        said.append(c.post(url, json=again, headers=SERVER))                # photo 1 is checked
        said.append(c.post(url, json=again, headers=SERVER))
    said.append(c.post(url, headers=SERVER))                                # kept, served again
    said.append(c.get("/api/v1/answers/inat/555", headers=SERVER))
    said.append(test_run_links.by_link(test_run_links.person(app, "u"), "inat", 555))
    assert all(r.status_code == 200 and "worker" not in r.text for r in said), [
        r.text[:200] for r in said if r.status_code != 200 or "worker" in r.text]
    assert [r["worker_photos"] for r in kept(app)] == [0, 1, 2]
    assert logged(c) == [0, 1, 2, 2, 2, 2]


def test_a_session_counts_the_photos_a_worker_read_after_it_has_gone(
        conn, tmp_path, weights, monkeypatch):
    import test_api_v1_sessions as ses
    hub = hub_of()
    with_worker(monkeypatch, ses, hub)
    client = ses.app(conn, tmp_path)
    sid = ses.open_session(client)["session_id"]
    with Running(hub, Engine(Hybrid("m1"), weights)):
        for red, ref in ((247, "a"), (240, "b")):                           # "a" is checked
            assert ses.add(client, sid, red, ref).status_code == 200
    res = ses.add(client, sid, 12, "c")
    assert res.status_code == 200 and "worker" not in res.text
    assert logged(client) == [0, 1, 1]
