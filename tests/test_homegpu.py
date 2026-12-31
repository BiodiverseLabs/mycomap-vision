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
    kw = {"poll_seconds": 0.3, "note": lambda s: None, **kw}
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


def test_a_worker_whose_vectors_differ_is_never_used(weights):
    hub, here = hub_of(), Model()
    model = hub.wrap(here)
    items = [model.prepare(p) for p in photos()]
    want = Model().encode(items)
    with Running(hub, Engine(Model(off=5.0), weights)):
        for _ in range(3):
            assert (model.encode(items) == want).all()
    assert here.calls == 3 and hub.state()["refused"] == 1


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
