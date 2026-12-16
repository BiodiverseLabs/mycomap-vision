"""The queue in front of the model (workqueue.py): interactive first, one search per batch,
honest refusals, and answers identical to scoring one request at a time."""

import threading
from collections import Counter

import numpy as np
import pytest
from test_models_and_scoreboard import Const, seed_two_species

from mycomap_vision import apiv1
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.workqueue import TREE, Busy, Job, ModelQueue


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def queue(**kw):
    kw.setdefault("clock", Clock())
    return ModelQueue(threading.Lock(), start=False, note=lambda s: None, **kw)


def job(q, key="idx", photos=1, interactive=True, searches=None, fail=None, timer=None,
        embed_s=0.0):
    """A job whose vectors are its photo numbers; finish returns the sims rows it got."""
    vecs = np.arange(photos, dtype=np.float32)[:, None] + 100 * len(q._jobs)

    def embed():
        if fail == "embed":
            raise ValueError("unreadable")
        q.clock.t += embed_s
        return vecs

    def search(v):
        searches.append(v.copy()) if searches is not None else None
        q.clock.t += 2.0
        return np.concatenate([v, v * 10], axis=1)

    def finish(v, rows):
        if fail == "finish":
            raise RuntimeError("bad answer")
        return {"vecs": v.ravel().tolist(), "rows": rows.tolist()}
    j = Job(key=key, photos=photos, embed=embed, search=search, finish=finish,
            interactive=interactive, timer=timer)
    j.seq, j.arrived = len(q._jobs) + 100 * q.batches, q.clock()
    q._jobs.append(j)
    return j


def test_jobs_waiting_on_the_same_index_share_one_search():
    q, searches = queue(), []
    a, b, c = (job(q, photos=n, searches=searches) for n in (1, 2, 3))
    q.run_batch(q._take_batch())
    assert len(searches) == 1 and len(searches[0]) == 6
    # Each job gets exactly its own rows back.
    for j in (a, b, c):
        out = j.future.result(0)
        assert [r[0] for r in out["rows"]] == out["vecs"]


def test_interactive_calls_go_first_and_other_indexes_wait():
    q = queue()
    dev = job(q, key="idx", interactive=False)
    other = job(q, key="old-idx", interactive=False)
    app = job(q, key="idx")
    first = q._take_batch()
    assert first[0] is app and dev in first and other not in first
    assert q._take_batch() == [other]


def test_a_batch_stops_at_its_photo_limit():
    q = queue(max_batch_photos=5)
    a, b, c = job(q, photos=3), job(q, photos=3), job(q, photos=2)
    assert q._take_batch() == [a, c]
    assert q._take_batch() == [b]


def test_one_jobs_failure_fails_only_that_job():
    q = queue()
    bad_photo, bad_answer, good = job(q, fail="embed"), job(q, fail="finish"), job(q)
    q.run_batch(q._take_batch())
    with pytest.raises(ValueError):
        bad_photo.future.result(0)
    with pytest.raises(RuntimeError):
        bad_answer.future.result(0)
    assert "rows" in good.future.result(0)


def test_a_job_is_refused_when_the_work_ahead_passes_the_limit():
    q = queue(max_wait=10, embed_seconds=1.6, search_seconds=2.0)
    q.admit()                                    # nothing ahead: always admitted
    job(q, photos=3, interactive=False)          # 3 x 1.6 + 2 = 6.8 s
    q.admit()
    job(q, photos=3, interactive=False)          # 6 x 1.6 + 2 = 11.6 s
    with pytest.raises(Busy) as e:
        q.admit(interactive=False)
    assert e.value.wait_seconds == pytest.approx(11.6)
    # The app goes ahead of developer calls, so their work isn't ahead of it.
    q.admit(interactive=True)


def test_timing_splits_own_work_from_waiting_for_the_batch():
    q = queue()
    ta, tb = apiv1.Timer(clock=q.clock), apiv1.Timer(clock=q.clock)
    job(q, photos=1, timer=ta, embed_s=1.5)
    job(q, photos=2, timer=tb, embed_s=3.0)
    q.run_batch(q._take_batch())
    a, b = ta.block(), tb.block()
    assert a["embed_ms"] == 1500 and b["embed_ms"] == 3000
    assert a["score_ms"] == b["score_ms"] == 2000              # the one shared search
    assert a["queue_ms"] == 3000                               # waited for b's photos
    assert b["queue_ms"] == 1500                               # waited for a's
    for t in (a, b):
        assert t["total_ms"] == t["queue_ms"] + t["embed_ms"] + t["score_ms"]
    assert (a["photos_embedded"], b["photos_embedded"]) == (1, 2)


def test_the_estimates_follow_what_batches_take():
    q = queue(embed_seconds=1.6, search_seconds=2.0)
    job(q, photos=2, embed_s=10.0)               # throttled: 5 s a photo
    q.run_batch(q._take_batch())
    assert q.embed_seconds > 1.6 * 1.5


def test_the_worker_answers_callers_waiting_on_it():
    q = ModelQueue(threading.Lock(), note=lambda s: None)
    done = []

    def caller(n):
        j = Job(key="idx", photos=1, embed=lambda: np.ones((1, 2), np.float32) * n,
                search=lambda v: v.copy(), finish=lambda v, rows: float(rows[0, 0]))
        done.append(q.run(j, timeout=10))
    threads = [threading.Thread(target=caller, args=(n,)) for n in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(done) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_a_batched_search_answers_exactly_as_one_at_a_time(conn, tmp_path):
    from mycomap_vision.identify import Identifier, map_embeddings
    store = seed_two_species(conn, tmp_path)
    todo = photos_to_embed(conn, "m1", "large", store.location, "local")
    root = tmp_path / "emb" / "m1"
    embed_photos(conn, store, Const("m1"), todo, root, log=lambda s: None)
    conn.commit()
    ident = Identifier(conn, "m1", "nearest+mean", embeddings_root=root, photo_info=False)
    _, vecs = map_embeddings(conn, "m1", root)
    a = np.asarray(vecs[[0, 3]], dtype=np.float32)
    b = np.asarray(vecs[[5]], dtype=np.float32)
    alone = [ident.identify_vectors(a), ident.identify_vectors(b)]
    sims = ident.nearest.photo_sims(np.concatenate([a, b]))
    together = [ident.identify_vectors(a, sims=sims[:2]), ident.identify_vectors(b, sims=sims[2:])]
    assert together == alone


def test_health_reports_the_queue(conn, tmp_path):
    from test_api import app_with_model
    client = app_with_model(conn, tmp_path)
    q = client.get("/api/health").json()["queue"]
    assert set(q) >= {"queued_jobs", "queued_photos", "embed_seconds_per_photo", "batches"}


def test_the_site_and_v1_say_busy_with_the_estimated_wait(conn, tmp_path):
    from test_api import app_with_model, post_photos
    from test_api_v1_identify import app_token, bearer, identify, v1_app
    client = v1_app(conn, tmp_path)
    mq = client.app.state.model_queue
    mq.max_wait = -1                             # anything ahead is too much
    res = identify(client, bearer(app_token()))
    assert res.status_code == 503 and res.json()["code"] == "busy"
    assert int(res.headers["retry-after"]) >= 1
    assert res.json()["estimated_wait_seconds"] == int(res.headers["retry-after"])
    site = post_photos(client, [247], "m1/nearest")
    assert site.status_code == 503 and "retry-after" in site.headers


def test_a_job_scoring_stored_vectors_reports_them_as_reused():
    q = queue()
    t = apiv1.Timer(clock=q.clock)
    j = Job(key="idx", photos=1, embed=lambda: np.ones((4, 2), np.float32),
            search=lambda v: v.copy(), finish=lambda v, rows: len(rows), timer=t)
    j.seq, j.arrived = 0, 0.0
    q._jobs.append(j)
    q.run_batch(q._take_batch())
    assert j.future.result(0) == 4
    assert (t.photos_embedded, t.photos_reused) == (1, 3)


def test_every_batch_reports_the_photos_it_embedded_and_the_time_it_took():
    """The daily speed chart (speedlog.py) adds each batch's embedding and search time."""
    seen = []
    q = queue(on_batch=lambda photos, seconds: seen.append((photos, seconds)))
    job(q, photos=2, embed_s=1.5)
    job(q, photos=3, embed_s=2.5)
    q.run_batch(q._take_batch())
    assert seen == [(5, 1.5 + 2.5 + 2.0)]          # two embeds and the one shared search


def test_a_failing_speed_recorder_never_costs_an_answer():
    def broken(photos, seconds):
        raise OSError("disk full")
    q = queue(on_batch=broken)
    j = job(q, photos=1)
    q.run_batch(q._take_batch())
    assert j.future.result(timeout=1)["vecs"] == [0.0]


def find(q, photos, order, name="find", interactive=False, fail_at=None, timer=None, seconds=3.0):
    """A lower-priority find, its photos read one at a time (`steps`). `order` gets what the
    worker did, in order."""
    read = []

    def step(i):
        def go():
            if i == fail_at:
                raise ValueError("unreadable")
            q.clock.t += seconds
            read.append(float(i))
            order.append(f"{name} photo {i}")
        return go

    def finish(v, rows):
        order.append(f"{name} answer")
        return v.ravel().tolist()
    j = Job(key="idx", photos=photos, steps=[step(i) for i in range(photos)],
            embed=lambda: np.asarray(read, np.float32)[:, None], search=lambda v: v.copy(),
            finish=finish, interactive=interactive, timer=timer)
    j.seq, j.arrived = next(q._seq), q.clock()
    q._jobs.append(j)
    return j


def person(q, order, name="person", key="idx", **kw):
    def embed():
        order.append(name)
        return np.ones((1, 1), np.float32)
    j = Job(key=key, photos=1, embed=embed, search=lambda v: v.copy(), finish=lambda v, r: name,
            **kw)
    j.seq, j.arrived = next(q._seq), q.clock()
    q._jobs.append(j)
    return j


def work(q, turns=None, after=None):
    """Run the real worker loop in this thread until the queue is empty; `after(n)` is called
    when its n-th turn at the model ends."""
    class Done(Exception):
        pass
    turn = [0]
    for name in ("run_step", "run_batch"):
        real = getattr(type(q), name)

        def counted(arg, real=real):
            out = real(q, arg)
            turn[0] += 1
            if after is not None:
                after(turn[0])
            return out
        setattr(q, name, counted)

    class Cond(type(q._cond)):
        def wait(self, timeout=None):
            raise Done
    q._cond = Cond()
    with pytest.raises(Done):
        q._work()


def test_a_person_who_arrives_during_a_find_waits_for_one_photo_not_for_the_find():
    q, order = queue(), []
    j = find(q, 3, order)
    work(q, after=lambda n: person(q, order) if n == 1 else None)
    assert order == ["find photo 0", "person", "find photo 1", "find photo 2", "find answer"]
    assert j.future.result(0) == [0.0, 1.0, 2.0]


def test_finds_behind_one_another_keep_their_order():
    q, order = queue(), []
    find(q, 2, order, "first")
    find(q, 2, order, "second")
    work(q)
    assert order == ["first photo 0", "first photo 1", "first answer",
                     "second photo 0", "second photo 1", "second answer"]


def test_an_unread_find_never_joins_a_persons_batch():
    q, order = queue(), []
    j = find(q, 3, order)
    p = person(q, order)
    assert q._take_batch() == [p]
    assert q._take_batch() == [j]


def test_a_photo_that_cannot_be_read_fails_its_find_only():
    q, order = queue(), []
    bad, good = find(q, 3, order, "bad", fail_at=1), find(q, 1, order, "good")
    work(q)
    with pytest.raises(ValueError):
        bad.future.result(0)
    assert good.future.result(0) == [0.0]
    assert order == ["bad photo 0", "good photo 0", "good answer"] and q.idle()


def test_a_find_read_one_photo_at_a_time_reports_the_same_time_and_photos():
    seen = []
    q, order = queue(on_batch=lambda n, s: seen.append((n, s))), []
    t = apiv1.Timer(clock=q.clock)
    find(q, 3, order, timer=t)

    def wait(n):
        if n == 1:                                  # a person's 5 seconds in between
            j = person(q, order)
            real = j.embed
            j.embed = lambda: (setattr(q.clock, "t", q.clock.t + 5.0), real())[1]
    work(q, after=wait)
    b = t.block()
    assert b["embed_ms"] == 9000 and b["queue_ms"] == 5000
    assert (t.photos_embedded, t.photos_reused) == (3, 0)
    assert seen == [(1, 5.0), (3, 9.0)]


def test_the_wait_ahead_counts_one_photo_for_a_person_and_the_whole_find_for_the_next_find():
    q, order = queue(embed_seconds=2.0, search_seconds=1.0), []
    find(q, 4, order)
    assert q.state()["queued_photos"] == 4
    q._take_batch()                                 # its first photo is being read
    assert q.ahead_seconds(interactive=True) == 1 * 2.0 + 1.0
    assert q.ahead_seconds(interactive=False) == 4 * 2.0 + 1.0


def tree(q, order, name="tree"):
    return person(q, order, name, key="trees", interactive=False, rank=TREE)


def test_a_tree_visitor_goes_between_a_finds_photos_and_behind_a_person():
    q, order = queue(), []
    find(q, 3, order)

    def arrive(n):
        if n == 1:
            tree(q, order)
            person(q, order)
    work(q, after=arrive)
    assert order == ["find photo 0", "person", "tree", "find photo 1", "find photo 2",
                     "find answer"]


def test_a_tree_visitor_is_not_refused_for_finds_that_wait_behind_it():
    q, order = queue(max_wait=10, embed_seconds=3.0, search_seconds=1.0), []
    find(q, 5, order)
    find(q, 5, order)
    q._take_batch()                                 # the first find's first photo
    q.admit(interactive=False, rank=TREE)           # waits for that photo only
    with pytest.raises(Busy):
        q.admit(interactive=False)                  # another find waits for them all
    for _ in range(3):
        person(q, order)
    with pytest.raises(Busy):                       # people on a fungus do count
        q.admit(interactive=False, rank=TREE)
