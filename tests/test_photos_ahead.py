"""Photos the Identify page sends as they are added (heldphotos.py): the answer is the same as
sending them with Identify, each is read once, and they are nobody else's."""
import numpy as np
import pytest
from test_run_links import identify, person, png, site, visitor

from mycomap_vision import heldphotos, workqueue

A, B = png(247), png(10)


def ahead(client, body=A, **data):
    return client.post("/api/identify/photo", files={"photo": ("a.png", body, "image/png")}, data=data)


def from_held(client, *tokens, **data):
    return client.post("/api/identify", data={"held": ",".join(tokens), **data})


def without_its_own(answer: dict) -> dict:
    """An answer without what differs between any two runs: its link and its timing."""
    return {k: v for k, v in answer.items() if k not in ("run", "timing")}


def test_the_answer_is_the_same_whether_photos_went_ahead_or_with_identify(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    me = person(app, "user-1")
    plain = identify(me, (("a.png", A, "image/png"), ("b.png", B, "image/png")), lat="40.1", lng="-82.9")
    tokens = [ahead(me, b).json()["token"] for b in (A, B)]
    held = from_held(me, *tokens, lat="40.1", lng="-82.9")
    assert held.status_code == 200, held.text
    assert without_its_own(held.json()) == without_its_own(plain.json())
    assert held.json()["run"]["id"] != plain.json()["run"]["id"]
    # The run keeps its photos like any other.
    assert me.get(f"/api/runs/{held.json()['run']['id']}/photos/1.jpg").status_code == 200


def test_a_photo_sent_ahead_is_read_once_and_again_only_by_another_model(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    me = person(app, "user-1")
    token = ahead(me).json()["token"]
    first = from_held(me, token).json()["timing"]
    again = from_held(me, token).json()["timing"]          # "Include anyway", another place
    assert [first["photos_embedded"], first["photos_reused"]] == [0, 1]
    assert [again["photos_embedded"], again["photos_reused"]] == [0, 1]
    assert identify(me).json()["timing"]["photos_embedded"] == 1


def test_nothing_is_answered_or_kept_until_identify(conn, tmp_path):
    app, store, bucket = site(conn, tmp_path)
    res = ahead(person(app, "user-1"))
    assert set(res.json()) == {"token", "timing"}
    assert res.headers["cache-control"] == "private, no-store"
    assert not bucket.exists()


def test_photos_sent_ahead_need_sign_in_and_are_nobody_elses(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    assert ahead(visitor(app)).status_code == 401
    mine, other = person(app, "user-1"), person(app, "user-2")
    token = ahead(mine).json()["token"]
    assert visitor(app).post("/api/identify/photo/drop", json={"token": token}).status_code == 401
    assert from_held(other, token).status_code == 409
    other.post("/api/identify/photo/drop", json={"token": token})       # not theirs: still held
    assert from_held(mine, token).status_code == 200
    assert mine.post("/api/identify/photo/drop", json={"token": token}).status_code == 204
    assert from_held(mine, token).status_code == 409


def test_one_lost_photo_refuses_the_whole_find_never_answers_from_the_rest(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    me = person(app, "user-1")
    token = ahead(me).json()["token"]
    for tokens in ((token, "x" * 24), ("x" * 24,), (token, "")):
        assert from_held(me, *tokens).status_code == 409, tokens
    assert me.post("/api/identify").status_code == 400        # neither photos nor tokens


def test_a_file_that_is_no_photo_is_refused_and_not_held(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    assert ahead(person(app, "user-1"), b"not a photo").status_code == 400


def test_at_most_ten_photos_sent_ahead_make_one_find(conn, tmp_path):
    app, _, _ = site(conn, tmp_path)
    me = person(app, "user-1")
    tokens = [ahead(me).json()["token"] for _ in range(11)]
    assert from_held(me, *tokens).status_code == 400
    assert from_held(me, *tokens[:10]).status_code == 200


# --- the store ------------------------------------------------------------------------------

class Ident:
    def __init__(self, backbone="m", gate=None):
        self.backbone, self.gate = backbone, gate


def test_held_photos_are_forgotten_after_half_an_hour_unused():
    now = [0.0]
    store = heldphotos.HeldPhotos(clock=lambda: now[0])
    token = store.add("p", b"x").token
    now[0] = 1700.0
    assert store.get("p", [token])[0].body == b"x"            # used: half an hour from here
    now[0] = 3400.0
    store.get("p", [token])
    now[0] = 5200.0
    with pytest.raises(heldphotos.Gone):
        store.get("p", [token])


def test_memory_is_bounded_for_one_person_and_for_all():
    store = heldphotos.HeldPhotos(per_owner=2, max_bytes=100)
    a = [store.add("a", b"x" * 10).token for _ in range(3)]
    with pytest.raises(heldphotos.Gone):
        store.get("a", a[:1])                                  # their oldest made room
    store.get("a", a[1:])
    b = store.add("b", b"x" * 95).token                       # over the cap: the oldest go
    with pytest.raises(heldphotos.Gone):
        store.get("a", a[1:])
    store.get("b", [b])


def test_what_the_model_read_counts_only_for_the_same_model_gate_and_tagger():
    held = heldphotos.HeldPhotos().add("p", b"x")
    gate = object()
    held.remember(Ident("m", gate), ("parts",))
    assert held.parts(Ident("m", gate)) == ("parts",)
    assert held.parts(Ident("other", gate)) is None
    assert held.parts(Ident("m", object())) is None            # the fungus check was replaced


def test_reading_a_photo_ahead_never_changes_the_search_estimate():
    import threading
    q = workqueue.ModelQueue(threading.Lock(), search_seconds=2.0, start=False, note=lambda s: None)
    job = workqueue.Job(key="ahead", photos=1, embed=lambda: np.ones((1, 4)), search=None,
                        finish=lambda v, s: {"n": s.shape})
    q.run_batch([job])
    assert job.future.result()["n"] == (1, 0)
    assert q.search_seconds == 2.0
