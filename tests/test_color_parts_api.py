"""Color the parts' routes over the real app (color_parts_api.py), SAM faked: staff only by
Human Feedback's role rule (signed out 401, other accounts 403), off unless turned on, only pool
photos Vision may still show, masks and the Fill ladder, saving in marks.json's shape, check
photos graded against the expert's colors (never announced before Done), Skip, and the
person's own observations first."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import open_limits
from test_feedback_api import FakeOrg, as_user
from test_models_and_scoreboard import Const, seed_two_species
from test_signin import HERE, ISSUER, PUBLIC_KEY, SECRET

from mycomap_vision import color_parts as cp
from mycomap_vision import color_parts_api as cpa
from mycomap_vision import feedback as fb
from mycomap_vision import yours
from mycomap_vision.api import create_app
from mycomap_vision.embed import embed_photos, photos_to_embed
from mycomap_vision.signin import SigninConfig

PLAIN = ["inat:1000", "inat:1001", "inat:1002", "inat:1003"]
GOLD = ["inat:1004", "inat:1005"]
UNSURE = {"inat:1000": 0.4, "inat:1001": 0.3, "inat:1002": 0.5, "inat:1003": 0.6,
          "inat:1004": 0.2, "inat:1005": 0.25}
EXPERT = {"cap": [[0.5, 0.5, 1, 1]]}


class FakeMasker:
    """SAM's three nested squares around the click (one square with exclude points)."""

    def __init__(self, installed=True):
        self.installed = installed
        self.calls, self.warms = [], []

    def state(self):
        return {"installed": self.installed, "loaded": bool(self.calls), "device": "cpu"}

    def warm(self, key, image):
        self.warms.append(key)
        image()
        return 0.01

    def masks(self, key, image, pts, labs, multi):
        self.calls.append((key, pts, labs, multi))
        w, h = image().size
        x, y = int(pts[0][0]), int(pts[0][1])

        def sq(r):
            m = np.zeros((h, w), bool)
            m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = True
            return m
        if multi:
            return [sq(0), sq(1), sq(3)], [0.5, 0.9, 0.7]
        return [sq(1)], [0.9]


def write_pool(folder, names=None):
    keys = PLAIN + GOLD
    names = names or {}
    labels = np.zeros((len(keys), 16), np.int8)
    labels[:, :8] = cp.CODES["cap"]                         # the top half: cap
    np.savez(folder / "pool-gilled.npz", photo_key=np.array(keys),
             record_key=np.array([str(100 + i) for i in range(len(keys))]),
             label=np.array([names.get(k, "A x") for k in keys]),
             photo_id=np.array([int(k[5:]) for k in keys], np.int64),
             grid=np.array([[4, 4]] * len(keys), np.int16), labels=labels,
             conf=np.full((len(keys), 16), 0.8, np.float16),
             unsure=np.array([UNSURE[k] for k in keys], np.float32),
             gold=np.array([k in GOLD for k in keys]), model=np.array("m/head/model.pt"),
             model_sha256=np.array("abc"), set=np.array("gilled"))
    (folder / "answers.json").write_text(json.dumps({"sets": {"gilled": {
        k: {"clicks": EXPERT, "views": [], "note": ""} for k in GOLD}}}))


def make_site(conn, tmp_path, enabled=True, masker=None, linked=None, names=None):
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    embed_photos(conn, store, Const("m1"), photos_to_embed(conn, "m1", "large", store.location,
                                                           "local"), root / "m1", log=lambda s: None)
    conn.commit()
    folder = tmp_path / "color-parts"
    folder.mkdir()
    write_pool(folder, names)
    masker = masker or FakeMasker()
    settings = cpa.Settings(enabled, folder, tmp_path / "state" / "color-parts.sqlite",
                            masker=masker)
    signin = SigninConfig(mode="identify", origin=HERE, issuer=ISSUER, public_key=PUBLIC_KEY,
                          secret=SECRET)
    app = create_app(tmp_path / "manifest.sqlite", root, backbone_loader=lambda n: Const(n),
                     limits=open_limits(), signin=signin,
                     feedback_store=fb.Store(tmp_path / "state" / "human-feedback.sqlite"),
                     feedback_org=FakeOrg(), color_parts=settings,
                     linked_accounts=yours.LinkedCache(linked or (lambda sub: yours.Linked())))
    return TestClient(app, follow_redirects=False), masker, settings


@pytest.fixture
def site(conn, tmp_path):
    return make_site(conn, tmp_path)


ROUTES = [("get", "/api/color-parts/state", None),
          ("get", "/api/color-parts/next", None),
          ("get", "/api/color-parts/photo/inat:1000", None),
          ("post", "/api/color-parts/warm", {"photo_key": "inat:1000"}),
          ("post", "/api/color-parts/mask", {"photo_key": "inat:1000", "clicks": [[0.5, 0.5]]}),
          ("post", "/api/color-parts/save", {"photo_key": "inat:1000", "accepted": True}),
          ("post", "/api/color-parts/skip", {"photo_key": "inat:1000"}),
          ("get", "/api/color-parts/guess?photo_key=inat:1000&group=gilled", None),
          ("get", "/api/color-parts/report", None)]


def call(c, method, path, body):
    return c.get(path) if method == "get" else c.post(path, json=body)


def test_only_contributors_and_up_get_the_tab_and_its_routes(site):
    c, masker, settings = site
    for who, status in ((None, 401), ("nobody-1", 403), ("member-1", 403)):
        if who:
            as_user(c, who)
        else:
            c.cookies.clear()
        for method, path, body in ROUTES:
            r = call(c, method, path, body)
            assert r.status_code == status, (who, path, r.status_code)
        assert c.get("/api/feedback/me").json()["color_parts"] is False, who
    assert masker.calls == [] and masker.warms == []
    assert cp.Store(settings.store_path).export() == {}
    for who in ("admin-1", "leader-1"):          # an admin; a Contributor (staff)
        as_user(c, who)
        assert c.get("/api/feedback/me").json()["color_parts"] is True
        assert c.get("/api/color-parts/state").status_code == 200


def test_turned_off_every_route_is_404_and_no_one_gets_the_tab(conn, tmp_path):
    c, masker, _ = make_site(conn, tmp_path, enabled=False)
    as_user(c, "admin-1")
    assert c.get("/api/feedback/me").json()["color_parts"] is False
    for method, path, body in ROUTES:
        assert call(c, method, path, body).status_code == 404, path


def test_the_state_lists_the_sets_parts_and_queues(site):
    c, _, _ = site
    as_user(c, "admin-1")
    s = c.get("/api/color-parts/state").json()
    assert s["set"] == "gilled"
    assert [p["code"] for p in s["parts"]] == [c for c, _, _ in cp.PARTS]
    assert {x["code"]: x["open"] for x in s["sets"]} == {"gilled": True, "boletes": False,
                                                       "crusts": False, "cups": False}
    assert s["queues"] == {"mine": 0, "unsure": 4}          # check photos are not a queue
    assert s["me"]["photos"] == 0 and s["me"]["check"]["weight"] is None
    assert s["sam"]["device"] == "cpu"
    assert c.get("/api/color-parts/state", params={"set": "boletes"}).status_code == 404


def test_the_next_photo_is_the_least_sure_with_vision_s_guess_and_never_says_check(site):
    c, _, _ = site
    as_user(c, "admin-1")
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["photo_key"] == "inat:1001"                    # lowest unsure among plain photos
    assert p["image"] == "/api/color-parts/photo/inat:1001" and p["width"] == 8
    assert p["guess"]["grid"] == [4, 4] and p["guess"]["labels"][:8] == [1] * 8
    assert p["guess"]["found"][0]["part"] == "cap" and "ring" in p["guess"]["not_found"]
    assert "gold" not in json.dumps(p) and "check" not in json.dumps(p)
    r = c.get("/api/color-parts/photo/inat:1001")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "no-store" in r.headers["cache-control"]
    assert c.get("/api/color-parts/photo/inat:1006").status_code == 404     # not in a pool


def test_a_photo_vision_may_no_longer_show_is_neither_served_nor_offered(site, conn):
    c, _, _ = site
    as_user(c, "admin-1")
    conn.execute("update photos set license_class = 'arr' where photo_id = 1001")
    conn.commit()
    assert c.get("/api/color-parts/photo/inat:1001").status_code == 403
    assert c.get("/api/color-parts/next").json()["photo"]["photo_key"] == "inat:1000"


def test_a_click_returns_its_mask_and_the_fill_ladder_starting_at_sam_s_small_mask(site):
    c, masker, _ = site
    as_user(c, "admin-1")
    assert c.post("/api/color-parts/warm", json={"photo_key": "inat:1000"}).json()["ready"]
    r = c.post("/api/color-parts/mask", json={"photo_key": "inat:1000",
                                               "clicks": [[0.5, 0.5, 1, 0, 0]]}).json()
    assert r["area"] == 1 and r["width"] == 8 and r["png"]
    lad = r["ladder"]
    assert lad["index"] == 0 and lad["rungs"][lad["at"]] == {"size": 0, "grow": 0, "area": 1}
    areas = [x["area"] for x in lad["rungs"]]
    assert areas == sorted(areas) and len(areas) > 2
    up = lad["rungs"][lad["at"] + 1]
    r2 = c.post("/api/color-parts/mask", json={"photo_key": "inat:1000", "clicks": [
        [0.5, 0.5, 1, up["size"], up["grow"]]]}).json()
    assert r2["area"] == up["area"]
    # An exclude click goes to SAM with the include click, as one mask.
    c.post("/api/color-parts/mask", json={"photo_key": "inat:1000",
                                          "clicks": [[0.5, 0.5, 1, 0, 0], [0.2, 0.2, 0, None]]})
    assert masker.calls[-1][2] == [1, 0] and masker.calls[-1][3] is False
    # A drag: SAM's small mask at each of its points, joined, and saved with its points.
    drag = [0.25, 0.5, 1, 0, 0, [[0.25, 0.5], [0.75, 0.5]]]
    r = c.post("/api/color-parts/mask", json={"photo_key": "inat:1000", "clicks": [drag]}).json()
    assert r["area"] == 2 and r["ladder"]["rungs"][r["ladder"]["at"]]["area"] == 2
    for bad in ([[0.2, 0.2, 0, None]], [[2, 0.5]], [], [[0.2, 0.2, 1, 0, 0, [[0.2, 0.2]]]]):
        r = c.post("/api/color-parts/mask", json={"photo_key": "inat:1000", "clicks": bad})
        assert r.status_code == 400, bad


def test_done_saves_the_clicks_in_marks_json_shape_and_each_part_s_mask(site):
    c, _, settings = site
    as_user(c, "leader-1")
    r = c.post("/api/color-parts/save", json={"photo_key": "inat:1000", "clicks": {}})
    assert r.status_code == 400 and "Nothing colored" in r.json()["detail"]
    r = c.post("/api/color-parts/save", json={
        "photo_key": "inat:1000", "note": "two caps",
        "clicks": {"cap": [[0.5, 0.25, 1, 1, 0]],
                   "stem": [[0.5, 0.75, 1, 1, 0, [[0.5, 0.75], [0.5, 0.875]]]]}}).json()
    assert r["saved"] and r["status"] == "done" and r["check"] is None
    assert r["missed_parts"] == ["stem"]           # Vision's guess had no stem there
    assert r["me"]["photos"] == 1 and r["me"]["missed_parts"] == 1
    store = cp.Store(settings.store_path)
    entry = store.export()["leader-1"]["inat:1000"]
    assert entry["clicks"] == {"cap": [[0.5, 0.25, 1, 1, 0]],
                               "stem": [[0.5, 0.75, 1, 1, 0, [[0.5, 0.75], [0.5, 0.875]]]]}
    assert entry["note"] == "two caps" and entry["done"] is True and entry["accepted"] is False
    assert set(store.masks("leader-1", "inat:1000")) == {"cap", "stem"}
    assert c.get("/api/color-parts/next").json()["photo"]["photo_key"] == "inat:1001"
    # Skip never undoes a saved coloring.
    assert c.post("/api/color-parts/skip", json={"photo_key": "inat:1000"}).json()["skipped"] is False
    assert store.entry("leader-1", "inat:1000")["status"] == "done"


def test_vision_s_guess_is_right_saves_without_sam(conn, tmp_path):
    c, masker, settings = make_site(conn, tmp_path, masker=FakeMasker(installed=False))
    as_user(c, "admin-1")
    r = c.post("/api/color-parts/mask", json={"photo_key": "inat:1000", "clicks": [[0.5, 0.5]]})
    assert r.status_code == 503 and "SAM is not installed" in r.json()["detail"]
    r = c.post("/api/color-parts/save", json={"photo_key": "inat:1000", "accepted": True}).json()
    assert r["status"] == "accepted" and masker.calls == []
    assert cp.Store(settings.store_path).export()["admin-1"]["inat:1000"]["accepted"] is True


def test_about_one_photo_in_ten_is_a_check_photo_graded_after_done(site, monkeypatch):
    c, _, settings = site
    monkeypatch.setattr(cp, "CHECK_EVERY", 3)
    as_user(c, "admin-1")
    for _ in range(2):
        p = c.get("/api/color-parts/next").json()["photo"]
        assert p["photo_key"] in PLAIN
        c.post("/api/color-parts/save", json={"photo_key": p["photo_key"], "accepted": True})
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["photo_key"] == "inat:1004"                   # the third: a check photo
    r = c.post("/api/color-parts/save", json={
        "photo_key": p["photo_key"], "clicks": {"cap": [[0.5, 0.5, 1, 1, 0]],
                                                "ring": [[0.1, 0.1, 1, 0, 0]]}}).json()
    rows = {x["part"]: x for x in r["check"]["rows"]}
    assert rows == {"cap": {**rows["cap"], "result": "matched"}}
    assert set(r["check"]["expert"]) == {"cap"} and set(r["check"]["yours"]) == {"cap", "ring"}
    assert r["me"]["check"]["score"] == 1.0 and r["me"]["check"]["weight"] == 1.0
    store = cp.Store(settings.store_path)
    assert store.answer_masks("inat:1004")["cap"].sum() == 9       # the expert's, kept
    assert store.export()["admin-1"]["inat:1004"]["check_photo"] is True
    # A missed check photo lowers the score, and the weight with it.
    for _ in range(2):
        p = c.get("/api/color-parts/next").json()["photo"]
        c.post("/api/color-parts/save", json={"photo_key": p["photo_key"], "accepted": True})
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["photo_key"] == "inat:1005"
    r = c.post("/api/color-parts/save", json={
        "photo_key": p["photo_key"], "clicks": {"stem": [[0.5, 0.5, 1, 1, 0]]}}).json()
    assert r["check"]["rows"][0]["result"] == "missed"
    assert r["check"]["rows"][0]["instead"] == "stem" and r["check"]["rows"][0]["tip"]
    assert r["me"]["check"]["score"] == 0.5 and r["me"]["check"]["weight"] == 0.5


# --- the round report (color_parts_round.py) ----------------------------------------------------

def put_report(settings, number, until, sha="new", pictures=(), people=None):
    d = settings.folder / "rounds"
    d.mkdir(exist_ok=True)
    (d / f"gilled-{number}.json").write_text(json.dumps({
        "version": 1, "set": "gilled", "round": number, "until": until, "new": {"name": "x", "sha256": sha},
        "left_out": {}, "fixes": [{"part": "ring", "label": "Ring", "photos": 2}],
        "by_person": people or {}, "parts": [],
        "pictures": [{"photo_key": k, "record_key": "100"} for k in pictures]}))


def test_with_no_round_finished_the_report_is_empty_and_says_how_far_this_one_is(site):
    c, _, _ = site
    as_user(c, "admin-1")
    c.post("/api/color-parts/save", json={"photo_key": "inat:1000", "accepted": True})
    got = c.get("/api/color-parts/report").json()
    assert got["report"] is None and got["rounds"] == []
    assert got["now"] == {"number": 1, "colored": 1, "people": 1, "target": cp.ROUND_TARGET, "reports": []}
    assert c.get("/api/color-parts/report?round=1").status_code == 404


def test_a_finished_round_starts_the_next_one_from_zero(site):
    c, _, settings = site
    as_user(c, "admin-1")
    c.post("/api/color-parts/save", json={"photo_key": "inat:1000", "accepted": True})
    put_report(settings, 1, "2999-01-01T00:00:00Z")
    r = c.get("/api/color-parts/state").json()["round"]
    assert (r["number"], r["colored"], r["people"], r["reports"]) == (2, 0, 0, [1])
    put_report(settings, 1, "2000-01-01T00:00:00Z")           # colored after round 1 ended
    r = c.get("/api/color-parts/state").json()["round"]
    assert (r["number"], r["colored"], r["people"]) == (2, 1, 1)


def test_the_report_route_gives_the_last_round_the_viewer_s_own_part_and_the_detector_in_use(site, conn):
    c, _, settings = site
    as_user(c, "admin-1")
    me = str(c.get("/api/feedback/me").json().get("sub") or "admin-1")
    put_report(settings, 1, "2026-01-01T00:00:00Z", sha="abc")          # the pool's own detector
    put_report(settings, 2, "2026-02-01T00:00:00Z", pictures=["inat:1000", "inat:1001", "inat:9"],
               people={me: {"photos": 4, "fixes": {"ring": 2}}, "someone-else": {"photos": 9, "fixes": {}}})
    conn.execute("update photos set license_class = 'arr' where photo_id = 1001")
    conn.commit()
    r = c.get("/api/color-parts/report")
    got = r.json()
    assert got["rounds"] == [1, 2] and got["report"]["round"] == 2
    assert got["report"]["you"] == {"photos": 4, "fixes": [{"part": "ring", "label": "Ring", "photos": 2}]}
    assert "someone-else" not in r.text and got["report"]["in_use"] is False
    # Not a photo that may no longer be shown, nor one that is not in the set.
    assert [p["photo_key"] for p in got["report"]["pictures"]] == ["inat:1000"]
    assert got["report"]["pictures"][0]["image"] == "/api/color-parts/photo/inat:1000"
    assert c.get("/api/color-parts/report?round=1").json()["report"]["in_use"] is True


# --- skipping, and whose photos --------------------------------------------------------------

def test_skipped_photos_are_not_offered_again(site):
    c, _, _ = site
    as_user(c, "admin-1")
    assert c.post("/api/color-parts/skip", json={"photo_key": "inat:1001"}).json()["skipped"]
    assert c.get("/api/color-parts/next").json()["photo"]["photo_key"] == "inat:1000"
    assert c.get("/api/color-parts/state").json()["me"]["photos"] == 0


def test_your_own_observations_are_those_of_your_linked_accounts(conn, tmp_path):
    def linked(sub):
        return yours.Linked(inat_ids=frozenset({8})) if sub == "admin-1" else yours.Linked()
    c, _, _ = make_site(conn, tmp_path, linked=linked)
    conn.execute("update photos set owner_user_id = 8 where photo_id in (1002, 1003)")
    conn.commit()
    as_user(c, "admin-1")
    assert c.get("/api/color-parts/state").json()["queues"]["mine"] == 2
    p = c.get("/api/color-parts/next", params={"queue": "mine"}).json()["photo"]
    assert p["photo_key"] == "inat:1002" and p["queue"] == "mine"
    as_user(c, "leader-1")
    got = c.get("/api/color-parts/next", params={"queue": "mine"}).json()
    assert got["photo"] is None and "own observations" in got["reason"]


# --- part buttons by group (Steve's draft, 2026-12-18) -------------------------------------------

PUFFBALL = {"inat:1001": "Lycoperdon perlatum"}


def test_the_state_gives_every_group_s_buttons_each_a_part_with_a_colour(site):
    c, _, _ = site
    as_user(c, "admin-1")
    s = c.get("/api/color-parts/state").json()
    groups = {g["code"]: g for g in s["groups"]}
    assert list(groups) == [g.code for g in cp.GROUPS]
    assert len(groups) == 16 and "general" in groups
    colours = {p["code"]: p["color"] for p in s["parts"]}
    for g in s["groups"]:
        assert g["buttons"][-1]["label"] == "Not sure", g["code"]
        for b in g["buttons"]:
            assert b["code"] in colours and b["color"] == colours[b["code"]] and b["what"]
    cup = {b["label"]: b["code"] for b in groups["cups"]["buttons"]}
    assert cup == {"Inner surface": "other_hymenium", "Outer surface": "cap", "Stem": "stem",
                   "Not sure": "fungus"}
    assert [b["label"] for b in groups["puffballs"]["buttons"]] == [
        "Outer skin", "Pore at the top", "Spore mass", "Sterile base", "Not sure"]


def test_a_photo_gets_its_genus_s_group_and_vision_s_guess_read_within_it(conn, tmp_path):
    c, _, _ = make_site(conn, tmp_path, names=PUFFBALL)
    as_user(c, "admin-1")
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["photo_key"] == "inat:1001"
    assert p["group"] == "puffballs" and p["genus"] == "Lycoperdon"
    g = p["guess"]
    # Vision's guess said cap; a puffball has no cap, so it reads as fungus, part unsure.
    assert g["group"] == "puffballs" and g["labels"][:8] == [cp.CODES["fungus"]] * 8
    assert [f["part"] for f in g["found"]] == ["fungus"]
    assert g["not_found"] == ["peridium", "ostiole", "gleba", "subgleba"]
    # A genus not on the list gets General's buttons, and the guess as it was.
    s = c.post("/api/color-parts/skip", json={"photo_key": "inat:1001"})
    assert s.json()["skipped"] is True
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["group"] == "general" and p["guess"]["labels"][:8] == [cp.CODES["cap"]] * 8


def test_switching_a_photo_s_group_reads_vision_s_guess_again(conn, tmp_path):
    c, _, _ = make_site(conn, tmp_path, names=PUFFBALL)
    as_user(c, "admin-1")
    r = c.get("/api/color-parts/guess", params={"photo_key": "inat:1001", "group": "gilled"})
    g = r.json()["guess"]
    assert g["group"] == "gilled" and g["labels"][:8] == [cp.CODES["cap"]] * 8
    assert g["found"][0] == {**g["found"][0], "part": "cap", "label": "Cap"}
    r = c.get("/api/color-parts/guess", params={"photo_key": "inat:1001", "group": "cups"})
    assert r.json()["guess"]["found"][0]["label"] == "Outer surface"   # a cup's word for cap
    r = c.get("/api/color-parts/guess", params={"photo_key": "inat:1001", "group": "nope"})
    assert r.status_code == 400 and "no part group" in r.json()["detail"]
    r = c.get("/api/color-parts/guess", params={"photo_key": "inat:9999", "group": "gilled"})
    assert r.status_code == 404


def test_save_takes_only_the_group_s_buttons_and_keeps_the_group(conn, tmp_path):
    c, _, settings = make_site(conn, tmp_path, names=PUFFBALL)
    as_user(c, "admin-1")
    cap = {"cap": [[0.5, 0.25, 1, 1, 0]]}
    # The photo's own group (a puffball): it has no Cap button.
    r = c.post("/api/color-parts/save", json={"photo_key": "inat:1001", "clicks": cap})
    assert r.status_code == 400 and r.json()["detail"] == "Puffballs have no Cap button"
    r = c.post("/api/color-parts/save", json={"photo_key": "inat:1001", "clicks": cap,
                                              "group": "nope"})
    assert r.status_code == 400 and "no part group" in r.json()["detail"]
    store = cp.Store(settings.store_path)
    assert store.export() == {}
    r = c.post("/api/color-parts/save", json={
        "photo_key": "inat:1001",
        "clicks": {"peridium": [[0.5, 0.25, 1, 1, 0]], "ostiole": [[0.5, 0.75, 1, 0, 0]]}})
    assert r.status_code == 200 and r.json()["missed_labels"] == ["Outer skin", "Pore at the top"]
    entry = store.export()["admin-1"]["inat:1001"]
    assert entry["group"] == "puffballs" and set(entry["clicks"]) == {"peridium", "ostiole"}
    # Switched to another group on the page: its buttons, and the group saved with it.
    r = c.post("/api/color-parts/save", json={"photo_key": "inat:1000", "clicks": cap,
                                              "group": "cups"})
    assert r.status_code == 200
    assert store.export()["admin-1"]["inat:1000"]["group"] == "cups"


def test_a_check_photo_s_result_names_parts_by_the_group_s_buttons(conn, tmp_path, monkeypatch):
    c, _, _ = make_site(conn, tmp_path, names={"inat:1004": "Peziza varia"})
    monkeypatch.setattr(cp, "CHECK_EVERY", 1)
    as_user(c, "admin-1")
    p = c.get("/api/color-parts/next").json()["photo"]
    assert p["photo_key"] == "inat:1004" and p["group"] == "cups"
    r = c.post("/api/color-parts/save", json={
        "photo_key": "inat:1004", "clicks": {"stem": [[0.5, 0.5, 1, 1, 0]]}}).json()
    row = r["check"]["rows"][0]
    assert row["part"] == "cap" and row["label"] == "Outer surface" and row["result"] == "missed"
    assert row["instead_label"] == "Stem" and row["tip"] == "The outside of the cup."


def test_switching_buttons_does_not_change_what_a_check_photo_asks_for(conn, tmp_path, monkeypatch):
    # The expert's Cap has no puffball button: not asked, whichever buttons were used.
    c, _, _ = make_site(conn, tmp_path, names={"inat:1004": "Lycoperdon perlatum"})
    monkeypatch.setattr(cp, "CHECK_EVERY", 1)
    as_user(c, "admin-1")
    assert c.get("/api/color-parts/next").json()["photo"]["photo_key"] == "inat:1004"
    r = c.post("/api/color-parts/save", json={
        "photo_key": "inat:1004", "group": "general",
        "clicks": {"stem": [[0.5, 0.5, 1, 1, 0]]}}).json()
    assert r["saved"] and r["check"] is None                # nothing to ask: an ordinary photo
    assert r["me"]["check"]["score"] is None
