"""Retraining the part detector on a round and the round report (color_parts_round.py): whose marks
count and how much, what two people disagreeing does, what is never trained on, how old and new
are scored on the same photos, and what each person may see of a report. Every figure here comes
from made-up photos whose right answer is known."""

import csv
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from mycomap_vision import color_parts as cp
from mycomap_vision import color_parts_round as r

C = cp.CODES
GRID = (4, 4)
N = 16
FEATS = 40


def colors(*codes):
    return np.array(codes, np.int8)


# --- whose marks count --------------------------------------------------------------------------

def test_a_person_s_check_score_sets_how_much_their_colors_count():
    assert r.trust(0, 0) == 0.5                     # no check photo yet: half
    assert r.trust(2, 2) == 0.5                     # two parts say too little
    assert r.trust(9, 10) == 1.0 and r.trust(10, 10) == 1.0
    assert r.trust(8.5, 10) == 0.85
    assert r.trust(5, 10) == 0.5
    assert r.trust(4.5, 10) == 0.0                  # under half right: not used


def test_people_who_agree_count_as_the_surer_one_and_an_even_split_is_left_out():
    guess = colors(0, 0, 0)
    a = r.Coloring(1.0, colors(C["cap"], C["cap"], 0))
    b = r.Coloring(1.0, colors(C["cap"], C["stem"], 0))
    lab, wt = r.merge([a, b], guess)
    assert lab.tolist() == [C["cap"], r.LEFT_OUT, 0]
    assert wt.tolist() == [1.0, 0.0, 1.0]


def test_a_disagreement_goes_to_the_heavier_side_by_how_much_it_wins():
    guess = colors(0)
    a = r.Coloring(1.0, colors(C["gills"]))
    b = r.Coloring(0.6, colors(C["cap"]))
    lab, wt = r.merge([a, b], guess)
    assert lab.tolist() == [C["gills"]] and wt[0] == pytest.approx(0.25)
    third = r.Coloring(1.0, colors(C["cap"]))       # now two say cap
    lab, wt = r.merge([a, b, third], guess)
    assert lab.tolist() == [C["cap"]] and wt[0] == pytest.approx(0.6 / 2.6, abs=1e-6)


def test_a_coarser_name_backs_a_finer_one_instead_of_disagreeing():
    guess = colors(0, 0)
    a = r.Coloring(1.0, colors(C["hymenium"], C["fungus"]))
    b = r.Coloring(1.0, colors(C["gills"], C["ring"]))
    lab, wt = r.merge([a, b], guess)
    assert lab.tolist() == [C["gills"], C["ring"]] and wt.tolist() == [1.0, 1.0]


def test_not_coloring_a_square_is_never_a_vote_against_someone_who_did():
    a = r.Coloring(1.0, colors(0))
    b = r.Coloring(0.5, colors(C["ring"]))
    lab, wt = r.merge([a, b], colors(C["stem"]))
    assert lab.tolist() == [C["ring"]] and wt.tolist() == [0.5]


def test_an_uncolored_square_is_background_only_where_vision_said_so_too():
    # The round asks for rings and bases: a cap nobody colored must not be taught as background.
    lab, wt = r.merge([r.Coloring(1.0, colors(0, 0, C["ring"]))], colors(0, C["cap"], C["stem"]))
    assert lab.tolist() == [0, r.LEFT_OUT, C["ring"]] and wt.tolist() == [1.0, 0.0, 1.0]


def test_a_person_under_half_right_changes_nothing():
    a, bad = r.Coloring(1.0, colors(C["cap"])), r.Coloring(0.0, colors(C["stem"]))
    assert [v.tolist() for v in r.merge([a, bad], colors(0))] == [[C["cap"]], [1.0]]
    assert r.merge([bad], colors(0))[0].tolist() == [r.LEFT_OUT]


def test_a_marked_spot_stands_unless_someone_colored_that_square_as_something_else():
    X = np.zeros((1, FEATS), np.float16)

    def points(*cs):
        return r.from_colorings("k", "1", "A x", "gilled", (1, 1), X, colors(0), list(cs)).points
    thin = r.Coloring(1.0, colors(0), [(0, C["stem"])])       # too thin to cover its square
    assert points(thin) == [(0, C["stem"], 1.0)]
    assert points(thin, r.Coloring(1.0, colors(0))) == [(0, C["stem"], 1.0)]
    assert points(thin, r.Coloring(1.0, colors(C["ring"]))) == [(0, C["stem"], 1.0)]   # a stem's part
    assert points(thin, r.Coloring(1.0, colors(C["cap"]))) == []


# --- squares ----------------------------------------------------------------------------------------

def test_a_square_takes_the_finest_part_covering_40_percent_of_it():
    m = np.zeros((40, 40), bool)
    stem, ring, thin = m.copy(), m.copy(), m.copy()
    stem[:, :10] = True
    ring[:10, :10] = True
    thin[:10, 20:23] = True                                   # 30% of one square
    lab = r.square_labels({"stem": stem, "ring": ring, "cap": thin}, GRID).reshape(GRID)
    assert lab[:, 0].tolist() == [C["ring"], C["stem"], C["stem"], C["stem"]]
    assert lab[0, 2] == C["fungus"] and lab[1, 2] == 0


def test_marked_spots_are_include_clicks_and_every_point_of_a_drag_once_per_square():
    clicks = {"stem": [[0.1, 0.1, 1, 0, 0, [[0.1, 0.1], [0.12, 0.12], [0.1, 0.9]]]],
              "cap": [[0.9, 0.1, 1, 0], [0.9, 0.9, 0, None]], "fungus": [[0.5, 0.5, 1, 0]]}
    assert r.marked_points(clicks, GRID) == [(0, C["stem"]), (12, C["stem"]), (3, C["cap"])]


# --- what training is told -------------------------------------------------------------------------------

def test_a_part_with_finer_parts_under_it_is_met_only_by_itself():
    # Strict stem is what stopped the detector calling stems bases (12/18).
    assert set(r.STRICT) == {"hymenium", "stem", "peridium", "gleba"}
    A = r.allowed()
    for parent, child in (("stem", "base"), ("stem", "ring"), ("hymenium", "gills"),
                          ("peridium", "ostiole"), ("gleba", "peridioles")):
        assert A[C[parent], C[parent]] and not A[C[parent], C[child]], parent
    assert A[C["fungus"], C["cap"]] and not A[C["background"], C["cap"]]     # an edge square


# --- scoring ----------------------------------------------------------------------------------------------

def photo(key, spots, labels=None, gold=False):
    labels = np.zeros(N, np.int8) if labels is None else labels
    return r.Photo(key, key, "A x", "gilled", GRID, np.zeros((N, FEATS), np.float16), labels,
                   np.ones(N, np.float32), [(q, C[p], 1.0) for q, p in spots], gold=gold)


def answers(photos, code):
    return {p.key: np.full(N, C[code], np.int8) for p in photos}


def test_a_detector_that_calls_everything_ring_does_not_look_good_on_rings():
    labels = np.array([C["ring"]] + [C["cap"]] * 15, np.int8)
    ps = [photo(str(i), [(0, "ring")], labels) for i in range(10)]
    row = r.compare(ps, answers(ps, "cap"), answers(ps, "ring"), "ring")
    assert (row["before"], row["after"]) == (0.0, 1.0)
    assert row["called_before"] == {"squares": 0, "right": None}
    assert row["called_after"] == {"squares": 160, "right": 0.0625}


def test_under_eight_photos_or_fifteen_spots_is_too_few_to_tell():
    seven = [photo(str(i), [(q, "ring") for q in range(4)]) for i in range(7)]
    assert r.compare(seven, answers(seven, "cap"), answers(seven, "ring"), "ring")["verdict"] == "too few"
    ten = [photo(str(i), [(0, "ring")]) for i in range(10)]
    assert r.compare(ten, answers(ten, "cap"), answers(ten, "ring"), "ring")["verdict"] == "too few"
    enough = [photo(str(i), [(0, "ring"), (1, "ring")]) for i in range(8)]
    assert r.compare(enough, answers(enough, "cap"), answers(enough, "ring"), "ring")["verdict"] == "better"
    assert r.compare(enough, answers(enough, "ring"), answers(enough, "cap"), "ring")["verdict"] == "worse"


def test_a_change_resting_on_one_photo_is_no_clear_change():
    ps = [photo(str(i), [(0, "cap"), (1, "cap")]) for i in range(12)]
    old, new = answers(ps, "cap"), answers(ps, "cap")
    old["3"][:] = C["stem"]
    row = r.compare(ps, old, new, "cap")
    assert row["after"] > row["before"] and row["verdict"] == "same"


def test_pictures_show_the_best_and_the_worst_change_and_never_a_check_photo():
    ps = [photo("best", [(0, "cap"), (1, "cap")]), photo("worst", [(0, "stem")]),
          photo("same", [(0, "ring")]), photo("check", [(0, "cap")] * 3, gold=True)]
    old, new = answers(ps, "stem"), answers(ps, "cap")
    got = r.pictures(ps, old, new, 2)
    assert [p["photo_key"] for p in got] == ["best", "worst"]
    assert (got[0]["right_before"], got[0]["right_after"]) == (0, 2)
    assert "check" not in [p["photo_key"] for p in r.pictures(ps, old, new, 9)]


def test_the_next_target_is_the_part_we_know_least_about_then_the_weakest():
    def row(part, v, after=0.5, cross="too few"):
        return {"part": part, "label": part, "verdict": v, "after": after, "photos": 3,
                "cross": {"verdict": cross, "after": after, "photos": 5}}
    rows = [row("cap", "same", 0.9), row("ring", "too few"), row("base", "too few"), row("section", "too few")]
    assert r.next_target(rows, {"ring": 9, "base": 4})["part"] == "base"
    assert r.next_target([row("cap", "same", 0.9), row("stem", "worse", 0.4)], {})["part"] == "stem"
    # The five-way check could tell on base, so ring is the one we know least about.
    rows[2] = row("base", "too few", cross="better")
    assert r.next_target(rows, {"ring": 9, "base": 4})["part"] == "ring"
    assert r.next_target(rows, {"ring": 9})["scored_photos"] == 5
    assert r.next_target([], {}) is None


# --- a whole round on made-up photos ---------------------------------------------------------------------------

SETS = {"gilled": "sae-parts", "boletes": "sae-parts2"}
CURRENT = {}                    # the made-up current detector: the same gold every time, trained once
LAYOUT = np.array([C["cap"]] * 4 + [C["stem"]] * 4 + [C["ring"]] * 2 + [0] * 6, np.int8)


def features(rng, labels):
    X = rng.normal(0, 0.3, (N, FEATS))
    X[np.arange(N), labels.astype(int)] += 3
    return X.astype(np.float16)


def mask_of(code):
    return np.kron((LAYOUT == code).reshape(GRID), np.ones((8, 8), bool))


def clicks_of(parts):
    out = {}
    for p in parts:
        q = int(np.flatnonzero(LAYOUT == C[p])[0])
        out[p] = [[(q % 4 + 0.5) / 4, (q // 4 + 0.5) / 4, 1, 0, 0]]
    return out


@pytest.fixture
def world(tmp_path):
    """24 gold photos a set (20 train, 4 scored), 60 plain gilled photos, a current detector
    that has never seen a ring, and an empty store. Needs PyTorch, which CI leaves out."""
    torch = pytest.importorskip("torch")
    data, rng = tmp_path / "data", np.random.default_rng(1)
    rel = data / "research-releases"
    (rel / "v1").mkdir(parents=True), (rel / "v1-test").mkdir()
    con = sqlite3.connect(rel / "v1" / "release.sqlite")
    con.execute("create table photos (photo_key, record_key, manifest_photo_id, public_trainable)")
    con.execute("create table records (record_key, split)")
    man = sqlite3.connect(data / "manifest.sqlite")
    man.execute("create table photos (photo_id, source, license_class, ok_for_export)")
    tst = sqlite3.connect(rel / "v1-test" / "release.sqlite")
    tst.execute("create table records (record_key)")
    pid = 0
    for code, folder in SETS.items():
        d = data / folder
        (d / "gold").mkdir(parents=True)
        n_gold, n = 24, 84 if code == "gilled" else 24
        rows, X = [], []
        for i in range(n):
            pid += 1
            key, rec = f"inat:{pid}", str(10000 + pid)
            rows.append({"photo_key": key, "record_key": rec, "label": "Amanita x"})
            X.append(features(rng, LAYOUT))
            con.execute("insert into photos values (?,?,?,1)", (key, rec, pid))
            con.execute("insert into records values (?, 'train')", (rec,))
            man.execute("insert into photos values (?, 'inat', 'open', 0)", (pid,))
        with open(d / "kept.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["photo_key", "record_key", "label"], delimiter="\t")
            w.writeheader(), w.writerows(rows)
        np.savez(d / "feats32.npz", index=np.arange(n), grid=np.array([GRID] * n), X=np.stack(X))
        marks = {rows[i]["photo_key"]: {"clicks": clicks_of(["cap", "stem"]), "done": True}
                 for i in range(n_gold)}
        (d / "gold" / "marks.json").write_text(json.dumps(marks))
        no_ring = np.where(LAYOUT == C["ring"], C["stem"], LAYOUT).astype(np.int8)
        cache = d / "gold" / "labels32.npz"
        np.savez(cache, labels=np.array({i: no_ring for i in range(n_gold)}, dtype=object))
        import os
        os.utime(d / "gold" / "marks.json", (1, 1))
    for c in (con, man, tst):
        c.commit(), c.close()
    gold = [p for f in SETS.values() for p in r.read_gold(data / f, "gilled")[0]]
    ck = CURRENT.get("ck") or CURRENT.setdefault("ck", r.train_head(gold, epochs=80))
    model = cp.default_model(data)
    model.parent.mkdir(parents=True)
    torch.save(ck, model)
    store = cp.Store(tmp_path / "copy.sqlite")
    return SimpleNamespace(data=data, store=store, file=tmp_path / "copy.sqlite", model=model,
                           sha=r._sha(model), out=tmp_path / "out",
                           plain=[f"inat:{i}" for i in range(25, 85)], gold=[f"inat:{i}" for i in range(1, 25)],
                           record=lambda key: str(10000 + int(key[5:])))


def color(w, user, keys, parts=("cap", "stem", "ring"), **kw):
    for k in keys:
        entry = {"clicks": clicks_of(parts), "photo_key": k, "accepted": False, "group": "gilled"}
        w.store.save(user, k, "gilled", "done", entry, {p: mask_of(C[p]) for p in parts},
                     missed=["ring"] if "ring" in parts else [], guess_model=w.sha, **kw)


def pass_checks(w, user, matched=10.0, total=10):
    w.store.save(user, w.gold[0], "gilled", "done", {"clicks": clicks_of(["cap"])}, {"cap": mask_of(C["cap"])},
                 check_photo=True, check={"matched": matched, "total": total, "rows": []})


def retrain(w, **kw):
    kw = {"epochs": 80, "note": lambda s: None, **kw}
    return r.run(w.data, w.file, "gilled", 1, w.out, w.model, **kw)


def test_a_round_of_ring_colorings_teaches_rings_and_the_report_says_so(world):
    pass_checks(world, "ann"), pass_checks(world, "bo")
    color(world, "ann", world.plain[:40]), color(world, "bo", world.plain[40:])
    rep = retrain(world)
    rows = {p["part"]: p for p in rep["parts"]}
    assert rows["ring"]["before"] == 0.0 and rows["ring"]["after"] >= 0.75
    assert rows["ring"]["cross"]["photos"] == 60 and rows["ring"]["cross"]["verdict"] == "better"
    assert rows["cap"]["cross"]["verdict"] == "same" and rows["base"]["verdict"] == "too few"
    assert rows["base"]["before"] is None and rep["next"]["part"] == "base"
    held = [k for k in world.plain if r.fold_of(world.record(k)) == r.HELD_FOLD]
    assert rep["scored"] == {"gold": 4, "round": len(held), "cross": 60}
    assert rep["trained"] == {"gold": 40, "round": 60 - len(held)}
    assert rep["trust"] == {"full": 2, "part": 0, "none": 0}
    assert (rep["colored"], rep["people"]) == (61, 2)          # with the check photo both colored
    assert rep["fixes"] == [{"part": "ring", "label": "Ring", "photos": 60}]
    assert [s["set"] for s in rep["other_sets"]] == ["boletes"]
    assert {p["photo_key"] for p in rep["pictures"]} <= set(held)
    # The file is what the pools are built with, and it answers as it was scored.
    new = world.out / "gilled-1" / "model.pt"
    assert rep["new"]["sha256"] == r._sha(new) != rep["old"]["sha256"]
    X = r.read_features(world.data / "sae-parts", {held[0]})[held[0]]["X"]
    assert cp.NAME[int(cp.head_predict(new, X)[0][8])] == "ring"
    assert "TEST" not in r.summary(rep) and "Ring" in r.summary(rep)


def test_a_retrain_never_writes_over_a_detector_or_a_report(world):
    d = world.out / "gilled-1"
    d.mkdir(parents=True)
    (d / "model.pt").write_bytes(b"the one in use")
    color(world, "ann", world.plain)
    with pytest.raises(ValueError, match="already holds"):
        retrain(world)
    assert (d / "model.pt").read_bytes() == b"the one in use"


def trained_records(world, monkeypatch):
    """The records of the photos each training run was given."""
    seen, real = [], r.train_head

    def spy(photos, **kw):
        seen.append({p.record_key for p in photos})
        return real(photos, **{**kw, "epochs": 1})
    monkeypatch.setattr(r, "train_head", spy)
    retrain(world)
    return seen


def test_no_photo_is_scored_by_a_detector_that_trained_on_its_observation(world, monkeypatch):
    # A second photo of a held-back observation, and one of a check photo's observation.
    held = next(k for k in world.plain if r.fold_of(world.record(k)) == r.HELD_FOLD)
    free = [k for k in world.plain if r.fold_of(world.record(k)) != r.HELD_FOLD][:2]
    con = sqlite3.connect(world.data / "research-releases" / "v1" / "release.sqlite")
    con.execute("update photos set record_key = ? where photo_key = ?", (world.record(held), free[0]))
    con.execute("update photos set record_key = ? where photo_key = ?", (world.record(world.gold[23]), free[1]))
    con.commit(), con.close()
    pass_checks(world, "ann")
    color(world, "ann", world.plain)
    runs = trained_records(world, monkeypatch)
    assert len(runs) == r.FOLDS
    for fold, records in enumerate(runs):
        mine = records - {world.record(k) for k in world.gold} - {str(v) for v in range(10085, 10109)}
        assert mine and all(r.fold_of(rec) != fold for rec in mine), fold
        assert world.record(world.gold[23]) not in records       # a scored gold photo


def test_check_photos_colored_by_others_and_uncleared_photos_are_never_trained_on(world, monkeypatch):
    con = sqlite3.connect(world.data / "research-releases" / "v1" / "release.sqlite")
    con.execute("update records set split = 'val' where record_key = ?", (world.record(world.plain[0]),))
    con.execute("update photos set public_trainable = 0 where photo_key = ?", (world.plain[1],))
    con.commit(), con.close()
    tst = sqlite3.connect(world.data / "research-releases" / "v1-test" / "release.sqlite")
    tst.execute("insert into records values (?)", (world.record(world.plain[2]),))
    tst.commit(), tst.close()
    pass_checks(world, "ann")
    color(world, "ann", world.plain)
    color(world, "ann", [world.gold[22]], check_photo=True)
    for records in trained_records(world, monkeypatch):
        assert not records & {world.record(k) for k in world.plain[:3] + [world.gold[22]]}


def read_round(w):
    st = r.read_store(w.file, "gilled")
    folder = w.data / "sae-parts"
    ok = r.cleared_photos(w.data, w.plain)
    return r.round_photos(st, r.read_features(folder, set(w.plain)), ok, w.model, w.sha, "gilled", set())


def test_only_a_person_s_own_colors_with_full_weight_are_scored_against(world):
    pass_checks(world, "ann"), pass_checks(world, "cy", 7.0), pass_checks(world, "dee", 3.0)
    color(world, "ann", world.plain[:2]), color(world, "cy", world.plain[2:4])
    color(world, "dee", world.plain[4:6]), color(world, "new", world.plain[6:8])
    train, scorable, left = read_round(world)
    assert [p.key for p in train] == sorted(world.plain[:4] + world.plain[6:8])
    assert [p.key for p in scorable] == world.plain[:2]
    assert left["check score under 50%"] == 2 and left["check photos, kept for scoring"] == 3
    weight = {p.key: float(p.weight.max()) for p in train}
    assert weight[world.plain[0]] == 1.0 and weight[world.plain[2]] == pytest.approx(0.7)
    assert weight[world.plain[6]] == 0.5


def test_agreeing_with_the_guess_counts_half_is_never_scored_and_needs_the_same_detector(world):
    pass_checks(world, "ann")
    entry = {"clicks": {}, "accepted": True, "group": "gilled"}
    world.store.save("ann", world.plain[0], "gilled", "accepted", entry, {}, guess_model=world.sha)
    world.store.save("ann", world.plain[1], "gilled", "accepted", entry, {}, guess_model="an older one")
    train, scorable, left = read_round(world)
    assert [p.key for p in train] == [world.plain[0]] and scorable == []
    assert float(train[0].weight.max()) == 0.5
    assert train[0].labels[0] == C["cap"]                      # Vision's own answer
    assert left["agreed with an earlier detector's guess"] == 1


def test_since_counts_only_this_round_but_older_colors_still_train(world):
    pass_checks(world, "ann")
    color(world, "ann", world.plain[:30])
    world.store.conn.execute("update colorings set created_at = '2026-01-01T00:00:00Z'")
    world.store.conn.commit()
    color(world, "ann", world.plain[30:])
    rep = retrain(world, since="2026-06-01T00:00:00Z", epochs=1)
    assert rep["colored"] == 30 and rep["by_person"]["ann"]["photos"] == 30
    assert rep["scored"]["cross"] == 60


# --- copying the live colorings ----------------------------------------------------------------------------------

def test_the_copy_opens_the_live_file_read_only_and_comes_back_whole(world, tmp_path):
    import io
    import sys
    color(world, "ann", world.plain[:2])
    calls = []

    def ssh(cmd, input, **kw):
        calls.append((cmd, input.decode()))
        out, was = io.StringIO(), sys.stdout
        out.reconfigure = lambda **k: None
        sys.stdout = out
        try:
            exec(input.decode(), {})
        finally:
            sys.stdout = was
        return SimpleNamespace(returncode=0, stdout=out.getvalue().encode(), stderr=b"")
    before = world.file.read_bytes()
    dest = tmp_path / "round-1.sqlite"
    assert r.copy_store("box", world.file.as_posix(), dest, runner=ssh) == 2
    assert calls[0][0] == ["ssh", "box", "python3 -"] and "?mode=ro" in calls[0][1]
    assert world.file.read_bytes() == before
    a, b = r.read_store(world.file, "gilled"), r.read_store(dest, "gilled")
    assert [x["key"] for x in a["rows"]] == [x["key"] for x in b["rows"]]
    assert (a["rows"][0]["masks"]["ring"] == b["rows"][0]["masks"]["ring"]).all()
    with pytest.raises(ValueError, match="exists"):
        r.copy_store("box", world.file.as_posix(), dest, runner=ssh)


@pytest.mark.parametrize("code, out", [(1, b""), (0, b"BEGIN TRANSACTION;\nCREATE TABLE colorings (a);")])
def test_a_failed_or_cut_short_copy_keeps_nothing(tmp_path, code, out):
    def ssh(cmd, **kw):
        return SimpleNamespace(returncode=code, stdout=out, stderr=b"no such file")
    with pytest.raises(ValueError):
        r.copy_store("box", "/srv/x.sqlite", tmp_path / "c.sqlite", runner=ssh)
    assert list(tmp_path.iterdir()) == []


# --- what a person sees of a report ---------------------------------------------------------------------------------

REPORT = {"version": 1, "set": "gilled", "round": 1, "until": "2026-12-21T00:00:00Z",
          "new": {"name": "gilled-1", "sha256": "new"}, "left_out": {"x": 1},
          "fixes": [{"part": "ring", "label": "Ring", "photos": 5}],
          "by_person": {"ann": {"photos": 3, "fixes": {"ring": 3}}, "bo": {"photos": 2, "fixes": {}}},
          "pictures": [{"photo_key": "inat:1", "record_key": "7"}, {"photo_key": "inat:2", "record_key": "8"}]}


def test_a_viewer_gets_their_own_part_no_one_else_s_and_only_showable_photos():
    got = r.for_viewer(REPORT, "ann", "old", lambda k: k == "inat:1", lambda rec: f"u/{rec}")
    assert got["you"] == {"photos": 3, "fixes": [{"part": "ring", "label": "Ring", "photos": 3}]}
    assert "by_person" not in got and "bo" not in json.dumps(got)
    assert [p["photo_key"] for p in got["pictures"]] == ["inat:1"]
    assert got["pictures"][0]["observation_url"] == "u/7"
    assert got["in_use"] is False
    assert r.for_viewer(REPORT, "cy", "new", lambda k: True, str)["you"] is None
    assert r.for_viewer(REPORT, "cy", "new", lambda k: True, str)["in_use"] is True


def test_reports_are_read_by_set_and_number_and_a_broken_file_is_skipped(tmp_path):
    d = tmp_path / "rounds"
    d.mkdir()
    (d / "gilled-1.json").write_text(json.dumps(REPORT))
    (d / "gilled-2.json").write_text("{half")
    (d / "gilled-3.json").write_text(json.dumps({**REPORT, "set": "boletes", "round": 3}))
    (d / "gilled-4.json").write_text("[]")
    assert list(r.read_reports(tmp_path, "gilled")) == [1]
    assert r.read_reports(tmp_path / "none", "gilled") == {}
