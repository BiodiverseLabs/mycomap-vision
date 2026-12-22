"""Crops that show only a field slip's printed logo (Steve, 2026-12-22): left out of Vision and of
the training export, while the photo, its other crops and every decision stay as they were."""

import json
import sqlite3
import time

import numpy as np
import pytest
from test_feedback_export import backup, export_paper
from test_recovered_labels import (CUT, KEY, ME, T0, item_of, paper_site, seed_line,
                                   store, write_seed)  # noqa: F401 - store is a fixture

from mycomap_vision import embed, logo_crops
from mycomap_vision import feedback as fb
from mycomap_vision import feedback_export as fx
from mycomap_vision import modified_photos as mp
from mycomap_vision import recovered_labels as rl

ONE = ("inat:1", 1, 0.1, 0.125, 0.3, 0.375, 0.8)         # crop 1 of photo 1, as Vision holds it


def logo_list(path, *rows):
    path.write_text("\n".join("\t".join(map(str, r)) for r in (rl.LOGO_COLUMNS, *rows)) + "\n",
                    encoding="utf-8")
    return path


def crops_in_use(s):
    return {k: [n for n, _ in v["boxes"]] for k, v in rl.accepted_crops(s).items()}


def test_a_logo_crop_leaves_vision_and_the_photos_other_crop_and_exclusion_stay(store, conn, tmp_path):
    s, _ = store
    fb.sync_crops(s, conn)
    before, was = s.excluded_photos(), fb.crops_fingerprint(conn)
    out = fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))[0]
    assert (out["marked"], out["no_crop"], out["moved"]) == (1, 0, 0)
    assert crops_in_use(s) == {"inat:1": [2], "inat:2": [1]}
    assert fb.sync_crops(s, conn)["crops"] == 2 and fb.crops_fingerprint(conn) != was
    assert s.excluded_photos() == before and item_of(s, "inat:1")["status"] == "open"
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "none.tsv"))      # an empty list undoes it
    assert crops_in_use(s) == {"inat:1": [1, 2], "inat:2": [1]}


def test_a_photo_whose_only_crop_is_the_logo_gives_no_crop(store, conn, tmp_path):
    s, _ = store
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv",
                                                ("inat:2", 1, 0, 0, 0.4, 0.5, 0.9)))
    assert crops_in_use(s) == {"inat:1": [1, 2]} and "inat:2" in s.excluded_photos()


def test_a_reviewer_has_the_last_word_but_a_save_from_before_the_mark_is_not_one(store, conn, tmp_path):
    s, _ = store
    choose = lambda **k: rl.batch_decide(s, [{"item_id": item_of(s, "inat:1")["id"], **k}], ME)  # noqa: E731
    choose(include=[1, 2])                               # a page save, before anyone saw the mark
    time.sleep(0.02)
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))
    assert crops_in_use(s)["inat:1"] == [2]
    time.sleep(0.02)
    choose(include=[2])
    assert crops_in_use(s)["inat:1"] == [2]
    time.sleep(0.02)
    choose(include=[1, 2])                               # included again, after the mark
    assert crops_in_use(s)["inat:1"] == [1, 2]


def test_a_crop_a_reviewer_moved_is_not_marked(store, conn, tmp_path):
    s, _ = store
    rl.batch_decide(s, [{"item_id": item_of(s, "inat:1")["id"], "include": [1, 2],
                         "boxes": {"1": [400, 100, 700, 400]}}], ME)
    out = fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE, ("inat:9", 1, 0, 0, 1, 1, 0.9)))[0]
    assert (out["marked"], out["moved"], out["no_crop"]) == (0, 1, 1)
    assert crops_in_use(s)["inat:1"] == [1, 2]


def test_the_review_page_starts_a_logo_crop_as_left_out_and_says_why(store, conn, tmp_path):
    s, _ = store
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))
    tile = next(t for t in rl.tiles(rl.queue_items(s)) if t["photo_key"] == "inat:1")
    assert [(c["logo"], c["decision"]) for c in tile["crops"]] == [(True, "reject"), (False, None)]
    assert tile["status"] == "open"
    assert "logo_crops" not in item_of(s, "inat:1")                          # the store's item is as it was


def test_the_research_page_drops_a_logo_crop_without_a_restart(store, conn, tmp_path):
    s, _ = store
    src = mp.Source(s, every=0)
    of = lambda: {c["photo_key"]: [x["n"] for x in c["crops"]] for c in src.cards()}  # noqa: E731
    assert of()["inat:1"] == [1, 2]
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))
    assert of()["inat:1"] == [2]


@pytest.mark.parametrize("bad", [[ONE, ONE], [("inat:1", "x", 0, 0, 1, 1, 0.9)]])
def test_a_bad_logo_list_is_refused_whole(store, conn, tmp_path, bad):
    s, _ = store
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))
    with pytest.raises(fb.FeedbackError):
        fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "bad.tsv", *bad))
    assert crops_in_use(s)["inat:1"] == [2]                                  # the list before stands


# --- finding them by fingerprint --------------------------------------------------------------

def crop_manifest(tmp_path, logos=8, others=6):
    """Crops 1..logos of one printed logo (nearly one vector), then others of anything else."""
    rng = np.random.default_rng(4)
    base = rng.normal(size=64)
    v = [base + rng.normal(size=64) * 0.4 for _ in range(logos)] + list(rng.normal(size=(others, 64)))
    v = np.array(v, np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c = sqlite3.connect(tmp_path / "m.sqlite")
    fb.ensure_crops_schema(c)
    c.executescript(embed.SCHEMA)
    for i in range(len(v)):
        c.execute("insert into feedback_photo_crops values (?,?,?,?,?,?,?,?)", (i + 1, 1, f"inat:{i + 1}", 0, 0, 0.5, 0.5, "v"))
        c.execute("insert into embeddings (backbone, photo_id, shard, row, created_at) values (?,?,?,?,?)",
                  ("m", embed.crop_vector_id(i + 1, 1), i % 2, i // 2, "2026-12-22"))
    for s in (0, 1):
        np.save(tmp_path / f"shard-{s:05d}.npy", v[s::2].astype(np.float16))
    return c


def known(k):
    return [{"photo_key": f"inat:{i + 1}", "n": 1, "l": 0, "t": 0, "r": 0.5, "b": 0.5, "score": 0.9} for i in range(k)]


def test_new_logo_crops_are_found_from_the_known_ones_and_specimens_are_not(tmp_path):
    rows, counts = logo_crops.find(crop_manifest(tmp_path), "m", tmp_path, known(5))
    assert [r["photo_key"] for r in rows] == [f"inat:{i}" for i in range(1, 9)]
    assert counts == {"known": 5, "new": 3, "crops_compared": 14}
    logo_crops.write_list(rows, tmp_path / "out.tsv")
    assert [json.loads(r["n"]) for r in logo_crops.read_list(tmp_path / "out.tsv")] == [1] * 8


def test_a_specimen_that_matches_one_known_logo_by_chance_is_not_listed(tmp_path):
    c = crop_manifest(tmp_path)
    ids, vecs = logo_crops.crop_vectors(c, "m", tmp_path)
    logos = {embed.crop_vector_id(i, 1) for i in range(1, 6)}
    odd = embed.crop_vector_id(9, 1)                       # a specimen wrongly on the known list
    twin = embed.crop_vector_id(10, 1)
    vecs[ids == twin] = vecs[ids == odd]
    got = logo_crops.matches(ids, vecs, logos | {odd})
    assert got[twin] < 0.5 and got[embed.crop_vector_id(8, 1)] > 0.7


def test_too_few_known_logos_with_this_models_fingerprint_refuses(tmp_path):
    with pytest.raises(ValueError, match="known logo crops"):
        logo_crops.find(crop_manifest(tmp_path), "m", tmp_path, known(2))


def test_the_training_export_leaves_out_a_logo_crop_marked_by_its_date(tmp_path, conn):
    s, live, rel = paper_site(tmp_path, conn)
    fb.seed_files(s, conn, slip_crops=write_seed(tmp_path / "crops.tsv", [
        seed_line("inat:1", "10", 0.8, [[100, 100, 300, 300], [500, 400, 900, 800]])]))
    s.conn.execute("update items set created_at = ? where item_type = ?", (T0 + 2, rl.ITEM_TYPE))
    s.conn.commit()
    excl, _ = export_paper(backup(live, tmp_path / "a.sqlite"), rel, CUT, KEY, live)
    fb.seed_files(s, conn, logo_crops=logo_list(tmp_path / "l.tsv", ONE))

    def crops(name, marked_at):
        s.conn.execute("update recovered_logo_crops set at = ?", (marked_at,))
        s.conn.commit()
        data, _ = fx.export_crops(backup(live, tmp_path / name), rel, CUT, KEY, live)
        return [x.split("\t")[fx.CROP_COLUMNS.index("n")] for x in data.decode().splitlines()[1:]]
    assert crops("b.sqlite", T0 + 3) == ["2"]
    assert crops("c.sqlite", T0 + 5000) == ["1", "2"]          # marked after the cut: a past export repeats
    assert export_paper(backup(live, tmp_path / "d.sqlite"), rel, CUT, KEY, live)[0] == excl
