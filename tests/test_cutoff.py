"""The v2 test's cut-off (cutoff.S2, 15 Jan 2027 00:00 UTC; Stephen, 29 Dec 2026): a find
first validated at or after it is never trained on and never on a Human Feedback queue, and
neither is one whose dates can't place it before it."""

import pytest
from test_dataset_release import add_photo, add_record, build, reasons, world  # noqa: F401
from test_feedback_seal import add_records, photo_item_of, queued
from test_trainer_release import cut, embed  # noqa: F401

from mycomap_vision import aws, daily_scores, finetune, cutoff
from mycomap_vision import dataset_release as dr
from mycomap_vision import feedback as fb

EVE = "2027-01-14T23:59:59Z"
CUT = "2027-01-15T00:00:00Z"


def test_the_cut_off_is_the_one_the_daily_scores_stop_at():
    assert cutoff.S2 == daily_scores.S2_STOP == "2027-01-15T00:00:00+00:00"


@pytest.mark.parametrize("moment, day, seen, want", [
    (EVE, "2027-01-14", None, "before"),
    (CUT, "2027-01-15", None, "after"),
    ("2027-01-14T19:00:00-05:00", "2027-01-14", None, "after"),   # 7 PM Eastern is the cut-off
    ("2026-12-01T00:00:00Z", "2027-02-01", None, "before"),       # the first moment decides
    ("not a time", "2026-12-01", None, "undated"),                # never guessed around
    (None, "2027-01-13", None, "before"),
    (None, "2027-01-14", None, "unsure"),                         # a day has no time zone here
    (None, "2027-01-15", None, "unsure"),
    (None, "2027-01-16", None, "after"),
    (None, None, "2027-01-14T08:00:00+00:00", "before"),
    (None, None, "2027-01-15T08:00:00+00:00", "unsure"),
    (None, None, None, "undated"),
])
def test_which_side_a_record_is_on(moment, day, seen, want):
    assert cutoff.side(moment, day, seen) == want


def dated(conn, key, moment, day, seen=None):
    conn.execute("update records set first_green_at = ?, validated_on = ?, first_seen_at = ? "
                 "where observation_id = ?", (moment, day, seen, key))
    conn.commit()


def add_dated(world, key, moment, day):  # noqa: F811
    conn, store = world["conn"], world["store"]
    add_record(conn, key, "Russula emetica")
    add_photo(conn, store, key, int(key) * 10)
    dated(conn, key, moment, day)


def test_a_release_leaves_out_every_find_not_validated_before_the_cut_off(world):  # noqa: F811
    add_dated(world, "501", EVE, "2027-01-14")
    add_dated(world, "502", CUT, "2027-01-15")
    add_dated(world, "503", None, "2027-01-20")
    add_dated(world, "504", None, "2027-01-14")
    add_dated(world, "505", None, None)
    m = build(world)
    got = reasons(world, m["id"])
    assert [got[k][0] for k in ("501", "502", "503", "504", "505")] == [
        "ok", "after_cutoff", "after_cutoff", "cutoff_unsure", "cutoff_unsure"]
    assert m["train_cutoff"] == {"first_validated_before": cutoff.S2, "after_cutoff": 2,
                                 "cutoff_unsure": 2}
    rel = dr.load_release(m["id"], root=world["root"], allow_draft=True)
    assert {"502", "503", "504", "505"}.isdisjoint(
        r["record_key"] for split in ("train", "val") for r in rel.records(split))


def test_a_launch_refuses_a_release_that_holds_a_find_after_the_cut_off(cut):  # noqa: F811
    conn, _, _, rel, _ = cut
    assert aws.check_release_photos(conn, rel, "s3://bkt/", "large") == 8
    dated(conn, "100", CUT, "2027-01-15")
    with pytest.raises(ValueError, match="1 records of release .* cut-off"):
        aws.check_release_photos(conn, rel, "s3://bkt/", "large")


def test_the_trainer_itself_refuses_a_find_after_the_cut_off(cut, tmp_path):  # noqa: F811
    conn, _, store, rel, _ = cut
    embed(conn, store, tmp_path / "emb")
    dated(conn, "100", CUT, "2027-01-15")
    with pytest.raises(ValueError, match="cut-off: never trained on"):
        finetune.build_trainset(conn, "base", store.location, "large", 28, tmp_path / "emb",
                                release=rel)


@pytest.mark.parametrize("queue", fb.POST_SEAL_QUEUES)
@pytest.mark.parametrize("seal", ["off", "2027-06-01T00:00:00+00:00"])
def test_the_photo_queues_stop_at_the_cut_off_whatever_the_setting(tmp_path, conn, monkeypatch,
                                                                    queue, seal):
    monkeypatch.setenv("MV_PROSPECTIVE_SEAL", seal)
    add_records(conn, dict.fromkeys(("1", "2", "3", "4"), None))
    dated(conn, "1", EVE, "2027-01-14")
    dated(conn, "2", CUT, "2027-01-15")
    dated(conn, "3", None, "2027-01-14")
    s = fb.Store(tmp_path / "f.sqlite", gate=fb.SealGate.from_manifest(conn))
    out = s.seed([photo_item_of(k, queue) for k in ("1", "2", "3", "4", "99")], "t")
    assert queued(s) == {"inat:1"}
    assert (out["refused_sealed"], out["refused_unknown"]) == (1, 3)


def test_a_queued_photo_is_judged_again_so_a_later_date_closes_it(conn, monkeypatch):
    monkeypatch.setenv("MV_PROSPECTIVE_SEAL", "off")
    add_records(conn, {"1": "2026-12-01"})
    gate = fb.SealGate.from_manifest(conn)
    assert gate.judge("1", "photo_view") == "ok"
    dated(conn, "1", CUT, "2027-01-15")
    assert gate.judge("1", "photo_view") == "sealed"
