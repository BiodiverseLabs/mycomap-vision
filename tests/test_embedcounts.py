"""The per-backbone count of reference vectors is kept between identifications and
recounted after any change to the manifest (embedcounts.py; speed test 2026-12-13: about
1 s a count on the box, three counts an identification)."""
import sqlite3

from test_api import app_with_model, post_photos

from mycomap_vision import api as api_mod
from mycomap_vision import embedcounts


def count_runs(conn: sqlite3.Connection) -> list:
    seen = []
    conn.set_trace_callback(lambda sql: seen.append(sql)
                            if "count(*) from embeddings group by" in sql else None)
    return seen


def manifest(path):
    db = sqlite3.connect(path)
    db.execute("create table embeddings (backbone text, photo_id int, shard int, row int, "
               "created_at text, primary key (backbone, photo_id))")
    db.executemany("insert into embeddings values (?, ?, 0, ?, '')",
                   [("m1", i, i) for i in range(5)] + [("m2", 9, 0)])
    db.commit()
    return db


def test_counts_are_not_recounted_while_nothing_changed(tmp_path):
    conn = manifest(tmp_path / "m.sqlite")
    runs = count_runs(conn)
    kept = embedcounts.EmbeddedCounts()
    for _ in range(5):
        assert kept.get(conn) == {"m1": 5, "m2": 1}
    assert len(runs) == 1


def test_a_nightly_write_through_another_connection_is_counted(tmp_path):
    conn = manifest(tmp_path / "m.sqlite")
    kept = embedcounts.EmbeddedCounts()
    assert kept.get(conn)["m1"] == 5
    night = sqlite3.connect(tmp_path / "m.sqlite")          # nightly.run_once's own connection
    night.executemany("insert into embeddings values ('m1', ?, 1, ?, '')",
                      [(100 + i, i) for i in range(3)])
    night.commit()
    assert kept.get(conn)["m1"] == 8


def test_an_uncommitted_write_elsewhere_is_not_counted_until_committed(tmp_path):
    conn = manifest(tmp_path / "m.sqlite")
    kept = embedcounts.EmbeddedCounts()
    kept.get(conn)
    night = sqlite3.connect(tmp_path / "m.sqlite", timeout=0)
    night.execute("insert into embeddings values ('m3', 1, 0, 0, '')")
    assert "m3" not in kept.get(conn)
    night.commit()
    assert kept.get(conn)["m3"] == 1


def test_a_removal_through_the_served_connection_is_counted(tmp_path):
    conn = manifest(tmp_path / "m.sqlite")
    kept = embedcounts.EmbeddedCounts()
    kept.get(conn)
    # Human Feedback's specimen crops drop vectors through the server's own connection.
    conn.execute("delete from embeddings where backbone = 'm2'")
    assert kept.get(conn) == {"m1": 5}
    conn.commit()
    assert kept.get(conn) == {"m1": 5}


def test_the_kept_counts_cannot_be_changed_by_a_caller(tmp_path):
    conn = manifest(tmp_path / "m.sqlite")
    kept = embedcounts.EmbeddedCounts()
    kept.get(conn)["m1"] = 0
    assert kept.get(conn)["m1"] == 5


def traced_app(monkeypatch, conn, tmp_path):
    runs = []
    real = api_mod.open_manifest

    def opened(path):
        served = real(path)
        runs.append(count_runs(served))
        return served
    monkeypatch.setattr(api_mod, "open_manifest", opened)
    client = app_with_model(conn, tmp_path)
    return client, runs[0]


def test_identifications_do_not_recount_the_reference_set(monkeypatch, conn, tmp_path):
    client, runs = traced_app(monkeypatch, conn, tmp_path)
    # The first one builds the index, whose own connection writes to the manifest as it
    # finishes: the next one counts again, once.
    for red in (247, 200):
        assert post_photos(client, [red], "m1/nearest").status_code == 200
    first = len(runs)
    assert first <= 2
    for red in (12, 14, 30):
        assert post_photos(client, [red], "m1/nearest").status_code == 200
    # No count for the next three identifications (before: three counts each).
    assert len(runs) == first


def embedded(client, backbone="m1"):
    return {b["backbone"]: b["embedded_photos"]
            for b in client.get("/api/models").json()["backbones"]}.get(backbone)


def test_new_vectors_show_after_the_night_commits_them(monkeypatch, conn, tmp_path):
    client, runs = traced_app(monkeypatch, conn, tmp_path)
    n = embedded(client)
    assert n and embedded(client) == n and len(runs) == 1
    night = sqlite3.connect(tmp_path / "manifest.sqlite")    # as nightly.run_once writes
    night.execute("insert into embeddings (backbone, photo_id, shard, row, created_at) "
                  "select 'm1', photo_id + 100000, shard, row, created_at from embeddings "
                  "where backbone = 'm1' limit 1")
    night.commit()
    assert embedded(client) == n + 1
    assert len(runs) == 2                                    # recounted once, after it
