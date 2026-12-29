"""The freeze spec (paper PLAN §8): the sealed test is scored only by the predictor the
config freezes, part by part by hash; val and draft runs report what differs and go on."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_paper_score import config, git, run, world  # noqa: E402,F401
from test_models_and_scoreboard import Const  # noqa: E402

from mycomap_vision import config as cfgmod  # noqa: E402
from mycomap_vision import embed, models, paper_freeze, paper_score  # noqa: E402


def test_vectors_hash_covers_ids_and_rows_and_counts_the_missing():
    ids = np.array([3, 1, 2])
    vecs = np.eye(3, dtype=np.float16)
    a = paper_freeze.vectors_sha(ids, vecs, [1, 2, 3, 9])
    assert (a["photos"], a["missing"]) == (3, 1)
    assert paper_freeze.vectors_sha(ids[::-1], vecs[::-1], [1, 2, 3, 9]) == a   # order-free
    moved = vecs.copy()
    moved[0, 1] = 0.5
    assert paper_freeze.vectors_sha(ids, moved, [1, 2, 3])["sha256"] != a["sha256"]
    assert paper_freeze.vectors_sha(ids, vecs, [1, 2])["sha256"] != a["sha256"]


def test_model_files_hash_the_models_own_files_and_its_base_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "ft-a.json").write_text(json.dumps({"base_spec": "open_clip:hf-hub:x/y"}))
    (tmp_path / "ft-a.pt").write_bytes(b"w")
    (tmp_path / "ft-a.heads.npz").write_bytes(b"h")
    (tmp_path / "ft-ab.pt").write_bytes(b"other model")          # never mixed in
    base = tmp_path / "hub" / "open_clip_model.safetensors"
    base.parent.mkdir()
    base.write_bytes(b"base")
    monkeypatch.setattr(models, "open_clip_weights_file",
                        lambda name: str(base) if name == "hf-hub:x/y" else None)
    got = paper_freeze.model_files("ft-a", tmp_path)
    assert set(got) == {"ft-a.json", "ft-a.pt", "ft-a.heads.npz",
                        "base:open_clip_model.safetensors"}
    assert got["ft-a.pt"] == paper_freeze.sha256_file(tmp_path / "ft-a.pt")


def test_check_names_every_part_that_differs_or_is_left_out():
    now = {"release": {"release_hash": "a"}, "vectors": {"m1": {"sha256": "v"}},
           "code_commit": "c"}
    assert paper_freeze.check(json.loads(json.dumps(now)), now) == []
    assert paper_freeze.check(None, now) == ["no freeze block in the config"]
    moved = {**now, "vectors": {"m1": {"sha256": "w"}}}
    assert paper_freeze.check(moved, now) == ["vectors.m1.sha256: frozen w, now v"]
    short = {k: v for k, v in now.items() if k != "release"}
    assert paper_freeze.check(short, now) == ["release: not in the freeze block"]
    extra = {**now, "gate": {"fingerprint": "f"}}
    assert paper_freeze.check(extra, now) == [
        "gate: frozen but not part of this config's predictor"]
    assert paper_freeze.check({**now, "_note": "x"}, now) == []


def test_a_val_run_reports_the_predictor_and_what_differs_and_goes_on(world, tmp_path):
    rep = run(world, tmp_path, "val", config(tmp_path, ["5", "6"]))
    pred = rep["freeze"]["predictor"]
    assert pred["release"]["release_hash"] == rep["dataset_release"]["release_hash"]
    assert pred["vectors"]["m1"]["photos"] > 0 and pred["vectors"]["m1"]["missing"] == 0
    assert rep["freeze"]["differences"] == ["no freeze block in the config"]
    assert rep["finds"]["scored"] == 2


def sealed_world(world, tmp_path, monkeypatch, freeze):
    """The test release made sealed, a research repo tagged with `config(..., freeze=)`,
    and the running code = the frozen commit; returns (cfg, body, repo)."""
    world["test"].manifest["draft"] = False
    monkeypatch.setattr(world["test"], "id", "v1-test")       # a sealed release has its plan's id
    cfg = config(tmp_path, ["7", "8"], code_commit="abcdef1234567",
                 **({"freeze": freeze} if freeze is not None else {}))
    body = json.dumps(cfg).encode()
    repo = tmp_path / "research"
    (repo / "paper").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.org")
    git(repo, "config", "user.name", "t")
    (repo / "paper" / "analysis-v1.json").write_bytes(body)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "plan")
    git(repo, "tag", paper_score.TAG)
    monkeypatch.setattr(cfgmod, "code_version", lambda: "abcdef1234567")
    # the frozen model the sealed run embeds the test photos with (fresh, PLAN §8)
    monkeypatch.setattr(models, "load_backbone", lambda spec: Const(spec))
    return cfg, body, repo


def frozen_spec(world, cfg):
    return paper_freeze.compute(cfg, world["base"], world["conn"], paper_score.resolve)


def test_the_sealed_test_is_scored_by_the_frozen_predictor(world, tmp_path, monkeypatch):
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    rep = paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                          tmp_path / "out", research_dir=repo, log=lambda s: None)
    assert rep["guard"]["sealed"] and rep["freeze"]["differences"] == []
    assert rep["freeze"]["predictor"]["vectors"]["m1"] == spec["vectors"]["m1"]


def test_the_sealed_test_refuses_a_predictor_that_is_not_the_frozen_one(world, tmp_path,
                                                                        monkeypatch):
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    spec["vectors"]["m1"]["sha256"] = "0" * 64              # the index was re-embedded since
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    with pytest.raises(paper_score.FrozenError, match="vectors.m1.sha256"):
        paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                        tmp_path / "out", research_dir=repo, log=lambda s: None)
    assert not (tmp_path / "out").exists()


def test_the_sealed_test_refuses_a_config_without_a_freeze_block(world, tmp_path, monkeypatch):
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, None)
    with pytest.raises(paper_score.FrozenError, match="no freeze block"):
        paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                        tmp_path / "out", research_dir=repo, log=lambda s: None)


def test_a_changed_vector_after_the_freeze_is_seen(world, tmp_path):
    cfg = config(tmp_path, ["5", "6"])
    before = frozen_spec(world, cfg)
    ids, vecs = embed.load_embeddings(world["conn"], "m1")
    vecs = vecs.copy()
    vecs[0] = -vecs[0]
    after = paper_freeze.compute(cfg, world["base"], world["conn"], paper_score.resolve,
                                 load_vectors=lambda b: (ids, vecs))
    assert paper_freeze.check(before, after) == [
        f"vectors.m1.sha256: frozen {before['vectors']['m1']['sha256'][:16]}, "
        f"now {after['vectors']['m1']['sha256'][:16]}"]



def test_a_sealed_run_takes_a_test_output_filled_after_the_tag_and_records_its_sha256(
        world, tmp_path, monkeypatch):
    """PLAN §8: the E14 file is made at scoring, after the tag. The tagged config holds a
    TBD placeholder named in post_freeze; the sealed run scores the filled config and the
    report records the file's own sha256."""
    filled = config(tmp_path, ["7", "8"], code_commit="abcdef1234567")
    inat = next(c for c in filled["comparators"] if c["id"] == "inat-vision")
    filled["post_freeze"] = [{"path": "comparators/inat-vision/file",
                              "rule": "E14: iNat computer vision on v1-test at scoring",
                              "kind": "test_output"}]
    filled["freeze"] = frozen_spec(world, filled)
    tagged = json.loads(json.dumps(filled))
    next(c for c in tagged["comparators"] if c["id"] == "inat-vision")["file"] = "TBD: e14"
    tagged_body = json.dumps(tagged).encode()
    _, _, repo = sealed_world(world, tmp_path, monkeypatch, None)
    (repo / "paper" / "analysis-v1.json").write_bytes(tagged_body)
    git(repo, "commit", "-q", "-am", "the plan with post_freeze")
    git(repo, "tag", "-f", paper_score.TAG)
    body = json.dumps(filled).encode()
    rep = paper_score.run(world["conn"], world["base"], world["test"], filled, body,
                          tmp_path / "out", research_dir=repo, log=lambda s: None)
    g = rep["guard"]
    assert g["sealed"] and rep["freeze"]["differences"] == []
    assert g["tagged_config_sha256"] == paper_score.sha256_bytes(tagged_body)
    (pf,) = g["post_freeze"]
    assert pf["filled"] and pf["file_sha256"] == paper_freeze.sha256_file(
        paper_score.resolve(inat["file"]))
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Filled after the tag (post_freeze): 1 of 1" in md


def test_a_calibration_left_for_after_the_tag_is_not_frozen_so_filling_it_adds_a_part(
        world, tmp_path):
    cfg = config(tmp_path, ["7", "8"])
    vis = next(c for c in cfg["comparators"] if c["kind"] == "vision")
    vis["calibration"] = "TBD: refit on val"
    assert vis["id"] not in (frozen_spec(world, cfg).get("calibration") or {})
    vis["calibration"] = {"species": {"temperature": 0.05}}
    assert frozen_spec(world, cfg)["calibration"][vis["id"]] == vis["calibration"]



def plant_stale_vectors(conn, data_dir, backbone, photo_ids, with_vector):
    """Overwrite the stored vectors of `photo_ids` with `with_vector`, as a copy of the site's
    nightly layer made under the same backbone name by other weights could."""
    for pid in photo_ids:
        shard, row = conn.execute("select shard, row from embeddings where backbone = ? and "
                                  "photo_id = ?", (backbone, pid)).fetchone()
        f = Path(data_dir) / "embeddings" / backbone / f"shard-{shard:05d}.npy"
        v = np.load(f)
        v[row] = with_vector
        np.save(f, v)


def test_the_sealed_test_embeds_its_photos_fresh_and_never_reads_a_stored_vector(
        world, tmp_path, monkeypatch):
    """PLAN §8: a stored vector of a sealed-test photo (here planted pointing at the other
    species) is never read; the run embeds the photos with the frozen model and records their
    vectors_sha, and the answers are the fresh vectors' ones."""
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    test_photos = [int(r[0]) for r in world["test"].db.execute(
        "select manifest_photo_id from photos where included = 1")]
    ids, vecs = embed.load_embeddings(world["conn"], "m1")
    want = paper_freeze.vectors_sha(ids, vecs, test_photos)      # the vectors as they should be
    plant_stale_vectors(world["conn"], cfgmod.DATA_DIR, "m1", test_photos,
                        -np.asarray(vecs[0], dtype=np.float16))
    stale = paper_freeze.vectors_sha(*embed.load_embeddings(world["conn"], "m1"), test_photos)
    assert stale["sha256"] != want["sha256"]
    logged = []
    rep = paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                          tmp_path / "out", research_dir=repo, log=logged.append)
    tv = rep["freeze"]["test_vectors"]["m1"]
    assert tv["sha256"] == want["sha256"] and tv["photos"] == len(test_photos)
    assert tv["stored_vectors_not_read"] == len(test_photos)
    assert any("stored vectors of sealed-test photos not read" in m for m in logged)
    t = rep["standard"]["comparators"]["vision-photos"]["primary"]["all"]
    assert t["table"]["species strict"]["top1"]["rate"] == 1.0
    # the manifest still holds only the planted rows: the fresh vectors were never written
    after = paper_freeze.vectors_sha(*embed.load_embeddings(world["conn"], "m1"), test_photos)
    assert after["sha256"] == stale["sha256"]
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "embedded fresh by the frozen model" in md


def test_a_sealed_test_photo_with_no_local_copy_is_refused(world, tmp_path, monkeypatch):
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    pid = int(world["test"].db.execute(
        "select manifest_photo_id from photos where included = 1").fetchone()[0])
    world["conn"].execute("delete from photo_copies where photo_id = ?", (pid,))
    with pytest.raises(paper_score.FrozenError, match="no large copy"):
        paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                        tmp_path / "out", research_dir=repo, log=lambda s: None)


def test_the_sealed_test_refuses_a_comparator_not_yet_filled(world, tmp_path, monkeypatch):
    from test_paper_score import _with_followup
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    cfg = _with_followup(cfg)
    body = json.dumps(cfg).encode()
    (repo / "paper" / "analysis-v1.json").write_bytes(body)
    git(repo, "commit", "-qam", "with the followup family")
    git(repo, "tag", "-f", paper_score.TAG)
    with pytest.raises(paper_score.FrozenError, match="bioclip25-recipe .backbone, calibration"):
        paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                        tmp_path / "out", research_dir=repo, log=lambda s: None)


def _replace_photo(world, record_key, body):
    """Overwrite the kept copy of the test release photo of `record_key` with `body`."""
    from mycomap_vision.storage import open_store
    pid = int(world["test"].db.execute(
        "select manifest_photo_id from photos where record_key = ?", (record_key,)).fetchone()[0])
    store, path = world["conn"].execute(
        "select store, path from photo_copies where photo_id = ? and size = 'large'",
        (pid,)).fetchone()
    open_store(store, cfgmod.DATA_DIR).put(path, body)


def _gif() -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, "GIF")
    return buf.getvalue()


def _sealed_with_inat_right(world, tmp_path, monkeypatch):
    from test_paper_score import e14
    spec = frozen_spec(world, config(tmp_path, ["7", "8"], code_commit="abcdef1234567"))
    cfg, body, repo = sealed_world(world, tmp_path, monkeypatch, spec)
    cfg["comparators"][2]["file"] = e14(tmp_path / "e14-right.jsonl", ["7", "8"], True)
    body = json.dumps(cfg).encode()
    (repo / "paper" / "analysis-v1.json").write_bytes(body)
    git(repo, "commit", "-qam", "iNat answers both")
    git(repo, "tag", "-f", paper_score.TAG)
    return cfg, body, repo


def test_a_find_whose_photos_are_all_gifs_is_a_counted_miss_for_every_vision_comparator(
        world, tmp_path, monkeypatch):
    # Vision 8031df2: embed.decode opens only the allowed photo formats; a GIF is not
    # decodable for any model. The sealed run counts it, and the find with no decodable
    # photo stays in every table and paired test as a Vision miss.
    cfg, body, repo = _sealed_with_inat_right(world, tmp_path, monkeypatch)
    _replace_photo(world, "8", _gif())
    rep = paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                          tmp_path / "out", research_dir=repo, log=lambda s: None)
    nd = rep["freeze"]["not_decodable"]
    assert nd == {"photos": 1, "finds_with_no_decodable_photo": 1}
    assert rep["freeze"]["test_vectors"]["m1"]["photos_not_decodable"] == 1
    for cid in ("vision-photos", "vision-mean"):
        t = rep["standard"]["comparators"][cid]["primary"]["all"]["table"]["species strict"]
        assert (t["top1"]["n"], t["top1"]["rate"]) == (2, 0.5), cid       # 8: a miss
    h1a = rep["hypotheses"]["A"]["H1a"]           # vision-photos vs inat-vision, which answers 8
    assert (h1a["n"], h1a["only_a"], h1a["only_b"]) == (2, 0, 1)
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "finds with no decodable photo, scored as misses" in md


def test_a_photo_that_cannot_be_read_for_another_reason_still_refuses_the_sealed_run(
        world, tmp_path, monkeypatch):
    cfg, body, repo = _sealed_with_inat_right(world, tmp_path, monkeypatch)
    from test_dataset_release import jpeg
    _replace_photo(world, "8", jpeg(5)[:400])                 # a truncated JPEG
    with pytest.raises(paper_score.FrozenError, match="could not be embedded"):
        paper_score.run(world["conn"], world["base"], world["test"], cfg, body,
                        tmp_path / "out", research_dir=repo, log=lambda s: None)
