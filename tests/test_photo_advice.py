"""One photo (Steve, 2026-11-29): an answer from one photo asks for more photos at the top
unless a species is at 90% or more, a habitat-only answer always asks, the firm species
answer from one photo needs 90%, and chances can be scaled by photo count once a
comparison has fitted it. Synthetic models only."""

import numpy as np
import pytest
from test_models_and_scoreboard import Const, seed_two_species

from mycomap_vision import apiv1, evaluate, photoadvice, settled, thinref
from mycomap_vision.embed import embed_photos, photos_to_embed


def ranks(species_conf):
    return {"species": [{"name": "A x", "confidence": species_conf}], "genus": [], "family": []}


def test_one_photo_asks_for_more_unless_a_species_is_at_90_or_more():
    assert photoadvice.photo_request(1, ranks(0.85))["why"] == "one_photo"
    assert photoadvice.photo_request(1, ranks(0.89))["why"] == "one_photo"
    assert photoadvice.photo_request(1, ranks(0.90)) is None
    assert photoadvice.photo_request(1, {"species": [], "genus": [], "family": []})["why"] == "one_photo"
    assert photoadvice.photo_request(2, ranks(0.40)) is None, "two photos: no request"
    assert "One photo isn't enough to be sure" in photoadvice.photo_request(1, ranks(0.5))["text"]


def test_habitat_photos_alone_always_ask_however_many_and_however_sure():
    got = photoadvice.photo_request(2, ranks(0.95), ["habitat", "habitat"])
    assert got["why"] == "habitat_only"
    assert photoadvice.photo_request(2, ranks(0.95), ["habitat", "specimen"]) is None
    assert photoadvice.photo_request(1, ranks(0.95), ["habitat"])["why"] == "habitat_only"


def test_the_request_replaces_the_one_photo_hint_and_keeps_the_others():
    hints = ["Add more photos: the cap from above...", "The genus looks settled, but ..."]
    req = photoadvice.photo_request(1, ranks(0.5))
    assert photoadvice.without_repeat(hints, req) == ["The genus looks settled, but ..."]
    assert photoadvice.without_repeat(hints, None) == hints


def test_from_one_photo_a_species_is_the_answer_only_at_90():
    assert not settled.settled("species", 0.85, 0.04, photos=1)
    assert settled.settled("species", 0.90, 0.30, photos=1), "90% from one photo stands outright"
    assert settled.settled("species", 0.85, 0.04, photos=2)
    assert settled.settled("species", 0.85, 0.04), "photos not known: as before"
    assert settled.settled("genus", 0.86, None, photos=1), "genus and family as before"
    result = {"ranks": {"species": [{"name": "A x", "confidence": 0.85}, {"name": "B y", "confidence": 0.04}],
                        "genus": [{"name": "A", "confidence": 0.86}], "family": []},
              "gate": {"verdict": "fungus"}, "photos": 1}
    assert apiv1.mark_confident(result)["answer"]["rank"] == "genus"


def test_a_fitted_photo_factor_lowers_that_bands_chances_and_never_raises():
    conf, refs = np.array([0.8, 0.6]), np.array([50, 50])
    assert thinref.adjust(conf, refs, None, 0.5).tolist() == [0.4, 0.3]
    assert thinref.adjust(conf, refs, None, 1.0).tolist() == [0.8, 0.6]
    cal = {"photos": {"species": thinref.fit_photos([(1, 0.8, True)] * 15 + [(1, 0.8, False)] * 15
                                                    + [(3, 0.7, True)] * 30)}}
    assert thinref.photo_factor(cal, 1) == round(0.5 / 0.8, 4)
    assert thinref.photo_factor(cal, 3) == 1.0
    assert thinref.photo_factor(cal, 2) is None, "too few: no factor"
    assert thinref.photo_factor(None, 1) is None and thinref.photo_factor(cal, None) is None


def identifier(conn, tmp_path):
    from mycomap_vision.identify import Identifier, map_embeddings
    store = seed_two_species(conn, tmp_path)
    todo = photos_to_embed(conn, "m1", "large", store.location, "local")
    embed_photos(conn, store, Const("m1"), todo, tmp_path / "emb" / "m1", log=lambda s: None)
    conn.commit()
    root = tmp_path / "emb" / "m1"
    ident = Identifier(conn, "m1", "nearest+mean", embeddings_root=root, photo_info=False)
    _, vecs = map_embeddings(conn, "m1", root)
    return ident, (lambda rows: np.asarray(vecs[rows], dtype=np.float32))


def test_a_one_photo_answer_carries_the_request_and_its_photo_factor_in_the_real_answer(conn, tmp_path, monkeypatch):
    ident, vecs = identifier(conn, tmp_path)
    one = ident.identify_vectors(vecs([3]))
    several = ident.identify_vectors(vecs([3, 4, 5]))
    top = one["ranks"]["species"][0]["confidence"]
    assert (one["photo_request"] is None) == (top >= 0.90)
    assert several["photo_request"] is None
    if one["photo_request"]:
        assert not any(h.startswith("Add more photos:") for h in one["hints"]), "said once, at the top"
    monkeypatch.setattr(thinref, "photo_factor", lambda cal, n, rank="species": 0.5 if n == 1 else None)
    halved = ident.identify_vectors(vecs([3]))["ranks"]["species"][0]["confidence"]
    assert halved == pytest.approx(round(top * 0.5, 4), abs=1e-4)
    assert ident.identify_vectors(vecs([3, 4, 5]))["ranks"]["species"][0]["confidence"] == \
        several["ranks"]["species"][0]["confidence"], "only the one-photo band moves"


def test_the_comparison_fits_photo_count_bands_beside_the_reference_bands(conn, tmp_path):
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    todo = photos_to_embed(conn, "m1", "large", store.location, "local")
    embed_photos(conn, store, Const("m1"), todo, root / "m1", log=lambda s: None)
    evaluate.compare(conn, ["m1"], ["nearest"], test_days=28, embeddings_root=root, log=lambda s: None)
    cal = evaluate.latest_calibration(conn, "m1", "nearest")
    assert set(cal["photos"]["species"]["bands"]) == {"1", "2", "3", "4+"}
