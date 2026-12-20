"""A species' chance as far as its references carry it (thinref.py; Steve, 2026-11-29):
a single-reference species never reads above 0.49 (since 2026-12-20 it is the answer only
when it leads the next species by 30 points, settled.py); each
reference band's chances are scaled by a factor fitted on held-out records; and the
comparison that fits the temperatures fits those factors too. Synthetic models only."""

import numpy as np
import pytest
from test_models_and_scoreboard import Const, seed_two_species

from mycomap_vision import apiv1, evaluate, thinref
from mycomap_vision.embed import embed_photos, photos_to_embed


# --- the rule ------------------------------------------------------------------------------

def test_a_single_reference_species_never_reads_above_049_and_others_are_untouched():
    conf = np.array([0.96, 0.85, 0.60, 0.30])
    refs = np.array([1, 0, 40, 1])
    out = thinref.adjust(conf, refs)
    assert out.tolist() == [0.49, 0.49, 0.60, 0.30]
    assert conf.tolist() == [0.96, 0.85, 0.60, 0.30], "a new array; the input is unchanged"
    assert thinref.SINGLE_CAP == 0.49


def test_each_band_is_scaled_by_its_fitted_factor_and_the_cap_still_holds():
    conf = np.array([0.9, 0.8, 0.8, 0.8, 0.8])
    refs = np.array([1, 3, 10, 50, 500])
    out = thinref.adjust(conf, refs, {"1": 0.4, "2-4": 0.5, "5-19": 0.75, "20-99": 1.0})
    assert np.allclose(out, [0.36, 0.4, 0.6, 0.8, 0.8])
    capped = thinref.adjust(np.array([0.99]), np.array([1]), {"1": 0.9})
    assert capped.tolist() == [0.49], "the cap holds after the factor"


def test_the_factors_are_the_bands_right_share_over_their_mean_chance_never_above_one():
    rows = ([(1, 0.9, False)] * 20 + [(1, 0.9, True)] * 10             # 30: right 1/3 at 0.9
            + [(10, 0.7, True)] * 21 + [(10, 0.7, False)] * 9         # 30: right 0.7 at 0.7
            + [(50, 0.6, True)] * 30                                  # 30: right 1.0 at 0.6
            + [(3, 0.8, True)] * 5)                                   # 5: too few
    fit = thinref.fit_depth(rows)["bands"]
    assert fit["1"]["factor"] == round((10 / 30) / 0.9, 4)
    assert fit["5-19"]["factor"] == 1.0
    assert fit["20-99"]["factor"] == 1.0, "never above 1: a band is never raised"
    assert fit["2-4"] == {"n": 5, "mean_confidence": 0.8, "right": 5, "factor": None}
    assert fit["100+"]["n"] == 0 and fit["100+"]["factor"] is None
    assert thinref.factors({"depth": {"species": thinref.fit_depth(rows)}}) == {
        "1": fit["1"]["factor"], "5-19": 1.0, "20-99": 1.0}
    assert thinref.factors(None) == {} and thinref.factors({"temperatures": {}}) == {}


@pytest.mark.parametrize("refs,label", [(0, "1"), (1, "1"), (2, "2-4"), (4, "2-4"), (5, "5-19"),
                                        (19, "5-19"), (20, "20-99"), (100, "100+")])
def test_bands(refs, label):
    assert thinref.band(refs) == label


# --- in a real answer ----------------------------------------------------------------------

def identifier(conn, tmp_path):
    from mycomap_vision.identify import Identifier, map_embeddings
    store = seed_two_species(conn, tmp_path)
    todo = photos_to_embed(conn, "m1", "large", store.location, "local")
    embed_photos(conn, store, Const("m1"), todo, tmp_path / "emb" / "m1", log=lambda s: None)
    conn.commit()
    root = tmp_path / "emb" / "m1"
    ident = Identifier(conn, "m1", "nearest+mean", embeddings_root=root, photo_info=False)
    _, vecs = map_embeddings(conn, "m1", root)
    return ident, np.asarray(vecs[[3, 4, 5]], dtype=np.float32)          # B y's photos


def test_a_species_with_one_reference_is_capped_and_is_the_headline_only_with_a_30_point_lead(conn, tmp_path):
    # Steve, 2026-12-20 ("Yes, name it"): Entoloma sp. 'IA01', capped at 49% on one reference
    # with the next species at 2%, is the answer. The cap stays; the lead rule decides.
    ident, query = identifier(conn, tmp_path)
    before = ident.identify_vectors(query)["ranks"]["species"][0]
    assert before["name"] == "B y" and before["confidence"] > 0.49, before
    ident.rank_counts["species"]["B y"] = 1                    # as if B y had one record
    ident._species_refs = None
    after = ident.identify_vectors(query)
    top = after["ranks"]["species"][0]
    assert top["name"] == "B y" and top["confidence"] == 0.49 and top["reference_records"] == 1
    marked = apiv1.mark_confident({**after, "gate": {"verdict": "fungus"}})
    assert marked["answer"] == {"rank": "species", "name": "B y", "confidence": 0.49}, \
        "capped at 0.49 with no other species close: the answer"
    close = {**after, "gate": {"verdict": "fungus"},
             "ranks": {**after["ranks"], "species": [dict(top), {"name": "C z", "confidence": 0.2}]}}
    assert (apiv1.mark_confident(close)["answer"] or {}).get("rank") != "species", "29 points: not"


def test_a_fitted_band_factor_scales_the_species_chances_in_the_answer(conn, tmp_path, monkeypatch):
    ident, query = identifier(conn, tmp_path)
    plain = ident.identify_vectors(query)["ranks"]["species"][0]["confidence"]
    # The calibration's fitted factors (thinref.factors reads them; the comparison test
    # below shows them fitted and served): B y has 4 records, band 2-4.
    monkeypatch.setattr(thinref, "factors", lambda calibration, rank="species": {"2-4": 0.5})
    scaled = ident.identify_vectors(query)["ranks"]["species"][0]["confidence"]
    assert scaled == pytest.approx(round(plain * 0.5, 4), abs=1e-4)
    genus = ident.identify_vectors(query)["ranks"]["genus"][0]["confidence"]
    assert genus > 0.5, "genus and family are untouched"


def test_the_comparison_that_fits_the_temperatures_fits_the_band_factors_and_serves_them(conn, tmp_path):
    store = seed_two_species(conn, tmp_path)
    root = tmp_path / "emb"
    todo = photos_to_embed(conn, "m1", "large", store.location, "local")
    embed_photos(conn, store, Const("m1"), todo, root / "m1", log=lambda s: None)
    result = evaluate.compare(conn, ["m1"], ["nearest"], test_days=28, embeddings_root=root,
                              log=lambda s: None)
    cal = evaluate.latest_calibration(conn, "m1", "nearest")
    assert result["comparison_id"] == cal["comparison_id"]
    bands = cal["depth"]["species"]["bands"]
    assert set(bands) == {"1", "2-4", "5-19", "20-99", "100+"}
    assert sum(b["n"] for b in bands.values()) >= 1
    assert all(b["factor"] is None for b in bands.values()), "too few records to fit a factor"
