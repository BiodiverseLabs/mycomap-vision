"""Tree identification (trees.py): what the photos support is all that is said."""

import json

import numpy as np
import pytest

from mycomap_vision import trees
from mycomap_vision.trees import THINGS, Others, TreeIdentifier

DIM = 64
TREES = [
    {"id": 1, "name": "Quercus rubra", "common": "Northern Red Oak", "genus": "Quercus",
     "group": "red oak group", "records": {"IN": 500}, "planted": {}},
    {"id": 2, "name": "Quercus velutina", "common": "Black Oak", "genus": "Quercus",
     "group": "red oak group", "records": {"IN": 400}, "planted": {}},
    {"id": 3, "name": "Quercus alba", "common": "White Oak", "genus": "Quercus",
     "group": "white oak group", "records": {"IN": 900}, "planted": {}},
    {"id": 4, "name": "Fagus grandifolia", "common": "American Beech", "genus": "Fagus",
     "group": None, "records": {"IN": 300}, "planted": {}},
    {"id": 5, "name": "Arbutus menziesii", "common": "Pacific Madrone", "genus": "Arbutus",
     "group": None, "records": {"CA": 900}, "planted": {"IN": 1}},
    {"id": 6, "name": "Ginkgo biloba", "common": "Ginkgo", "genus": "Ginkgo",
     "group": None, "records": {"IN": 20, "CA": 20}, "planted": {}},
]
OTHERS = [
    {"id": 90, "name": "Toxicodendron radicans", "common": "eastern poison ivy", "records": 900,
     "lineage": "Plantae Tracheophyta Magnoliopsida Sapindales Anacardiaceae",
     "kingdom": "Plantae", "family": "Anacardiaceae"},
    {"id": 91, "name": "Quercus berberidifolia", "common": "California scrub oak",
     "records": 900, "lineage": "Plantae Tracheophyta Magnoliopsida Fagales Fagaceae",
     "kingdom": "Plantae", "family": "Fagaceae"},
    {"id": 92, "name": "Trametes versicolor", "common": "turkey-tail", "records": 900,
     "lineage": "Fungi Basidiomycota Agaricomycetes Polyporales Polyporaceae",
     "kingdom": "Fungi", "family": "Polyporaceae"},
    {"id": 93, "name": "Trametes gibbosa", "common": None, "records": 900,
     "lineage": "Fungi Basidiomycota Agaricomycetes Polyporales Polyporaceae",
     "kingdom": "Fungi", "family": "Polyporaceae"},
    {"id": 94, "name": "Cerioporus squamosus", "common": "dryad's saddle", "records": 900,
     "lineage": "Fungi Basidiomycota Agaricomycetes Polyporales Polyporaceae",
     "kingdom": "Fungi", "family": "Polyporaceae"},
    {"id": 95, "name": "Fagus imaginaria", "common": "a bird named like a beech",
     "records": 900, "lineage": "Animalia Chordata Aves Passeriformes Imaginidae",
     "kingdom": "Animalia", "family": "Imaginidae"},
    {"id": 96, "name": "Cardinalis cardinalis", "common": "Northern Cardinal", "records": 900,
     "lineage": "Animalia Chordata Aves Passeriformes Cardinalidae",
     "kingdom": "Animalia", "family": "Cardinalidae"},
]


def axis(i, n=DIM):
    v = np.zeros(n, np.float32)
    v[i] = 1
    return v


def whole(vectors):
    """Others that keep every dimension, so a test's numbers are exact but for rounding."""
    return Others.pack(np.asarray(vectors, np.float32), DIM)


AT = {k: i for i, k in enumerate(("qr", "qv", "qa", "fg", "am", "gb", "ivy", "shrub",
                                  "turkeytail", "gibbosa", "saddle", "bird", "cardinal"))}


def identifier(scale=40.0, others=OTHERS):
    """Every name and every text of THINGS has an axis of its own."""
    n = len(TREES)
    return TreeIdentifier(
        [dict(t) for t in TREES], others, np.stack([axis(i) for i in range(n)]),
        whole([axis(n + i) for i in range(len(others))]),
        np.stack([axis(30 + i) for i in range(len(THINGS))]), scale,
        {"IN": "Indiana", "CA": "California"})


def photo(thing=0.0, **toward):
    """A photo's vector: how near it is to each name (AT) and to a thing."""
    v = thing * axis(30)
    for k, w in toward.items():
        v[AT[k]] = w
    return v


def test_a_clear_photo_names_the_species_with_its_chance():
    out = identifier().identify([photo(fg=1.0)])
    assert out["answer"] == {"rank": "species", "name": "Fagus grandifolia",
                             "common": "American Beech",
                             "chance": out["candidates"][0]["chance"]}
    assert out["answer"]["chance"] >= trees.SPECIES_AT
    assert [c["taxon_id"] for c in out["candidates"]][0] == 4
    assert len(out["candidates"]) == trees.TOP


def test_two_red_oaks_it_cannot_tell_apart_are_answered_as_the_group():
    out = identifier().identify([photo(qr=1.0, qv=0.99)])
    assert out["answer"]["rank"] == "group" and out["answer"]["common"] == "red oak group"
    assert {c["name"] for c in out["candidates"][:2]} == {"Quercus rubra", "Quercus velutina"}


def test_a_red_and_a_white_oak_it_cannot_tell_apart_are_answered_as_the_genus():
    out = identifier().identify([photo(qr=1.0, qa=1.0)])
    assert out["answer"]["rank"] == "genus" and out["answer"]["name"] == "Quercus"


def test_two_unrelated_trees_it_cannot_tell_apart_get_no_name_but_are_listed():
    out = identifier().identify([photo(fg=1.0, gb=1.0)])
    assert out["answer"]["rank"] is None and out["answer"]["why"] == "unsure"
    assert {c["name"] for c in out["candidates"][:2]} == {"Fagus grandifolia", "Ginkgo biloba"}


def test_what_is_no_tree_is_said_to_be_none_and_named():
    out = identifier().identify([photo(ivy=1.0)])
    answer = out["answer"]
    assert (answer["rank"], answer["why"]) == (None, "not_a_tree")
    seen = answer["looks_like"]
    assert (seen["kind"], seen["rank"], seen["name"], seen["common"], seen["taxon_id"]) == (
        "plant", "species", "Toxicodendron radicans", "eastern poison ivy", 90)
    assert seen["chance"] >= trees.SPECIES_AT


def test_the_closest_names_of_what_is_no_tree_are_not_trees():
    out = identifier().identify([photo(turkeytail=1.0)], "IN")
    assert out["candidates"][0]["name"] == "Trametes versicolor"
    assert "tree" not in {c["kind"] for c in out["candidates"]}
    assert {c["recorded_there"] for c in out["candidates"]} == {None}


@pytest.mark.parametrize("toward, rank, name", [
    ({"turkeytail": 1.0, "gibbosa": 1.0}, "genus", "Trametes"),
    ({"turkeytail": 1.0, "saddle": 1.0}, "family", "Polyporaceae"),
    ({"turkeytail": 1.0, "cardinal": 1.0}, None, None)])
def test_what_is_no_tree_is_named_only_as_far_as_the_photo_reaches(toward, rank, name):
    seen = identifier().identify([photo(**toward)])["answer"]["looks_like"]
    assert (seen["rank"], seen["name"]) == (rank, name)
    assert seen["kind"] in ("fungus", "animal")


def test_a_genus_name_shared_by_a_plant_and_an_animal_is_two_genera():
    """Morus is mulberries and gannets: a photo torn between two such names is of neither
    genus."""
    out = identifier().identify([photo(fg=0.93, bird=1.0)])
    assert "genus" not in (out["answer"]["rank"], out["answer"].get("looks_like", {}).get("rank"))


def test_an_oak_between_a_tree_and_a_shrub_is_still_an_oak():
    """The shrub oaks are not on the tree list; a photo that fits both is not "no tree"."""
    out = identifier().identify([photo(qr=1.0, shrub=1.06)])
    assert out["answer"]["rank"] == "genus" and out["answer"]["name"] == "Quercus"
    assert out["photos"][0]["shows"] == "tree"


def test_a_shrub_of_a_tree_s_genus_that_is_clear_is_no_tree():
    out = identifier().identify([photo(shrub=1.0)])
    assert out["answer"]["looks_like"]["name"] == "Quercus berberidifolia"


def test_bark_that_looks_as_much_like_a_fungus_is_bark():
    """Whoever asks is looking at a tree, and bark carries lichens and brackets."""
    out = identifier().identify([photo(fg=1.0, turkeytail=1.0)])
    assert out["answer"]["name"] == "Fagus grandifolia"


def test_the_closest_tree_is_still_told_when_it_could_be_one():
    """Bark under a lichen is answered with the lichen, and whoever asks may know better."""
    near = identifier().identify([photo(turkeytail=1.0, fg=0.7)])
    assert near["answer"]["why"] == "not_a_tree"
    assert near["closest_tree"]["name"] == "Fagus grandifolia"
    assert identifier().identify([photo(turkeytail=1.0)])["closest_tree"] is None


def test_a_rarely_recorded_lookalike_is_less_likely_than_a_common_one():
    rare = [{**o, "records": 50} if o["id"] == 93 else o for o in OTHERS]
    out = identifier(others=rare).identify([photo(turkeytail=1.0, gibbosa=1.0)])
    assert [c["name"] for c in out["candidates"][:2]] == ["Trametes versicolor",
                                                           "Trametes gibbosa"]
    assert out["candidates"][0]["chance"] > 1.5 * out["candidates"][1]["chance"]


def test_naming_a_state_does_not_turn_a_tree_into_something_else():
    """Place only takes off trees, so what is no tree is taken down with them."""
    ident, close = identifier(), photo(fg=1.0, ivy=0.96)
    without, with_state = (sum(c["chance"] for c in ident.identify([close], r)["candidates"])
                           for r in (None, "IN"))
    assert with_state >= without - 0.02


def test_a_photo_of_a_thing_names_nothing():
    out = identifier().identify([photo(thing=1.0, fg=0.9)])
    assert out["answer"]["why"] == "nothing_living" and out["candidates"] == []
    assert "looks_like" not in out["answer"]
    assert out["photos"] == [{"shows": "thing", "used": False}]


def test_a_photo_that_only_resembles_a_thing_a_little_still_counts():
    out = identifier().identify([photo(thing=0.5, fg=1.0)])
    assert out["answer"]["name"] == "Fagus grandifolia"


@pytest.mark.parametrize("extra", [{"thing": 1.0, "qr": 1.0}, {"turkeytail": 1.0}])
def test_a_photo_of_something_else_is_left_out_of_the_tree_s_answer(extra):
    alone = identifier().identify([photo(fg=1.0)])
    beside = identifier().identify([photo(fg=1.0), photo(**extra)])
    assert beside["answer"] == alone["answer"]
    assert [p["used"] for p in beside["photos"]] == [True, False]


def test_a_photo_of_a_plant_that_is_no_tree_is_weighed_with_the_tree_s():
    """A shrub's bark may pass for a tree's, and its leaf says what it is."""
    out = identifier().identify([photo(fg=0.5, ivy=0.45), photo(ivy=1.0)])
    assert [p["shows"] for p in out["photos"]] == ["tree", "plant"]
    assert out["answer"]["looks_like"]["name"] == "Toxicodendron radicans"


def test_photos_with_no_plant_are_answered_as_what_most_of_them_show():
    out = identifier().identify([photo(cardinal=1.0), photo(turkeytail=1.0),
                                 photo(turkeytail=1.0)])
    assert out["answer"]["looks_like"]["name"] == "Trametes versicolor"
    assert [p["used"] for p in out["photos"]] == [False, True, True]


def test_photos_of_one_tree_are_read_together():
    out = identifier().identify([photo(qr=1.0, qv=0.99), photo(qr=1.0)])
    assert out["answer"]["rank"] == "species" and out["answer"]["name"] == "Quercus rubra"


def test_each_photo_also_says_what_it_shows_by_itself():
    out = identifier().identify([photo(qa=1.0), photo(qa=0.9, fg=1.0), photo(ivy=1.0)])
    assert [p["best"]["name"] for p in out["photos"]] == [
        "Quercus alba", "Fagus grandifolia", "Toxicodendron radicans"]
    assert [p["best"]["kind"] for p in out["photos"]] == ["tree", "tree", "plant"]
    both = identifier().identify([photo(qa=1.0), photo(qa=0.95, fg=1.0)])
    assert both["answer"]["name"] == "Quercus alba"       # the photos together decide


def test_a_tree_not_recorded_in_the_state_is_marked_down_but_not_ruled_out():
    ident = identifier()
    tie = photo(fg=1.0, am=1.0)
    assert ident.identify([tie])["answer"]["rank"] is None
    assert ident.identify([tie], "IN")["answer"]["name"] == "Fagus grandifolia"
    assert ident.identify([tie], "CA")["answer"]["name"] == "Arbutus menziesii"
    planted = ident.identify([photo(am=1.0)], "IN")      # only one record there, yet clear
    assert planted["candidates"][0]["name"] == "Arbutus menziesii"
    assert planted["candidates"][0]["recorded_there"] is False


def test_of_two_lookalikes_the_commoner_one_there_is_likelier():
    ident = identifier()                                  # white oak 900 records, beech 300
    tie = photo(qa=1.0, fg=1.0)
    names = {c["name"]: c["chance"] for c in ident.identify([tie], "IN")["candidates"]}
    assert names["Quercus alba"] > names["Fagus grandifolia"] > names["Quercus alba"] / 3


def test_a_clear_photo_beats_the_commoner_tree():
    out = identifier().identify([photo(gb=1.0, qa=0.6)], "IN")      # ginkgo 20, white oak 900
    assert out["answer"]["name"] == "Ginkgo biloba"


def test_a_planted_record_counts_for_less_than_a_wild_one():
    wild, planted = trees.place(np.array([1000.0, 50, 0]), np.array([0.0, 0, 50]))[1:]
    assert 0 > wild > planted > -trees.PLACE_FLOOR


def test_a_tree_with_no_records_there_is_marked_down_only_so_far():
    assert trees.place(np.array([1e7, 0.0]), np.zeros(2))[1] == -trees.PLACE_FLOOR


def test_without_a_state_nothing_is_said_about_where_a_tree_grows():
    out = identifier().identify([photo(fg=1.0)])
    assert {c["recorded_there"] for c in out["candidates"]} == {None}


def test_an_unknown_state_is_refused():
    with pytest.raises(ValueError):
        identifier().identify([photo(fg=1.0)], "ZZ")


def write_list(root, listed):
    (root / trees.LIST_FILE).write_text(
        json.dumps({k: listed[k] for k in ("regions", "trees")}), encoding="utf-8")
    (root / trees.OTHERS_FILE).write_text("taxon_id\tname\tcommon\trecords\tlineage\n" + "".join(
        f"{o['id']}\t{o['name']}\t{o['common'] or ''}\t{o['records']}\t{o['lineage']}\n"
        for o in listed["others"]), encoding="utf-8")


@pytest.mark.parametrize("which", ["trees", "others"])
def test_a_list_edited_without_new_vectors_is_refused(tmp_path, which):
    listed = {"trees": TREES, "others": OTHERS, "regions": {"IN": "Indiana"}}
    write_list(tmp_path, listed)
    assert trees.read_list(tmp_path)["others"] == OTHERS
    packed = whole(np.eye(len(OTHERS), DIM))
    np.savez(tmp_path / trees.VECTOR_FILE, trees=np.eye(len(TREES), DIM), codes=packed.codes,
             step=packed.step, basis=packed.basis, mean=packed.mean,
             things=np.eye(len(THINGS), DIM), scale=100.0, names=trees.names_print(listed))
    assert len(TreeIdentifier.load(tmp_path).others) == len(OTHERS)
    write_list(tmp_path, {**listed, which: [{**listed[which][0], "common": "Something else"},
                                            *listed[which][1:]]})
    with pytest.raises(ValueError, match="mv trees build"):
        TreeIdentifier.load(tmp_path)


def test_the_packed_names_match_a_photo_as_the_whole_ones_do():
    """Real names lie near a few directions, as these do; what is dropped is the rest."""
    rng = np.random.default_rng(0)
    real = trees.unit(rng.normal(size=(400, 12)) @ rng.normal(size=(12, 200))
                      + 0.02 * rng.normal(size=(400, 200)))
    seen = trees.unit(real[:50] + 0.02 * rng.normal(size=(50, 200)))
    packed = Others.pack(real, 24)
    assert packed.codes.dtype == np.int8 and packed.codes.shape == (400, 24)
    assert np.abs(packed.match(seen) - seen @ real.T).max() < 0.03
    assert (packed.match(seen).argmax(axis=1) == np.arange(50)).mean() > 0.95


# --- the list that is served -----------------------------------------------------------------

@pytest.fixture(scope="module")
def served():
    return TreeIdentifier.load()


def test_the_served_lists_hold_each_living_thing_once(served):
    """A tree that is also among the others could be answered as "not a tree"."""
    every = [*served.trees, *served.others]
    assert len({p["id"] for p in every}) == len(every)
    trees_named = {t["name"] for t in served.trees} | {t.get("known_as") for t in served.trees}
    assert not trees_named & {o["name"] for o in served.others if o["kingdom"] == "Plantae"}


def test_the_served_lists_cover_more_than_trees(served):
    kinds = {k: int((served._kind == k).sum()) for k in ("tree", "plant", "fungus", "animal")}
    assert kinds["tree"] > 1000 and kinds["plant"] > 10_000
    assert kinds["fungus"] > 3000 and kinds["animal"] > 15_000


def test_every_listed_tree_has_a_common_name_and_is_recorded_somewhere(served):
    for t in served.trees:
        assert t["common"] and trees.genus_of(t["name"]) == t["genus"], t["name"]
        assert sum((*t["records"].values(), *t["planted"].values())) >= 3, t["name"]
        assert set(t["records"]) | set(t["planted"]) <= set(served.regions)


def test_every_state_and_province_but_hawaii_is_offered(served):
    """Hawaii's trees are not on the list, so it is not offered as a place they grow."""
    assert len(served.regions) == 63 and served.regions["IN"] == "Indiana"
    assert "HI" not in served.regions


def test_the_served_list_holds_no_locations():
    allowed = {"id", "name", "known_as", "common", "genus", "family", "order", "class", "group",
               "records", "planted"}
    listed = trees.read_list()
    assert {k for t in listed["trees"] for k in t} <= allowed
    with (trees.DATA / trees.OTHERS_FILE).open(encoding="utf-8") as f:
        assert next(f).split() == ["taxon_id", "name", "common", "records", "lineage"]


def test_mv_trees_show_counts_the_served_list(served, capsys):
    from mycomap_vision import cli
    cli.cmd_trees(None, type("Args", (), {"action": "show", "photos": [], "region": None}))
    assert f"{len(served.trees)} trees" in capsys.readouterr().out
