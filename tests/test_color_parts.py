"""Color the parts (color_parts.py): the click format of Steve's gold marks, mark_parts.py's
click-to-mask logic, the Fill - / + ladder, grading against the expert, the check score, which
photos may be colored, and the store's marks.json shape."""

import json
import sqlite3

import numpy as np
import pytest

from mycomap_vision import color_parts as cp

W, H = 40, 30


def square(x, y, r, w=W, h=H):
    m = np.zeros((h, w), bool)
    m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = True
    return m


class FakeSam:
    """Three nested squares around a single point, scored middle-first; with exclude points one
    mask, the middle square less the exclude points' rows."""

    def __init__(self):
        self.calls = []

    def __call__(self, pts, labs, multimask):
        self.calls.append((pts, labs, multimask))
        x, y = int(pts[0][0]), int(pts[0][1])
        if not multimask:
            m = square(x, y, 6)
            for (nx, ny), lab in zip(pts[1:], labs[1:]):
                m[int(ny), :] = False
            return [m], [0.9]
        # deliberately not in size order: the code must sort by area
        return [square(x, y, 6), square(x, y, 2), square(x, y, 10)], [0.95, 0.5, 0.7]


# --- clicks ---------------------------------------------------------------------------------

def test_every_saved_click_shape_reads_and_the_new_one_keeps_marks_json_s_first_four_fields():
    # mark_parts.normalize_click reads [x, y] and [x, y, label, size]; the tab adds grow fifth.
    assert cp.parse_click([0.5, 0.25]) == cp.Click(0.5, 0.25, 1, None, 0)
    assert cp.parse_click([0.5, 0.25, 0, None]) == cp.Click(0.5, 0.25, 0, None, 0)
    c = cp.parse_click([0.5, 0.25, 1, 2, -3])
    assert c == cp.Click(0.5, 0.25, 1, 2, -3)
    assert c.saved()[:4] == [0.5, 0.25, 1, 2] and c.saved()[4] == -3


@pytest.mark.parametrize("bad", [[0.5], [1.2, 0.5], [0.5, 0.5, 2, 0], [0.5, 0.5, 1, 3],
                                 [0.5, 0.5, 1, 0, 99], [0.5, 0.5, True, 0], "x", [None, 0.5]])
def test_a_malformed_click_is_refused(bad):
    with pytest.raises(cp.BadClicks):
        cp.parse_click(bad)


def test_unknown_parts_and_an_exclude_click_with_no_include_click_are_refused():
    with pytest.raises(cp.BadClicks, match="no such part"):
        cp.parse_part_clicks({"hat": [[0.1, 0.1]]})
    with pytest.raises(cp.BadClicks, match="needs an include click"):
        cp.parse_part_clicks({"cap": [[0.1, 0.1, 0, None]]})
    with pytest.raises(cp.BadClicks):
        cp.parse_part_clicks({"cap": [[0.1, 0.1]] * (cp.MAX_CLICKS + 1)})
    assert cp.parse_part_clicks({"cap": [], "stem": [[0.1, 0.1]]}) == {
        "stem": [cp.Click(0.1, 0.1, 1, None, 0)]}


# --- masks ----------------------------------------------------------------------------------

def test_an_include_click_keeps_sam_s_mask_by_size_smallest_first_as_mark_parts_did():
    sam = FakeSam()
    small = cp.part_mask(sam, W, H, [cp.Click(0.5, 0.5, 1, 0)])
    large = cp.part_mask(sam, W, H, [cp.Click(0.5, 0.5, 1, 2)])
    assert small.sum() == 25 and large.sum() > small.sum()
    # An old [x, y] click (size None): SAM's top-scored mask, as it was shown when marked.
    assert cp.part_mask(sam, W, H, [cp.Click(0.5, 0.5, 1, None)]).sum() == square(20, 15, 6).sum()


def test_with_an_exclude_point_sam_gets_every_exclude_point_and_returns_one_mask():
    sam = FakeSam()
    clicks = [cp.Click(0.5, 0.5, 1, 2), cp.Click(0.5, 0.4, 0, None)]
    m = cp.part_mask(sam, W, H, clicks)
    pts, labs, multi = sam.calls[-1]
    assert multi is False and labs == [1, 0] and len(pts) == 2
    assert not m[12, :].any() and m.sum() < square(20, 15, 6).sum()


def test_a_drag_keeps_its_points_sixth_and_is_refused_when_malformed():
    c = cp.parse_click([0.1, 0.2, 1, 0, 1, [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
    assert c.path == ((0.1, 0.2), (0.3, 0.4), (0.5, 0.6)) and c.grow == 1
    assert cp.parse_click(c.saved()) == c and c.saved()[:5] == [0.1, 0.2, 1, 0, 1]
    assert len(cp.parse_click([0.1, 0.2, 1, 0]).saved()) == 5          # a click has no sixth
    for bad in ([0.1, 0.2, 1, 0, 0, [[0.1, 0.2]]],                     # one point is a click
                [0.1, 0.2, 1, 0, 0, [[0.1, 0.2]] * (cp.MAX_STROKE_POINTS + 1)],
                [0.1, 0.2, 0, None, 0, [[0.1, 0.2], [0.3, 0.4]]],     # no exclude drags
                [0.1, 0.2, 1, 0, 0, [[0.1, 0.2], [1.3, 0.4]]],
                [0.1, 0.2, 1, 0, 0, [[0.1, 0.2], "x"]]):
        with pytest.raises(cp.BadClicks):
            cp.parse_click(bad)


def test_a_drag_along_a_stem_colors_sam_s_small_mask_at_every_point_joined():
    # Steve 2026-12-20: SAM catches only a piece of a see-through stem from one click.
    sam = FakeSam()
    drag = cp.Click(0.25, 0.5, 1, 0, 0, ((0.25, 0.5), (0.5, 0.5), (0.75, 0.5)))
    m = cp.part_mask(sam, W, H, [drag])
    assert m.sum() == 3 * 25                                   # three small squares, joined
    assert all(multi for _, _, multi in sam.calls[-3:])
    for x in (10, 20, 30):
        assert m[15, x]
    # Fill works on the drag as a whole: one ladder, starting on the joined mask.
    rungs, at = cp.ladder(sam, W, H, [drag], 0)
    assert rungs[at].area == 75 and rungs[at + 1].area > 75 and rungs[at - 1].area < 75
    # With an exclude point every point goes to SAM with it, as one mask each.
    cp.part_mask(sam, W, H, [drag, cp.Click(0.5, 0.2, 0, None)])
    assert [labs for _, labs, _ in sam.calls[-3:]] == [[1, 0]] * 3


def test_a_part_is_the_union_of_its_include_clicks():
    sam = FakeSam()
    m = cp.part_mask(sam, W, H, [cp.Click(0.2, 0.3, 1, 0), cp.Click(0.8, 0.7, 1, 0)])
    assert m.sum() == 50


def test_fill_grows_and_shrinks_by_a_round_disc_not_a_square_block():
    # Steve 2026-12-20: "ok do round". Checked against every pixel's true distance.
    rng = np.random.default_rng(0)
    for _ in range(150):
        h, w = (int(v) for v in rng.integers(1, 25, 2))
        r = int(rng.integers(1, 9))
        m = rng.random((h, w)) < 0.1
        ys, xs = np.nonzero(m)
        yy, xx = np.mgrid[:h, :w]
        d2 = (np.min((yy[..., None] - ys) ** 2 + (xx[..., None] - xs) ** 2, axis=-1)
              if len(ys) else np.full((h, w), 10 ** 6))
        assert (cp.dilate(m, r) == (d2 <= r * r)).all(), (h, w, r)
        # shrinking: a pixel stays when no "not mask" pixel (the photo's edge included) is in r
        out = ~np.pad(m, 1)
        oy, ox = np.nonzero(out)
        py, px = np.mgrid[:h + 2, :w + 2]
        e2 = np.min((py[..., None] - oy) ** 2 + (px[..., None] - ox) ** 2, axis=-1)[1:-1, 1:-1]
        assert (cp.erode(m, r) == (e2 > r * r)).all(), (h, w, r)
        fill = cp.Fill(m, 8)
        for g in (-2, -1, 0, 1, 2):
            assert (fill.at(g, 3) == cp.grown(m, g, 3)).all(), (h, w, r, g)
    # A one-pixel line grown by 3 is a rounded band, not a 7-wide box: no square corners.
    line = np.zeros((20, 20), bool)
    line[10, 10] = True
    g = cp.dilate(line, 3)
    assert g.sum() == 29 and not g[7, 7] and g[7, 10] and g[10, 7]


def test_growing_and_shrinking_count_outside_the_photo_as_outside_the_mask():
    m = square(5, 5, 2, 20, 20)
    assert cp.grown(m, 1, 1).sum() == 45 and cp.grown(m, -1, 1).sum() == 9
    edge = np.zeros((10, 10), bool)
    edge[:, :3] = True                     # touches the photo's edge
    assert cp.erode(edge, 1)[:, 0].sum() == 0


def test_fill_steps_run_smallest_to_largest_each_differing_by_six_percent_from_the_last():
    sam = FakeSam()
    click = cp.start_click(0.5, 0.5)
    rungs, at = cp.ladder(sam, W, H, [click], 0)
    areas = [r.area for r in rungs]
    assert areas == sorted(areas) and len(rungs) > 3
    assert all(b >= a * (1 + cp.LADDER_GAP) for a, b in zip(areas, areas[1:]))
    # A new click starts on SAM's small mask, ungrown (the mockup's starting step).
    assert (rungs[at].size, rungs[at].grow) == (0, 0) and rungs[at].area == 25
    # Stepping keeps the click on the ladder: one step up is the next rung.
    up = rungs[at + 1]
    rungs2, at2 = cp.ladder(sam, W, H, [cp.Click(0.5, 0.5, 1, up.size, up.grow)], 0)
    assert rungs2[at2] == up


def test_only_sam_s_smallest_mask_is_shrunk_so_a_stem_never_turns_into_a_blob_of_cap():
    # A click on a thin stem: SAM's masks are a piece of stem, the whole stem, and the whole
    # mushroom. Shrunk, the mushroom loses its stem and only a blob of cap is left (2026-12-20).
    stem = np.zeros((H, W), bool)
    stem[2:28, 19:22] = True
    cap = square(20, 6, 5)

    def sam(pts, labs, multimask):
        piece = stem.copy()
        piece[:12] = False
        return [piece, stem, stem | cap], [0.9, 0.8, 0.7]

    rungs, at = cp.ladder(sam, W, H, [cp.start_click(0.5, 0.5)], 0)
    assert any(r.size == 0 and r.grow < 0 for r in rungs)
    assert all(r.grow >= 0 for r in rungs if r.size != 0), rungs
    # Every rung above the click still holds the stem it was on.
    for r in rungs[at:]:
        m = cp.click_mask(sam, W, H, cp.Click(0.5, 0.5, 1, r.size, r.grow), [])
        assert m[20, 20], r


def test_a_click_s_own_rung_stays_on_the_ladder_even_when_close_to_another():
    sam = FakeSam()
    for size in (0, 1, 2):
        for grow in (-2, 0, 3):
            c = cp.Click(0.5, 0.5, 1, size, grow)
            rungs, at = cp.ladder(sam, W, H, [c], 0)
            assert (rungs[at].size, rungs[at].grow) == (size, grow)


# --- grading --------------------------------------------------------------------------------

def test_each_expert_part_is_matched_partly_or_missed_and_a_wrong_part_is_named():
    cap, stem, ring = square(10, 5, 4), square(10, 18, 3), square(30, 10, 2)
    expert = {"cap": cap, "stem": stem, "ring": ring}
    user = {"cap": cap.copy(), "stem": square(13, 18, 3), "base": ring.copy()}
    g = cp.grade(user, expert)
    by = {r["part"]: r for r in g["rows"]}
    assert by["cap"]["result"] == "matched" and by["cap"]["tip"] is None
    assert by["stem"]["result"] == "partly"
    assert by["ring"]["result"] == "missed" and by["ring"]["instead"] == "base"
    assert by["ring"]["instead_label"] == "Base / volva" and by["ring"]["tip"]
    assert g["matched"] == 1.5 and g["total"] == 3
    assert [r["part"] for r in g["rows"]] == ["cap", "stem", "ring"]      # the buttons' order


def test_a_part_under_the_expert_s_part_meets_it():
    # The expert's "spore surface, unsure which" (hymenium) is met by gills.
    m = square(10, 10, 4)
    g = cp.grade({"gills": m}, {"hymenium": m})
    assert g["rows"][0]["result"] == "matched"
    # ...but not the other way round: an expert's gills are not met by "Not sure".
    g = cp.grade({"fungus": m}, {"gills": m})
    assert g["rows"][0]["result"] == "missed"


def test_colors_count_fully_from_a_90_percent_check_score_and_less_below_it():
    assert cp.check_score([])["weight"] is None
    s = cp.check_score([(4.0, 4), (5.0, 6)])
    assert s["score"] == 0.9 and s["weight"] == 1.0 and s["full"] is True
    s = cp.check_score([(1.5, 3)])
    assert s["score"] == 0.5 and s["weight"] == 0.5 and s["full"] is False


def test_vision_s_guess_becomes_part_masks_and_parts_it_missed_are_counted():
    labels = np.zeros(16, np.int8)
    labels[[0, 1, 4, 5]] = cp.CODES["cap"]           # top-left 2 x 2 patches
    guess = cp.guess_parts(labels, (4, 4), 40, 40)
    assert set(guess) == {"cap"} and guess["cap"][:20, :20].all() and not guess["cap"][20:].any()
    user = {"cap": square(10, 10, 5, 40, 40), "stem": square(30, 30, 5, 40, 40),
            "fungus": square(30, 5, 3, 40, 40)}
    assert cp.missed_by_vision(user, guess) == ["stem"]     # "Not sure" never counts


# --- which photos -----------------------------------------------------------------------------

def test_only_photos_cleared_for_training_and_never_v1_val_or_test_are_poolable():
    rel = sqlite3.connect(":memory:")
    rel.executescript("""
      create table records (record_key text, split text);
      create table photos (photo_key text, record_key text, manifest_photo_id int,
                           public_trainable int);
      insert into records values ('r1','train'),('r2','val'),('r3','train'),('r4','train'),
                                 ('r5','train'),('r6','train');
      insert into photos values ('inat:1','r1',1,1),('inat:2','r2',2,1),('inat:3','r3',3,0),
                                ('inat:4','r4',4,1),('inat:5','r5',5,1),('mo:6','r6',6,1),
                                ('mo:7','r1',7,1);
    """)
    man = sqlite3.connect(":memory:")
    man.executescript("""
      create table photos (photo_id int, source text, license_class text, ok_for_export int);
      insert into photos values (1,'inat','nc',null),(2,'inat','open',null),(3,'inat','open',null),
                                (4,'inat','open',null),(5,'inat','arr',null),(6,'mo','open',0),
                                (7,'mo','nc',1);
    """)
    got = cp.cleared(rel, man, frozenset({"r4"}),
                     ["inat:1", "inat:2", "inat:3", "inat:4", "inat:5", "mo:6", "mo:7"])
    # 2: v1 val; 3: not public_trainable; 4: a v1-test record; 5: all rights reserved;
    # 6: an MO photo not for export.
    assert set(got) == {"inat:1", "mo:7"}
    assert got["inat:1"] == {"record_key": "r1", "photo_id": 1}


# --- the store ------------------------------------------------------------------------------

def test_a_saved_coloring_is_a_marks_json_entry_and_a_later_save_replaces_it(tmp_path):
    store = cp.Store(tmp_path / "color-parts.sqlite")
    clicks = cp.parse_part_clicks({"cap": [[0.5, 0.5, 1, 0, 1]], "stem": [[0.5, 0.8]]})
    entry = cp.marks_entry("inat:1", clicks, False, "a note", ["side"])
    assert set(entry) == {"clicks", "views", "done", "note", "accepted", "photo_key"}
    store.save("u1", "inat:1", "gilled", "done", entry, {"cap": square(5, 5, 2)},
               weight=None, missed=["stem"])
    assert store.masks("u1", "inat:1")["cap"].sum() == 25
    assert store.user_stats("u1", "gilled") == {"photos": 1, "missed_parts": 1}
    store.save("u1", "inat:1", "gilled", "accepted", cp.marks_entry("inat:1", {}, True), {})
    assert store.masks("u1", "inat:1") == {}
    out = store.export()
    assert out["u1"]["inat:1"]["accepted"] is True and out["u1"]["inat:1"]["done"] is True
    store.save("u2", "inat:1", "gilled", "skipped", {"photo_key": "inat:1"})
    assert "u2" not in store.export() and store.seen("u2") == {"inat:1"}
    assert store.colored_count("u2") == 0
    assert store.set_stats("gilled") == {"colored": 1, "people": 1}


def test_answers_come_from_the_done_gold_marks_of_every_set(tmp_path):
    for folder, marks in (("a", {"inat:1": {"clicks": {"cap": [[0.1, 0.1]]}, "done": True},
                                 "inat:2": {"clicks": {}, "done": False}}),
                          ("b", {"inat:3": {"clicks": {"stem": [[0.2, 0.2, 1, 1]]}, "done": True,
                                            "accepted": True}})):
        (tmp_path / folder / "gold").mkdir(parents=True)
        (tmp_path / folder / "gold" / "marks.json").write_text(json.dumps(marks))
    cp.build_answers({"gilled": tmp_path / "a", "boletes": tmp_path / "b"}, tmp_path / "out",
                     note=lambda s: None)
    got = cp.read_answers(tmp_path / "out")
    assert set(got["gilled"]) == {"inat:1"} and got["boletes"]["inat:3"]["accepted"] is True


# --- part buttons by group (Steve's draft, 2026-12-18) -------------------------------------------

def test_part_codes_never_change_and_the_four_new_parts_take_13_to_16():
    old = {"background": 0, "cap": 1, "gills": 2, "stem": 3, "ring": 4, "base": 5, "section": 6,
           "fungus": 7, "pores": 8, "hymenium": 9, "other_hymenium": 10, "peridium": 11,
           "gleba": 12}
    assert {k: v for k, v in cp.CODES.items() if v <= 12} == old
    assert {k: v for k, v in cp.CODES.items() if v > 12} == {
        "ostiole": 13, "subgleba": 14, "endoperidium": 15, "peridioles": 16}
    # The draft's part tree: Pore at the top and Spore sac under Outer skin, Sterile base under
    # Stem, Eggs under Spore mass (so they count as spore-bearing surface too).
    assert cp.ancestors("ostiole") == ["ostiole", "peridium", "fungus"]
    assert cp.ancestors("endoperidium") == ["endoperidium", "peridium", "fungus"]
    assert cp.ancestors("subgleba") == ["subgleba", "stem", "fungus"]
    assert cp.ancestors("peridioles") == ["peridioles", "gleba", "hymenium", "fungus"]
    assert set(cp.PARENT) == set(cp.CODES) and set(cp.LABELS) == set(cp.CODES) - {"background"}


def test_every_group_s_buttons_store_a_known_part_once_and_end_with_not_sure():
    assert len(cp.GROUPS) == 16 and cp.GROUPS[-1].code == cp.GENERAL
    for g in cp.GROUPS:
        assert g.buttons[-1] == cp.NOT_SURE, g.code
        assert len(set(g.parts)) == len(g.parts), g.code       # one button per stored part
        assert all(p in cp.KNOWN_PARTS for p in g.parts), g.code
        assert len({b.label for b in g.buttons}) == len(g.buttons), g.code
    used = {p for g in cp.GROUPS for p in g.parts}
    assert {"ostiole", "subgleba", "endoperidium", "peridioles"} <= used
    genera = [x for g in cp.GROUPS for x in g.genera]
    assert len(genera) == len(set(genera))                      # no genus in two groups


def test_a_record_s_genus_picks_its_group_and_any_other_name_gets_general():
    assert cp.group_for_name("Amanita muscaria") == "gilled"
    assert cp.group_for_name("hygrophoropsis aurantiaca") == "gilled"   # false chanterelle: gills
    assert cp.group_for_name("Phylloporus rhodoxanthus") == "gilled"    # a bolete with gills
    assert cp.group_for_name("Calocera viscosa") == "corals"            # a jelly shaped as a coral
    assert cp.group_for_name("Lycoperdon perlatum") == "puffballs"
    assert cp.group_for_name("Geastrum saccatum") == "earthstars"
    assert cp.group_for_name("Crucibulum parvulum") == "birds_nests"
    for other in ("Agaricales", "Sparassis americana", "", None, "  "):
        assert cp.group_for_name(other) == "general", other


def test_the_photo_sets_common_genera_have_a_group():
    # The most common genera of the four sets (kept.tsv, 2026-12-20); Irpex (a toothed crust)
    # waits on Steve's open question, so it stays General.
    common = {"gilled": "Mycena Gymnopus Collybia Laccaria Amanita",
              "boletes": "Baorangia Leccinum Boletus Suillus Tylopilus",
              "polypores": "Trametes Daedaleopsis Ganoderma Trichaptum Fomitopsis Bjerkandera "
                           "Trametopsis",
              "crusts": "Stereum Merulius", "corals": "Clavulina Ramaria",
              "chanterelles": "Cantharellus", "puffballs": "Lycoperdon Apioperdon",
              "morels": "Helvella Morchella", "birds_nests": "Crucibulum",
              "jelly": "Auricularia Exidia Tremella", "cups": "Paragalactinia",
              "earthballs": "Scleroderma"}
    for group, names in common.items():
        for genus in names.split():
            assert cp.group_for_name(genus + " sp.") == group, genus
    assert cp.group_for_name("Lentinellus ursinus") == "gilled"
    assert cp.group_for_name("Irpex lacteus") == "general"


def test_vision_s_guess_only_names_parts_the_photo_s_group_has():
    g = cp.GROUP_BY_CODE
    assert cp.fit_to_group("gills", g["morels"]) == "hymenium"        # morel pits: spore surface
    assert cp.fit_to_group("cap", g["puffballs"]) == "fungus"         # puffball skin isn't a cap
    assert cp.fit_to_group("pores", g["earthballs"]) == "hymenium"
    assert cp.fit_to_group("cap", g["cups"]) == "cap"                 # a cup's Outer surface
    assert cp.fit_to_group("background", g["puffballs"]) == "background"
    for part in cp.CODES:
        assert cp.fit_to_group(part, g["general"]) in ("background", part, "fungus",
                                                       *cp.ancestors(part))
    labels = np.array([cp.CODES["cap"], cp.CODES["gills"], 0, cp.CODES["stem"]], np.int8)
    fitted = cp.fitted_labels(labels, g["morels"])
    assert fitted.tolist() == [1, cp.CODES["hymenium"], 0, 3] and fitted.dtype == np.int8
    assert cp.fitted_labels(labels, None).tolist() == labels.tolist()
    masks = cp.guess_parts(labels, (2, 2), 4, 4, g["puffballs"])
    # Cap has no place on a puffball; gills read as its spore surface (Spore mass's parent).
    assert set(masks) == {"fungus", "hymenium", "stem"}


def test_a_check_result_names_parts_by_the_group_s_buttons_and_tips_fit_the_group():
    e = {"cap": square(10, 10, 4)}
    u = {"stem": square(10, 10, 4)}
    cups = cp.GROUP_BY_CODE["cups"]
    row = cp.grade(u, e, cups)["rows"][0]
    assert row["label"] == "Outer surface" and row["instead_label"] == "Stem"
    assert row["tip"] == "The outside of the cup."                    # not "stop where the gills begin"
    row = cp.grade(u, e, cp.GROUP_BY_CODE["gilled"])["rows"][0]
    assert row["label"] == "Cap" and row["tip"] == cp.TIPS["cap"]
    assert cp.grade(u, e)["rows"][0]["label"] == "Cap"                 # no group: plain names


def test_a_saved_coloring_keeps_the_group_it_was_colored_with():
    clicks = {"peridium": [cp.parse_click([0.5, 0.5, 1, None, 0])]}
    assert cp.marks_entry("inat:1", clicks, False, group="puffballs")["group"] == "puffballs"
    assert "group" not in cp.marks_entry("inat:1", clicks, False)
    with pytest.raises(cp.BadClicks, match="Puffballs have no Cap button"):
        cp.check_group_parts(cp.GROUP_BY_CODE["puffballs"], {"cap": []})
    cp.check_group_parts(cp.GROUP_BY_CODE["puffballs"], {"peridium": [], "fungus": []})


def test_vision_s_guess_says_fungus_plainly_and_misses_no_part_whose_parent_it_found():
    k = cp.CODES
    labels = np.array([k["fungus"], k["gills"], 0, 0], np.int8)    # gills: a jelly's spore surface
    pool = cp.Pool("cups", [cp.PoolPhoto("inat:1", "1", "Auricularia angiospermarum", 1, (2, 2),
                                         labels, np.full(4, 0.6, np.float16), 0.6, False)], {})
    g = pool.guess("inat:1")
    assert g["group"] == "jelly"
    assert {f["part"]: f["label"] for f in g["found"]} == {
        "fungus": "Fungus (part unsure)", "hymenium": "Spore surface (which kind unsure)"}
    # Spore surface found: the spore-bearing face (under it) is not "missing"; the others are.
    assert g["not_found"] == ["cap", "base"]


# --- boletes, brackets and corals: buttons for the parts Steve's own marks use (2026-12-21) ---

def test_boletes_brackets_and_corals_have_a_button_for_every_part_steve_marked_on_them():
    g = cp.GROUP_BY_CODE
    # The parts of his marks on photo sets 2 and 3, by group.
    assert {"cap", "pores", "stem", "section"} <= set(g["boletes"].parts)
    assert {"cap", "pores", "other_hymenium", "base"} <= set(g["polypores"].parts)
    assert {"other_hymenium", "stem", "base"} <= set(g["corals"].parts)
    assert {"cap", "other_hymenium"} <= set(g["crusts"].parts)
    assert g["polypores"].label_of("other_hymenium") == "Maze or teeth"
    for group in cp.GROUPS:
        assert set(group.either) <= set(group.parts) and len(group.either) in (0, 2)
        colours = [cp.COLOURS[p] for p in group.parts]
        assert len(set(colours)) == len(colours)


def test_a_bracket_s_underside_is_matched_by_pores_or_maze_whichever_the_expert_used():
    poly = cp.GROUP_BY_CODE["polypores"]
    under = square(10, 10, 4)
    for expert, user in (("pores", "other_hymenium"), ("other_hymenium", "pores")):
        got = cp.grade({user: under}, {expert: under}, poly)
        assert [(r["part"], r["result"]) for r in got["rows"]] == [(expert, "matched")]
    # Both marks on one photo are one row, named for the larger, met by the two joined.
    small, big = square(4, 4, 1), square(12, 12, 4)
    got = cp.grade({"pores": small | big}, {"pores": small, "other_hymenium": big}, poly)
    assert got["total"] == 1 and got["rows"][0]["part"] == "other_hymenium"
    assert got["rows"][0]["result"] == "matched"
    # The upper surface is still not the underside, and elsewhere the two stay apart.
    assert cp.grade({"cap": under}, {"pores": under}, poly)["rows"][0]["result"] == "missed"
    assert cp.grade({"other_hymenium": under}, {"pores": under},
                    cp.GROUP_BY_CODE["general"])["rows"][0]["result"] == "missed"


def test_a_coral_s_trunk_and_rooting_base_are_graded_as_one():
    e = square(10, 10, 4)
    assert cp.grade({"stem": e}, {"base": e}, cp.GROUP_BY_CODE["corals"])["matched"] == 1


def test_a_check_photo_never_asks_for_a_part_its_own_group_has_no_button_for():
    e = {"base": square(5, 5, 2), "other_hymenium": square(14, 14, 3)}    # a Lentinellus
    gilled, general = cp.GROUP_BY_CODE["gilled"], cp.GROUP_BY_CODE["general"]
    got = cp.grade({"base": e["base"]}, e, gilled)
    assert [r["part"] for r in got["rows"]] == ["base"] and got["matched"] == got["total"] == 1
    # The photo's own group decides, not the buttons a person switched to.
    assert cp.grade({"base": e["base"]}, e, general, own=gilled)["total"] == 1
    assert cp.grade({"base": e["base"]}, {**e, "ring": e["base"]},
                    cp.GROUP_BY_CODE["cups"], own=gilled)["total"] == 2


def test_the_guess_line_lists_no_maze_beside_pores_and_never_a_missing_cut_face():
    k = cp.CODES

    def missing(name, part):
        labels = np.array([k[part], 0, 0, 0], np.int8)
        pool = cp.Pool("boletes", [cp.PoolPhoto("inat:1", "1", name, 1, (2, 2), labels,
                                                np.full(4, 0.6, np.float16), 0.6, False)], {})
        return pool.guess("inat:1")["not_found"]
    assert missing("Trametes versicolor", "pores") == ["cap", "stem", "base"]
    assert missing("Boletus edulis", "cap") == ["pores", "stem", "ring"]


def test_a_photo_finished_with_nothing_marked_is_not_a_known_answer(tmp_path):
    (tmp_path / "answers.json").write_text(json.dumps({"sets": {"boletes": {
        "inat:1": {"clicks": {}, "note": "need more context to annotate"},
        "inat:2": {"clicks": {"cap": [[0.5, 0.5]]}}}}}))
    assert set(cp.read_answers(tmp_path)["boletes"]) == {"inat:2"}
