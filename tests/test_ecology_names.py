"""The ecology name test's rules (tools/ecology_names; docs/ecology-names-test.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "ecology_names"))
from map_names import choose, stem  # noqa: E402
from rollup import Rule, Tree, decide, place_penalty  # noqa: E402

# species, genus, family, order, class, phylum, kingdom
LEAF = [[11, 10, 100, 1000, 5, 4, 1],
        [11, 10, 100, 1000, 5, 4, 1],     # a second name of species 11
        [12, 10, 100, 1000, 5, 4, 1],
        [0, 10, 100, 1000, 5, 4, 1],      # a name iNaturalist lacks, genus 10
        [21, 20, 200, 2000, 6, 4, 2],
        [0, 0, 0, 0, 0, 0, 0]]            # placed nowhere


def test_two_names_of_one_species_count_once():
    tree = Tree(LEAF)
    z = tree.leaves(torch.tensor([[1.0, 3.0, 2.0, 0.0, 0.5, 9.0]]))
    assert z.shape[1] == 4
    assert z[0, tree.species.tolist().index(11)] == 3.0


def test_a_name_placed_nowhere_takes_no_chance():
    tree = Tree(LEAF)
    p = tree.chances(tree.leaves(torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 50.0]])))
    assert p[0].sum() == pytest.approx(1) and p[0].max() < 0.5


def test_genus_chance_is_the_sum_of_its_species_and_unknown_names():
    tree = Tree(LEAF)
    p = tree.chances(tree.leaves(torch.zeros(1, 6)))
    g = tree.ids[1].tolist().index(10)
    assert p[1][0, g] == pytest.approx(0.75)
    assert p[6].sum() == pytest.approx(1)


def test_a_name_inaturalist_lacks_is_never_the_answer():
    tree = Tree(LEAF)
    ids, top = tree.best(tree.chances(tree.leaves(torch.tensor([[0.0, 0.0, 0.0, 9.0, 0.0, 0.0]]))))
    assert ids[0, 0] in (11, 12, 21) and top[0, 0] < 0.01
    assert ids[0, 1] == 10 and top[0, 1] > 0.99


def test_the_answer_stops_at_the_finest_rank_the_chances_reach():
    ids = np.array([[11, 10, 100, 1000, 5, 4, 1]] * 3)
    top = np.array([[.9, .95, .96, .97, .98, .99, 1], [.4, .9, .95, .96, .97, .98, 1],
                    [.1, .2, .3, .3, .3, .3, .4]])
    rule = Rule({None: [.6, .8, .8, .9, .9, .9, .9]})
    assert decide(ids, top, [["x"] * 7] * 3, rule).tolist() == [[0, 11], [1, 10], [-1, 0]]


def test_a_kind_with_species_switched_off_is_never_given_one():
    ids, top = np.array([[11, 10, 100, 1000, 5, 4, 1]]), np.ones((1, 7))
    rule = Rule({None: [.5] * 7, "moss": [2, .5, .5, .5, .5, .5, .5]})
    assert decide(ids, top, [["moss"] * 7], rule).tolist() == [[1, 10]]


def test_place_never_rules_a_name_out_and_compares_with_its_peers():
    p = place_penalty([1000, 100, 0, 5], np.array([0, 0, 0, 1]), 0.45, 2.0)
    assert p[0] == 0 and p[3] == 0
    assert -2.0 < p[1] < 0 and p[2] == -2.0


def test_a_homonym_in_another_kingdom_is_not_a_match():
    taxa = {1: ("Animalia", "kingdom", (), True), 2: ("Plantae", "kingdom", (), True),
            3: ("Trichiidae", "family", (1,), True), 8: ("Morus bassanus", "species", (1,), True),
            9: ("Badhamia x", "species", (2, 3), True)}
    plant = ["Plantae", "Tracheophyta", "Magnoliopsida", "Rosales", "Moraceae", "Morus", "bassanus"]
    assert choose([8], taxa, plant, 2) is None
    assert choose([8], taxa, ["Animalia", "", "", "", "", "Morus", "bassanus"], 1) == 8
    filed_elsewhere = ["Fungi", "", "", "", "Trichiidae", "Badhamia", "x"]
    assert choose([9], taxa, filed_elsewhere, 47170) == 9


def test_spelling_variants_meet_but_different_epithets_do_not():
    assert stem("smithi") == stem("smithii") and stem("albidus") == stem("albida")
    assert stem("nigricans") != stem("nigrescens") and stem("occidentalis") != stem("orientalis")


def test_intervals_resample_species_not_photos():
    from report import interval
    species = np.repeat(np.arange(20), 5)                 # each species all right or all wrong
    right = np.repeat(np.arange(20) % 2, 5)
    share, lo, hi, n = interval(right, np.ones(100), species)
    assert share == 0.5 and n == 100 and hi - lo > 0.3    # photos alone would give 0.2
    assert interval(np.ones(10), np.ones(10), np.arange(10))[1] < 0.75   # 10 of 10 isn't certain


def test_a_settings_bar_needs_the_target_with_room_to_spare():
    from tune import OFF, thresholds
    taxa = {1: ("Animalia", "kingdom", (), True), 47158: ("Insecta", "class", (1,), True),
            7: ("A b", "species", (1, 47158), True), 8: ("A c", "species", (1, 47158), True)}
    ids = np.tile([7, 0, 0, 0, 47158, 0, 1], (200, 1))
    truth, top = ids.copy(), np.zeros((200, 7))
    top[:, 0] = np.linspace(0.05, 0.95, 200)
    truth[:100, 0] = 8                                    # below half, always wrong
    at = thresholds({"ids": ids, "top": top, "truth": truth}, taxa).at["insects"][0]
    assert 0.45 < at < 0.55
    truth[:, 0] = np.where(np.arange(200) % 5 == 0, 8, 7)  # 80% right at every chance
    assert thresholds({"ids": ids, "top": top, "truth": truth}, taxa).at["insects"][0] == OFF


def test_the_gate_counts_a_cpu_only_test_suite(monkeypatch):
    import types

    import gpu_gate
    said = {"nvidia-smi": "14952, [Insufficient Permissions]\n", "powershell": "43316\n"}
    monkeypatch.setattr(gpu_gate.subprocess, "run",
                        lambda cmd, **k: types.SimpleNamespace(stdout=said[cmd[0]]))
    assert gpu_gate.others() == ["suite 43316"]
    said["powershell"] = ""
    assert gpu_gate.others() == []
