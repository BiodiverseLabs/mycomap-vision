"""mycomap.org's synonym list as the "mycomap" scoring column (name_equiv.Synonymy,
org_synonymy; Steve, 2026-12-09): scoring only, one-to-one at species level, every other
column unchanged. Fixtures are real entries of .org's list, written small here."""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pytest
import requests

from mycomap_vision import evaluate, name_equiv, org_synonymy
from mycomap_vision.evaluate import Record
from mycomap_vision.name_equiv import Synonymy, species_match


def entry(earlier, *currents, writings=None):
    e = {"earlierName": earlier, "currentNames": list(currents), "sources": ["mycomap"],
         "kind": None, "changedAt": None}
    if writings is not None:
        e["writings"] = writings
    return e


EXPORT = {"generatedAt": "2026-12-10T00:00:00.000Z", "names": [
    entry('Amanita "multisquamosa-01"', "Amanita sp. 'subvelatipes'",
          writings=['Amanita "multisquamosa-01"', "Amanita sp. 'multisquamosa-01'"]),
    entry("Perenniporia ohiensis", "Truncospora ohiensis"),
    entry("Mycena sp. 'PNW10'", "Mycena subcana"),
    # two-way: one earlier name, two taxa now
    entry('Inocybe "sp-IN23"', "Inocybe cervicolor", "Inosperma sp. 'IN05'"),
    # two current names that differ only by a gender ending: two answer keys
    entry('Phaeocollybia "sp-NY01"', "Phaeocollybia laterarius", "Phaeocollybia lateraria"),
    # a variety raised to species: its answer key is its parent species, a name in use
    entry("Amanita citrina lavendula", "Amanita lavendula"),
    entry("Amanita citrina alba", "Amanita citrina var. alba"),
]}


@pytest.fixture
def syn():
    return Synonymy.from_dict(EXPORT)


def test_an_earlier_name_is_scored_as_its_current_name_in_the_mycomap_column(syn):
    r = species_match("Truncospora ohiensis", "Perenniporia ohiensis", synonymy=syn)
    assert r == {"strict": False, "sl": False, "complex": False, "mycomap": True}
    assert species_match("Perenniporia ohiensis", "Truncospora ohiensis",
                         synonymy=syn)["mycomap"] is True
    assert species_match("Mycena subcana", "Mycena sp. 'PNW10'", synonymy=syn)["mycomap"]
    # two earlier names of one current name are one taxon too
    assert syn.current("Perenniporia ohiensis") == "Truncospora ohiensis"
    assert species_match("Russula emetica", "Perenniporia ohiensis",
                         synonymy=syn)["mycomap"] is False


def test_the_mycomap_column_appears_only_with_a_synonymy():
    assert set(species_match("Truncospora ohiensis", "Perenniporia ohiensis")) == {
        "strict", "sl", "complex"}


@pytest.mark.parametrize("answer, truth", [
    ("Truncospora ohiensis", "Perenniporia ohiensis"),
    ("Amanita sp. 'subvelatipes'", 'Amanita "multisquamosa-01"'),
    ("Inocybe cervicolor", 'Inocybe "sp-IN23"'),
    ("Calonarius pacificus", "Thaxterogaster pacificus"),
    ("Lactarius fallax", "Lactarius sp. 'fallax-PNW03'"),
    ("Amanita muscaria", "Amanita muscaria subsp. flavivolvata"),
    ("Amanita lavendula", "Amanita citrina"),
    ("", "Perenniporia ohiensis"),
])
def test_a_synonymy_never_changes_strict_sl_or_complex(syn, answer, truth):
    with_ = species_match(answer, truth, synonymy=syn)
    assert {k: v for k, v in with_.items() if k != "mycomap"} == species_match(answer, truth)
    assert with_["mycomap"] >= with_["strict"]          # strict always counts


def test_every_writing_of_an_earlier_name_folds(syn):
    for writing in ('Amanita "multisquamosa-01"', "Amanita sp. 'multisquamosa-01'",
                    "Amanita sp. 'multisquamosa-1'"):
        assert syn.current(writing) == "Amanita sp. 'subvelatipes'", writing
        assert species_match("Amanita sp. 'subvelatipes'", writing, synonymy=syn)["mycomap"]


def test_a_writing_with_a_key_of_its_own_folds_as_well():
    # A writing of the earlier name that its key does not reach is matched by its own key.
    s = Synonymy.from_dict({"names": [entry("Perenniporia ohiensis", "Truncospora ohiensis",
                                            writings=["Perenniporia ohiensis",
                                                      "Poria ohiensis"])]})
    assert s.current("Poria ohiensis") == "Truncospora ohiensis"
    assert species_match("Truncospora ohiensis", "Poria ohiensis", synonymy=s)["mycomap"]


def test_an_entry_without_writings_is_matched_by_its_earlier_name():
    s = Synonymy.from_dict({"names": [entry("Perenniporia ohiensis", "Truncospora ohiensis")]})
    assert s.current("Perenniporia  ohiensis") == "Truncospora ohiensis"


def test_an_earlier_name_with_two_taxa_now_does_not_fold(syn):
    assert syn.current('Inocybe "sp-IN23"') is None
    for answer in ("Inocybe cervicolor", "Inosperma sp. 'IN05'"):
        assert species_match(answer, 'Inocybe "sp-IN23"', synonymy=syn)["mycomap"] is False
    assert 'Inocybe "sp-IN23"' in syn.skipped["not_one_to_one"]


def test_current_names_sharing_one_answer_key_count_as_one():
    s = Synonymy.from_dict({"names": [entry('Amanita "multisquamosa-01"',
                                            "Amanita sp. 'subvelatipes'",
                                            'Amanita "subvelatipes"')]})
    assert s.current('Amanita "multisquamosa-01"') == "Amanita sp. 'subvelatipes'"
    assert s.usable == 1 and not s.skipped


def test_current_names_differing_by_a_gender_ending_are_two_keys_and_stay_apart(syn):
    # The answer key keeps gender endings apart (s.l. folds them), so this is a two-way
    # entry by Vision's key: left as it is.
    assert syn.current('Phaeocollybia "sp-NY01"') is None
    assert 'Phaeocollybia "sp-NY01"' in syn.skipped["not_one_to_one"]


@pytest.mark.parametrize("earlier, current", [
    ("Fungi", "Agaricus campestris"),
    ("Unknown", "Agaricus campestris"),
    ("Amanita", "Amanita sp. 'subvelatipes'"),
    ("Russula sp. 'XX01'", "Russula"),
    ("Russula sp. 'XX01'", "Russula sp."),
])
def test_only_species_level_names_fold(earlier, current):
    s = Synonymy.from_dict({"names": [entry(earlier, current)]})
    assert s.current(earlier) is None
    assert s.skipped == {"not_species_level": [earlier]} and s.usable == 0
    assert species_match(current, earlier, synonymy=s)["mycomap"] is False


def test_a_variety_never_folds_its_parent_species(syn):
    # 'Amanita citrina lavendula' -> 'Amanita lavendula': its answer key is 'Amanita
    # citrina', a species in use. Folding it would score every Amanita citrina record as
    # Amanita lavendula.
    assert syn.current("Amanita citrina") is None
    assert species_match("Amanita lavendula", "Amanita citrina",
                         synonymy=syn)["mycomap"] is False
    assert "Amanita citrina lavendula" in syn.skipped["below_species"]
    assert "Amanita citrina alba" in syn.skipped["no_change"]


def test_a_name_still_in_use_on_org_is_never_folded():
    # 'Lactarius volemus' -> 'Lactifluus volemus', but .org still files a current name under
    # the 'Lactarius volemus' key: those records must keep their name.
    s = Synonymy.from_dict({"names": [
        entry("Lactarius volemus", "Lactifluus volemus"),
        entry("Lactarius volemus flavus", "Lactarius volemus var. flavus")]})
    assert s.current("Lactarius volemus") is None
    assert s.skipped["key_in_use"] == ["Lactarius volemus"]
    # and one key sent to two current names by two entries folds neither
    s = Synonymy.from_dict({"names": [entry("Russula sp. 'AA01'", "Russula emetica"),
                                      entry("Russula AA1", "Russula rara")]})
    assert s.current("Russula sp. 'AA01'") is None and s.usable == 0


def test_the_mycomap_column_reads_an_inat_taxon_id_through_the_taxonomy(syn):
    tax = name_equiv.Taxonomy({1: {"name": "Truncospora ohiensis", "rank_level": 10,
                                   "is_active": True, "ancestor_ids": []}})
    assert species_match(1, "Perenniporia ohiensis", taxonomy=tax, synonymy=syn)["mycomap"]


def test_a_snapshot_is_cited_by_file_sha256_and_dates(tmp_path):
    path = tmp_path / "mycomap-synonymy.json"
    path.write_text(json.dumps({**EXPORT, "fetchedAt": "2026-12-10T01:02:03Z"}),
                    encoding="utf-8")
    cite = Synonymy.load(path).cite
    assert cite["file"] == "mycomap-synonymy.json"
    assert cite["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert cite["generatedAt"] == "2026-12-10T00:00:00.000Z"
    assert cite["fetchedAt"] == "2026-12-10T01:02:03Z"
    assert cite["rule"] == name_equiv.SYNONYMY_RULE
    assert cite["names"] == 7 and cite["usable"] == 3
    assert cite["skipped"] == {"below_species": 1, "no_change": 1, "not_one_to_one": 2}


# --- the held-out evaluation ---------------------------------------------------------------

def unit(*v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


VEC = np.stack([
    unit(1, 0, 0, 0),       # 0 Truncospora ohiensis, ref
    unit(0, 1, 0, 0),       # 1 Russula emetica, ref
    unit(0, 0, 1, 0),       # 2 Amanita muscaria, ref
    unit(1, .1, 0, 0),      # 3 query labelled Perenniporia ohiensis, near Truncospora
    unit(.1, 1, 0, 0),      # 4 query Russula emetica
    unit(.9, 0, .2, 0),     # 5 query Amanita muscaria that looks like Truncospora
]).astype(np.float16)


def rec(oid, species, rows, family="F", vdate="2026-01-01"):
    return Record(oid, species, species.split()[0], family, vdate, "u", list(rows))


REF = [rec("a", "Truncospora ohiensis", [0], "Polyporaceae"),
       rec("b", "Russula emetica", [1], "Russulaceae"),
       rec("c", "Amanita muscaria", [2], "Amanitaceae")]
TEST = [rec("q1", "Perenniporia ohiensis", [3], "Polyporaceae", "2026-09-20"),
        rec("q2", "Russula emetica", [4], "Russulaceae", "2026-09-20"),
        rec("q3", "Amanita muscaria", [5], "Amanitaceae", "2026-09-20")]


def strip_mycomap(report: dict) -> dict:
    out = json.loads(json.dumps(report))
    out.pop("synonymy")
    out["name_equivalence"]["species"].pop("mycomap")
    out["standard_equivalence"]["species"].pop("mycomap")
    return out


def test_held_out_scores_credit_a_current_name_for_a_record_under_an_earlier_one(syn):
    out = evaluate.evaluate(VEC, REF, TEST, name_scores=True, synonymy=syn)
    eq = out["name_equivalence"]["species"]
    assert eq["strict"] == round(1 / 3, 4) and eq["mycomap"] == round(2 / 3, 4)
    std = out["standard_equivalence"]["species"]
    assert std["mycomap"]["top1"] == round(2 / 3, 4)
    assert std["mycomap"]["top3"] == 1.0                     # q3: Amanita muscaria second
    assert std["strict"]["top1"] == round(1 / 3, 4)
    assert out["synonymy"] == syn.cite
    assert "mycomap" not in out["standard_equivalence"]["genus"]


def test_without_a_synonymy_held_out_scores_are_byte_identical_and_no_column_moves(syn):
    plain = evaluate.evaluate(VEC, REF, TEST, name_scores=True)
    text = json.dumps(plain)
    assert "mycomap" not in text and "synonymy" not in text
    with_ = evaluate.evaluate(VEC, REF, TEST, name_scores=True, synonymy=syn)
    # every other number, s.l. and complex included, is the same with the column added
    assert json.dumps(strip_mycomap(with_)) == text
    assert json.dumps(evaluate.evaluate(VEC, REF, TEST)) == json.dumps(
        evaluate.evaluate(VEC, REF, TEST, synonymy=None))


def test_a_comparison_refuses_a_synonymy_without_name_scores(syn):
    with pytest.raises(ValueError, match="name-scores"):
        evaluate.compare(None, ["m1"], synonymy=syn)


def test_mv_compare_synonymy_loads_the_snapshot_and_needs_name_scores(tmp_path, monkeypatch):
    from mycomap_vision import cli, config
    seen = {}
    monkeypatch.setattr(evaluate, "compare",
                        lambda *a, **kw: seen.update(kw) or {"comparison_id": "c"})
    monkeypatch.setattr(evaluate, "format_report", lambda r: "{}")
    monkeypatch.setattr(evaluate, "scoreboard", lambda conn, cid: [])
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "m.sqlite")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    snap = tmp_path / "syn.json"
    snap.write_text(json.dumps(EXPORT), encoding="utf-8")
    cli.main(["compare", "--backbones", "bioclip-2", "--name-scores", "--synonymy", str(snap)])
    assert isinstance(seen["synonymy"], Synonymy)
    assert seen["synonymy"].cite["sha256"] == hashlib.sha256(snap.read_bytes()).hexdigest()
    cli.main(["compare", "--backbones", "bioclip-2", "--name-scores"])
    assert seen["synonymy"] is None
    with pytest.raises(SystemExit, match="name-scores"):
        cli.main(["compare", "--backbones", "bioclip-2", "--synonymy", str(snap)])


# --- fetching ------------------------------------------------------------------------------

class Answer:
    def __init__(self, status=200, body=None, content=None):
        self.status_code = status
        self.content = content if content is not None else json.dumps(body).encode("utf-8")


class FakeHttp:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


NOW = datetime(2026, 12, 10, 1, 2, 3, tzinfo=timezone.utc)


def test_a_fetch_keeps_the_export_with_its_fetch_time_from_one_polite_get(tmp_path):
    from mycomap_vision import config
    path = tmp_path / "state" / org_synonymy.FILE
    http = FakeHttp(Answer(body=EXPORT))
    out = org_synonymy.fetch(path, base_url="https://org.test", http=http, now=NOW)
    assert out["kept"] == "new" and out["names"] == 7
    assert http.calls == [{"url": "https://org.test/api/species/synonymy",
                           "headers": {"User-Agent": config.USER_AGENT,
                                       "Accept": "application/json"},
                           "timeout": org_synonymy.TIMEOUT}]
    kept = json.loads(path.read_text(encoding="utf-8"))
    assert kept["fetchedAt"] == "2026-12-10T01:02:03Z"
    assert kept["generatedAt"] == EXPORT["generatedAt"] and kept["names"] == EXPORT["names"]
    assert [p.name for p in path.parent.iterdir()] == [org_synonymy.FILE]   # no temp file left
    cite = Synonymy.load(path).cite
    assert cite["fetchedAt"] == "2026-12-10T01:02:03Z" and cite["usable"] == 3


@pytest.mark.parametrize("answer, reason", [
    (requests.ConnectionError("refused"), "read failed"),
    (requests.Timeout("slow"), "read failed"),
    (Answer(status=404, body={"error": "not found"}), "HTTP 404"),
    (Answer(content=b"<html>maintenance</html>"), "not JSON"),
    (Answer(body={"error": "x"}), "no names list"),
    (Answer(body={"names": []}), "no names"),
    (Answer(body={"names": [{"earlierName": "A b"}]}), "earlierName and currentNames"),
    (Answer(body={"generatedAt": "x", "names": EXPORT["names"][:3]}), "under half"),
])
def test_an_unusable_answer_keeps_the_held_snapshot_and_says_why(tmp_path, answer, reason):
    path = tmp_path / org_synonymy.FILE
    org_synonymy.fetch(path, base_url="https://org.test", http=FakeHttp(Answer(body=EXPORT)),
                       now=NOW)
    held = path.read_bytes()
    out = org_synonymy.fetch(path, base_url="https://org.test", http=FakeHttp(answer))
    assert out["kept"] == "held" and reason in out["reason"]
    assert out["names"] == 7 and path.read_bytes() == held


def test_half_the_held_names_is_still_taken(tmp_path):
    path = tmp_path / org_synonymy.FILE
    six = {"names": EXPORT["names"][:6]}
    org_synonymy.fetch(path, base_url="https://org.test", http=FakeHttp(Answer(body=six)))
    out = org_synonymy.fetch(path, base_url="https://org.test",
                             http=FakeHttp(Answer(body={"names": EXPORT["names"][:3]})))
    assert out["kept"] == "new" and out["names"] == 3


def test_a_failed_first_fetch_writes_nothing_and_never_raises(tmp_path):
    path = tmp_path / org_synonymy.FILE
    out = org_synonymy.fetch(path, base_url="https://org.test",
                             http=FakeHttp(Answer(status=404, body={})))
    assert out["kept"] == "none" and "HTTP 404" in out["reason"] and not path.exists()


def test_the_snapshot_lives_in_the_release_roots_state_on_the_box(tmp_path, monkeypatch):
    from mycomap_vision import config
    monkeypatch.setattr(config, "RELEASE_ROOT", tmp_path / "root")
    assert org_synonymy.default_path() == tmp_path / "root" / "state" / org_synonymy.FILE
    monkeypatch.setattr(config, "RELEASE_ROOT", None)
    assert org_synonymy.default_path(tmp_path / "data" / "manifest.sqlite") == (
        tmp_path / "data" / org_synonymy.FILE)


def test_mv_fetch_synonymy_reports_what_folds(tmp_path, monkeypatch, capsys):
    from mycomap_vision import cli
    monkeypatch.setattr(org_synonymy.requests, "get", FakeHttp(Answer(body=EXPORT)).get)
    path = tmp_path / "s.json"
    assert cli.main(["fetch-synonymy", "--out", str(path), "--base-url", "https://org.test"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kept"] == "new" and out["one_to_one"]["usable"] == 3
    assert out["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_refetch_of_the_same_names_leaves_the_snapshot_and_its_sha256_alone(tmp_path):
    # Reports cite the file's sha256: a scheduled fetch must not change it while .org's list
    # is the same, even though .org stamps every answer with a new generatedAt.
    path = tmp_path / org_synonymy.FILE
    org_synonymy.fetch(path, base_url="https://org.test", http=FakeHttp(Answer(body=EXPORT)),
                       now=NOW)
    held = path.read_bytes()
    later = {**EXPORT, "generatedAt": "2026-12-10T06:00:00.000Z"}
    out = org_synonymy.fetch(path, base_url="https://org.test", http=FakeHttp(Answer(body=later)))
    assert out["kept"] == "same" and out["names"] == 7
    assert path.read_bytes() == held
    changed = {**EXPORT, "names": EXPORT["names"][:-1]}
    out = org_synonymy.fetch(path, base_url="https://org.test",
                             http=FakeHttp(Answer(body=changed)))
    assert out["kept"] == "new" and path.read_bytes() != held


@pytest.mark.parametrize("setting, base_url, root, hours", [
    (None, "https://mycomap.org", "/srv/vision", 6.0),        # the box, default
    (12.0, "https://mycomap.org", "/srv/vision", 12.0),
    (0.0, "https://mycomap.org", "/srv/vision", None),        # turned off
    (-1.0, "https://mycomap.org", "/srv/vision", None),
    (None, None, "/srv/vision", None),                        # no .org address: never asks
    (None, "https://mycomap.org", None, None),                # a laptop: no release root
])
def test_the_scheduled_fetch_runs_only_on_a_box_with_orgs_address(setting, base_url, root, hours):
    assert org_synonymy.schedule_hours(setting, base_url, root) == hours


def test_the_served_api_fetches_the_synonym_list_on_a_schedule_on_the_box(tmp_path, monkeypatch):
    from mycomap_vision import api, config
    monkeypatch.setenv("MV_ORG_BASE_URL", "https://org.example")
    monkeypatch.setenv("MV_ORG_VISION_KEY", "k" * 64)
    monkeypatch.delenv("MV_LICENSE_REFRESH_HOURS", raising=False)
    monkeypatch.delenv("MV_SYNONYMY_FETCH_HOURS", raising=False)
    started = []
    monkeypatch.setattr(api, "start_background",
                        lambda name, every, *a, **k: started.append((name, every)))
    monkeypatch.setattr(config, "RELEASE_ROOT", None)
    api.create_app(tmp_path / "m.sqlite", web_dist=None, note=lambda m: None)
    assert "mycomap synonymy" not in [n for n, _ in started]          # a laptop never asks
    started.clear()
    monkeypatch.setattr(config, "RELEASE_ROOT", tmp_path / "root")
    api.create_app(tmp_path / "m.sqlite", web_dist=None, note=lambda m: None)
    assert ("mycomap synonymy", 6 * 3600) in started
    started.clear()
    monkeypatch.setenv("MV_SYNONYMY_FETCH_HOURS", "0")
    api.create_app(tmp_path / "m.sqlite", web_dist=None, note=lambda m: None)
    assert "mycomap synonymy" not in [n for n, _ in started]


@pytest.mark.parametrize("result, line", [
    ({"kept": "new", "names": 1212, "generatedAt": "2026-12-10T00:00:00Z"},
     "new snapshot, 1,212 names (generated 2026-12-10T00:00:00Z)"),
    ({"kept": "same", "names": 1212}, "unchanged, 1,212 names"),
    ({"kept": "held", "reason": "mycomap.org answered HTTP 404"},
     "kept the held snapshot: mycomap.org answered HTTP 404"),
    ({"kept": "none", "reason": "read failed: ConnectionError"},
     "kept nothing: read failed: ConnectionError"),
])
def test_each_scheduled_fetch_logs_one_plain_line(result, line):
    assert org_synonymy.summary(result) == line
