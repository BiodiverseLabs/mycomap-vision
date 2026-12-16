"""The silent trial of a cheaper not-a-fungus check (screentrial.py; Steve, 2026-12-14): it logs
what a screen on v2's own base vector would have skipped, and never changes or costs an answer."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_fungusgate import TEST_GATE
from test_v2_serving import (BASE1, BASE2, V1, V2, FineTune, SpyGate, SpyTagger, answer, emb,  # noqa: F401
                             head_25, png_image, server, stable)

from mycomap_vision import screentrial, servedbases
from mycomap_vision.fungusgate import FungusGate, Thresholds

CROSS = f"{V2}={BASE1}"


def screen_file(folder, cut=0.0, base=BASE2):
    FungusGate(**{**TEST_GATE, "thresholds": Thresholds(0.0, cut)}, base=base).save(folder)
    return folder


@pytest.fixture
def trial_on(tmp_path, monkeypatch):
    monkeypatch.setenv(servedbases.CROSS_SETTING, CROSS)
    log = tmp_path / "trial.sqlite"
    monkeypatch.setattr(screentrial, "log_path", lambda: log)

    def on(cut=0.0, **kw):
        monkeypatch.setenv(screentrial.SETTING, str(screen_file(tmp_path / "screen", cut, **kw)))
        return log
    return on


def v2_server(tmp_path, root, verdict="fungus", gate=None, loaded=None):
    return server(tmp_path, root, {BASE1: gate or SpyGate(BASE1, verdict)},
                  [SpyTagger(BASE1), head_25()], loaded=loaded)


def test_every_v2_photo_is_logged_with_todays_verdict_and_the_screens(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=0.0)
    answer(v2_server(tmp_path, emb), V2)
    r = screentrial.report(log)
    assert (r["photos"], r["cleared"], r["flagged"]) == (2, 2, 0)
    assert r["second_pass_ms_mean"] is not None and r["disagreements"] == []


def test_a_photo_todays_gate_flags_and_the_screen_would_skip_is_listed(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=0.0)
    answer(v2_server(tmp_path, emb, verdict="unsure"), V2, reds=(247,))
    r = screentrial.report(log)
    assert r["cleared_but_flagged"] == 1 and r["disagreements"][0]["full_check"] == "unsure"


def test_a_photo_under_the_cut_would_not_have_skipped(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=1.1)
    answer(v2_server(tmp_path, emb, verdict="unsure"), V2, reds=(247,))
    r = screentrial.report(log)
    assert (r["photos"], r["cleared"], r["cleared_but_flagged"]) == (1, 0, 0)


def test_the_trial_changes_no_answer_and_skips_no_second_pass(emb, tmp_path, trial_on, monkeypatch):  # noqa: F811
    off_gate, on_gate, loaded = SpyGate(BASE1, "unsure"), SpyGate(BASE1, "unsure"), {}
    without = stable(answer(v2_server(tmp_path, emb, gate=off_gate), V2))
    trial_on(cut=0.0)
    with_it = stable(answer(v2_server(tmp_path, emb, gate=on_gate, loaded=loaded), V2))
    assert with_it == without
    assert len(on_gate.read) == 2 and loaded[V1].forks == 2      # every photo still checked


def test_v1_photos_are_not_logged(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=0.0)
    answer(v2_server(tmp_path, emb), V1)
    assert screentrial.report(log)["photos"] == 0


def test_a_failing_log_never_costs_an_answer_and_the_trial_stops_itself(emb, tmp_path, trial_on):  # noqa: F811
    trial_on(cut=0.0)
    client = v2_server(tmp_path, emb)
    client.app.state.screen_trial.conn.close()
    for _ in range(4):
        assert answer(client, V2)["gate"]["verdict"] == "fungus"
    s = client.app.state.screen_trial.state()
    assert s["stopped"] and s["failed"] == screentrial.GIVE_UP_AFTER


def test_a_missing_screen_file_leaves_the_server_answering_with_no_trial(
        emb, tmp_path, trial_on, monkeypatch):  # noqa: F811
    monkeypatch.setenv(servedbases.CROSS_SETTING, CROSS)
    monkeypatch.setenv(screentrial.SETTING, str(tmp_path / "nowhere"))
    client = v2_server(tmp_path, emb)
    assert client.app.state.screen_trial is None
    assert answer(client, V2)["gate"]["verdict"] == "fungus"


def test_without_the_setting_nothing_is_written(emb, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv(servedbases.CROSS_SETTING, CROSS)
    monkeypatch.delenv(screentrial.SETTING, raising=False)
    monkeypatch.setattr(screentrial, "log_path", lambda: tmp_path / "trial.sqlite")
    answer(v2_server(tmp_path, emb), V2)
    assert not (tmp_path / "trial.sqlite").exists()


def test_the_public_health_says_nothing_of_the_trial(emb, tmp_path, trial_on):  # noqa: F811
    trial_on(cut=0.0)
    assert "gate_screen" not in v2_server(tmp_path, emb).get("/api/health").json()


# --- MV_GATE_SCREEN: a cleared photo skips the second pass (Steve, 2026-12-15) --------------

@pytest.fixture
def skip_on(trial_on, tmp_path, monkeypatch):
    def on(cut=0.0, check=10**12, **kw):           # a check this rare never lands on a test photo
        log = trial_on(cut, **kw)
        monkeypatch.delenv(screentrial.SETTING)
        monkeypatch.setenv(screentrial.SKIP_SETTING, str(tmp_path / "screen"))
        monkeypatch.setenv(screentrial.CHECK_SETTING, str(check))
        return log
    return on


def test_a_cleared_photo_is_a_fungus_and_skips_the_second_pass(emb, tmp_path, skip_on):  # noqa: F811
    log, gate, loaded = skip_on(cut=0.0), SpyGate(BASE1, "unsure"), {}
    r = answer(v2_server(tmp_path, emb, gate=gate, loaded=loaded), V2)
    assert r["gate"]["verdict"] == "fungus"                 # the full check would say unsure
    assert all(0 <= p["p_fungus"] <= 1 for p in r["gate"]["photos"])
    assert gate.read == [] and V1 not in loaded             # v1's tower was never touched
    rep = screentrial.report(log)
    assert (rep["photos"], rep["cleared"], rep["skipped"]) == (2, 2, 2)
    assert (rep["cleared_and_checked"], rep["flagged"], rep["cleared_but_flagged"]) == (0, 0, 0)


def test_a_skipped_photo_answers_in_the_same_form_as_a_checked_one(emb, tmp_path, skip_on, monkeypatch):  # noqa: F811
    skip_on(cut=0.0)
    skipped = stable(answer(v2_server(tmp_path, emb), V2))
    monkeypatch.delenv(screentrial.SKIP_SETTING)
    checked = stable(answer(v2_server(tmp_path, emb), V2))

    def without_p(r):                                       # the two checks' own numbers differ
        if isinstance(r, dict):
            return {k: without_p(v) for k, v in r.items() if k != "p_fungus"}
        return [without_p(v) for v in r] if isinstance(r, list) else r
    assert without_p(skipped) == without_p(checked)


def test_a_photo_the_screen_does_not_clear_gets_the_full_check(emb, tmp_path, skip_on):  # noqa: F811
    log, gate = skip_on(cut=1.1), SpyGate(BASE1, "unsure")
    r = answer(v2_server(tmp_path, emb, gate=gate), V2)
    assert r["gate"]["verdict"] == "unsure" and len(gate.read) == 2
    assert screentrial.report(log)["skipped"] == 0


def test_a_cleared_photo_picked_for_checking_is_answered_by_the_full_check(emb, tmp_path, skip_on):  # noqa: F811
    log, gate = skip_on(cut=0.0, check=1), SpyGate(BASE1, "unsure")
    r = answer(v2_server(tmp_path, emb, gate=gate), V2)
    assert r["gate"]["verdict"] == "unsure" and len(gate.read) == 2
    rep = screentrial.report(log)
    assert (rep["skipped"], rep["cleared_and_checked"], rep["cleared_but_flagged"]) == (0, 2, 2)


def screen_at(tmp_path, cut=0.0, **kw):
    return screentrial.ScreenTrial(FungusGate.load(screen_file(tmp_path / "s", cut)),
                                   tmp_path / "t.sqlite", note=lambda m: None, **kw)


def test_about_1_cleared_photo_in_20_is_checked_and_always_the_same_ones(tmp_path):
    t = screen_at(tmp_path, skipping=True)
    vecs = np.random.default_rng(0).normal(size=(4000, 8)).astype(np.float32)
    first = [t.skips(1.0, v) for v in vecs]
    assert 150 <= first.count(False) <= 250                 # 1 in 20 of 4,000 is 200
    assert [t.skips(1.0, v) for v in vecs] == first


def test_the_logs_only_setting_never_skips(tmp_path):
    assert not screen_at(tmp_path, check_every=10**12).skips(1.0, np.ones(8, np.float32))


def test_v1_photos_are_never_screened(emb, tmp_path, skip_on):  # noqa: F811
    log, gate = skip_on(cut=0.0), SpyGate(BASE1, "unsure")
    assert answer(v2_server(tmp_path, emb, gate=gate), V1)["gate"]["verdict"] == "unsure"
    assert screentrial.report(log)["photos"] == 0


def test_a_screen_that_cannot_score_gives_every_photo_the_full_check(emb, tmp_path, skip_on, monkeypatch):  # noqa: F811
    skip_on(cut=0.0)
    gate = SpyGate(BASE1, "unsure")
    client = v2_server(tmp_path, emb, gate=gate)
    trial = client.app.state.screen_trial

    class Broken:
        def p_fungus(self, v):
            return np.array([np.nan])
    trial.screen = Broken()
    for _ in range(4):
        assert answer(client, V2)["gate"]["verdict"] == "unsure"
    assert len(gate.read) == 8
    assert trial.stopped and not trial.state()["skipping"]


def test_a_log_that_stops_working_stops_the_skipping(emb, tmp_path, skip_on):  # noqa: F811
    # Without rows nobody would see what the screen lets through.
    skip_on(cut=0.0)
    gate = SpyGate(BASE1, "unsure")
    client = v2_server(tmp_path, emb, gate=gate)
    client.app.state.screen_trial.conn.close()
    for _ in range(4):
        answer(client, V2)
    assert client.app.state.screen_trial.stopped and len(gate.read) == 3     # photos 6, 7, 8


@pytest.mark.parametrize("check", ["0", "-3", "often"])
def test_a_bad_check_rate_turns_skipping_off(emb, tmp_path, skip_on, check):  # noqa: F811
    skip_on(cut=0.0, check=check)
    gate = SpyGate(BASE1, "unsure")
    client = v2_server(tmp_path, emb, gate=gate)
    assert client.app.state.screen_trial is None
    assert answer(client, V2)["gate"]["verdict"] == "unsure" and len(gate.read) == 2


def rows(tmp_path, checked, flagged, skipped=100):
    now = [1_000_000.0]
    t = screen_at(tmp_path, skipping=True, clock=lambda: now[0])
    for i in range(checked):
        t.record(V2, 1.0, {"verdict": "unsure" if i < flagged else "fungus", "p_fungus": 0.5}, 900)
    for _ in range(skipped):
        t.record(V2, 1.0)
    return tmp_path / "t.sqlite", now[0]


def test_the_nightly_line_warns_only_when_the_full_check_flags_too_many_cleared_photos(tmp_path):
    for name, checked, flagged, warns in (("a", 100, 5, True), ("b", 100, 4, False),
                                          ("c", 600, 5, False)):
        (tmp_path / name).mkdir()
        line = screentrial.night_line(*rows(tmp_path / name, checked, flagged))
        assert ("WARNING" in line) is warns, line
        assert f"of {checked} cleared photos that got it, it flagged {flagged}" in line


def test_the_nightly_line_reads_the_last_30_days_only(tmp_path):
    path, now = rows(tmp_path, 10, 0)
    assert screentrial.night_line(path, now + 31 * 86400) is None


def test_skipping_marks_v2s_kept_answers_not_current_and_logging_does_not(
        emb, tmp_path, trial_on, skip_on, monkeypatch):  # noqa: F811
    from mycomap_vision import answercache
    real, marks = answercache.answers_version, []

    def spy(release, index_version):
        marks.append([p for p in index_version if "gate-screen" in str(p)])
        return real(release, index_version)
    monkeypatch.setattr(answercache, "answers_version", spy)

    def marks_after(backbone):
        marks.clear()
        client = v2_server(tmp_path, emb)
        answer(client, backbone)
        assert client.app.state.identify_log.flush()
        assert marks                                        # a version was worked out
        return {p for m in marks for p in m}
    trial_on(cut=0.0)
    assert marks_after(V2) == set()
    skip_on(cut=0.0, check=20)
    assert marks_after(V1) == set()
    [mark] = marks_after(V2)
    assert mark.startswith("gate-screen:") and mark.endswith("/20")


# --- the second pass gives the base vector alone -----------------------------------------

class BaseOnly(FineTune):
    def encode_base(self, images):
        self.alone = getattr(self, "alone", 0) + 1
        return super().encode_with_base(images)[1]


def test_the_second_pass_takes_the_base_vector_alone_where_the_tower_gives_it(
        emb, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv(servedbases.CROSS_SETTING, CROSS)
    import test_v2_serving
    monkeypatch.setattr(test_v2_serving, "FineTune", BaseOnly)
    g, loaded = SpyGate(BASE1), {}
    answer(server(tmp_path, emb, {BASE1: g}, [SpyTagger(BASE1), head_25()], loaded=loaded), V2,
           reds=(247,))
    assert loaded[V1].alone == 1
    assert np.allclose(g.read, FineTune(V1, BASE1).encode_with_base([png_image(247)])[1])
