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
    assert (r["photos"], r["would_skip"], r["flagged_today"]) == (2, 2, 0)
    assert r["second_pass_ms_mean"] is not None and r["disagreements"] == []


def test_a_photo_todays_gate_flags_and_the_screen_would_skip_is_listed(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=0.0)
    answer(v2_server(tmp_path, emb, verdict="unsure"), V2, reds=(247,))
    r = screentrial.report(log)
    assert r["skipped_but_flagged_today"] == 1 and r["disagreements"][0]["today"] == "unsure"


def test_a_photo_under_the_cut_would_not_have_skipped(emb, tmp_path, trial_on):  # noqa: F811
    log = trial_on(cut=1.1)
    answer(v2_server(tmp_path, emb, verdict="unsure"), V2, reds=(247,))
    r = screentrial.report(log)
    assert (r["photos"], r["would_skip"], r["skipped_but_flagged_today"]) == (1, 0, 0)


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
    assert "gate_screen_trial" not in v2_server(tmp_path, emb).get("/api/health").json()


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
