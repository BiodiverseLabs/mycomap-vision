"""The nightly advance predictions are retired (Steve, 2026-12-15): a night reads only the
green records and predicts nothing, and the predictions saved before then are still reported."""

import json
import time

from fastapi.testclient import TestClient
from test_api import open_limits
from test_models_and_scoreboard import Const
from test_nightly import QUIET, RID, FakeOutside, box, night, row, seed_rows  # noqa: F401

from mycomap_vision import manifest, nightly, prospective
from mycomap_vision.api import create_app


def save_prediction(conn, oid, name="A x"):
    """One saved before the retirement."""
    conn.executescript(prospective.SCHEMA)
    result = {"species": [{"name": name, "confidence": 0.9}], "genus": [], "family": []}
    with conn:
        conn.execute("insert into predictions (observation_id, backbone, method, predicted_at, "
                     "result_json) values (?, 'm1', 'nearest', '2026-10-07T07:05:00+00:00', ?)",
                     (str(oid), json.dumps(result)))


def saved(layer):
    conn = manifest.connect(layer.manifest)
    conn.executescript(prospective.SCHEMA)
    try:
        return conn.execute("select count(*) from predictions").fetchone()[0]
    finally:
        conn.close()


def test_a_night_on_the_server_predicts_nothing_even_with_the_old_setting(box, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MV_NIGHTLY_PREDICT", "300")        # left in a vision.env: ignored
    layer = nightly.prepare(box, **QUIET)
    notes = []
    client = TestClient(create_app(
        layer.manifest, box / "releases" / RID / "embeddings",
        backbone_loader=lambda name: Const(name), limits=open_limits(), background=False,
        layer=layer, nightly_fetch=lambda: (seed_rows() + [row(300, "C z")], "g"),
        nightly_steps=FakeOutside({300: 130}).steps(),
        nightly_settings=nightly.Settings.from_env(), preload=["m1/nearest"],
        note=notes.append))
    for _ in range(200):
        if client.get("/api/health").json()["preload"]["state"] != "loading":
            break
        time.sleep(0.05)
    report = client.app.state.run_nightly()
    assert report["ok"] and report["records"]["new"] == 1
    assert "predictions" not in report and "early_answers" in report
    assert "predicted" not in client.get("/api/health").json()["nightly"]["changed"]
    assert not any("advance prediction" in n for n in notes)
    assert saved(layer) == 0


def test_a_prediction_saved_before_the_retirement_is_kept_and_still_reported(box):  # noqa: F811
    layer = nightly.prepare(box, **QUIET)
    conn = manifest.connect(layer.manifest)
    save_prediction(conn, 400)
    conn.close()
    night(layer, seed_rows() + [row(400, "A x")], FakeOutside({400: 200}))
    assert saved(layer) == 1
    conn = manifest.connect(layer.manifest)
    [scored] = prospective.report(conn, sealed_after=None)   # turned green today: past the seal
    conn.close()
    assert (scored["predicted"], scored["resolved"], scored["species_top1"]) == (1, 1, 1.0)
