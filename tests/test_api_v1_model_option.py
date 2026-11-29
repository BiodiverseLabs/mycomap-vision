"""API v1's model option (Steve, 2026-11-29: "lets make the option live on the site"): a
request names a model by its public id, "v1" or "v2", never a backbone id, and
GET /api/v1/models lists every model the credential may name, with that id. Which models
API v1 offers stays MV_API_V1_BACKBONES: unset, v2 is refused as before.
Synthetic models only (test_v2_beta_prefixes: V2 is a stand-in under v2's id)."""

from test_api_v1_identify import DEV_KEY, SERVER_KEY, bearer, identify
from test_v2_beta_prefixes import V1, V2, Log
from test_v2_site_default import backbones, server

from mycomap_vision import apiv1, identifylog as il

SERVER = bearer(SERVER_KEY)
DEV = bearer(DEV_KEY)
# A v1-like id, so it carries the public label "MycoMap Vision v1" (apiv1.model_label).
V1_LABELLED = "bioclip-2-336-ft-20261018-171420"
BOTH = dict(default=V1, api_v1={V1, V2})


def test_a_model_is_named_by_its_public_version_never_a_backbone_id():
    assert apiv1.public_model_id(V2) == "v2"
    assert apiv1.public_model_id(V1_LABELLED) == "v1"
    assert apiv1.public_model_id("bioclip-2-336-ft-20261020-173106") == "v1-open"
    assert apiv1.public_model_id("bioclip-2-ft-20261014-003539") == "v0-open"
    assert apiv1.public_model_id(V1) is None, "a model without a public label has no id"
    assert apiv1.public_model_id(None) is None


def test_with_v2_let_through_a_developer_key_gets_v2_by_naming_v2(conn, tmp_path):
    log = Log()
    client = server(conn, tmp_path, **BOTH, log=log)
    res = identify(client, DEV, model="v2")
    assert res.status_code == 200, res.text
    assert res.json()["model"]["label"] == "MycoMap Vision v2 (beta)"
    assert identify(client, DEV, model="V2").status_code == 200, "the id is read without case"
    assert backbones(log, il.V1_IDENTIFY) == {V2}


def test_naming_no_model_still_gets_the_default_v1(conn, tmp_path):
    log = Log()
    client = server(conn, tmp_path, **BOTH, log=log)
    res = identify(client, DEV)
    assert res.status_code == 200, res.text
    assert "v2" not in res.json()["model"].get("label", "")
    assert backbones(log, il.V1_IDENTIFY) == {V1}


def test_v2_by_id_works_for_an_observation_too(conn, tmp_path):
    client = server(conn, tmp_path, **BOTH)
    res = client.post("/api/v1/identify/inat/555", json={"model": "v2"}, headers=DEV)
    assert res.status_code == 200, res.text
    assert res.json()["model"]["label"] == "MycoMap Vision v2 (beta)"


def test_while_api_v1_offers_only_the_default_naming_v2_is_refused_without_naming_anything(
        conn, tmp_path):
    client = server(conn, tmp_path, default=V1, api_v1=None)
    for res in (identify(client, DEV, model="v2"), identify(client, SERVER, model="v2"),
                client.post("/api/v1/identify/inat/555", json={"model": "v2"}, headers=DEV)):
        assert res.status_code == 400, res.text
        assert res.json()["code"] == "model_not_offered"
        assert "bioclip" not in res.text and V2 not in res.text


def test_an_unknown_id_is_a_bad_request(conn, tmp_path):
    client = server(conn, tmp_path, **BOTH)
    res = identify(client, DEV, model="v9")
    assert res.status_code == 400 and res.json()["code"] == "bad_request", res.text


def test_the_models_list_shows_v2_with_its_id_once_it_is_let_through(conn, tmp_path):
    client = server(conn, tmp_path, **BOTH)
    doc = client.get("/api/v1/models", headers=DEV).json()
    assert [m["default"] for m in doc["models"]] == [True, False]
    v2 = doc["models"][1]
    assert v2["id"] == "v2" and v2["label"] == "MycoMap Vision v2 (beta)"
    assert v2["version"] is None and v2["data"] is None, "never the v1 card on v2"
    assert "bioclip" not in client.get("/api/v1/models", headers=DEV).text


def test_the_models_list_shows_only_the_default_while_v2_stays_on_the_site(conn, tmp_path):
    client = server(conn, tmp_path, default=V1, api_v1=None)
    doc = client.get("/api/v1/models", headers=DEV).json()
    assert len(doc["models"]) == 1 and doc["models"][0]["default"] is True


def test_the_api_docs_show_the_model_option_on_every_request_that_takes_it():
    """vision.mycomap.org/api-docs and mycomap.org's "MycoMap Vision API" tab read this one
    outline (apidocs.py), so both show the option."""
    from mycomap_vision import apidocs
    doc = apidocs.outline({k: True for k in ("identify", "sessions", "by_observation",
                                             "taxon_counts", "usage", "models")})
    eps = {(e["method"], e["path"]): e for e in apidocs.endpoints(doc)}
    for key in (("POST", "/identify"), ("POST", "/identify/inat/{observation_id}"),
                ("POST", "/identify/mo/{observation_id}"), ("POST", "/sessions")):
        names = [f[0] for f in eps[key].get("fields", [])]
        assert "model" in names, key
    models = eps[("GET", "/models")]
    assert '"id": "v2"' in models["response"] and '"id": "v1"' in models["response"]
    text = str(doc)
    assert "There is one model" not in text
    assert "bioclip" not in text.lower(), "the docs never name a backbone"
