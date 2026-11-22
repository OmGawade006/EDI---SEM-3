"""NLQ endpoints and execution over a synthetic index (real keyword parser and real execution; LLM mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import SecretStr

from app.api.nlq_schemas import NLQSearchResponse
from app.data.labels import BEN19
from app.nlq import llm as llm_mod
from app.nlq.execute import execute_plan
from app.nlq.schema import LLMPlan, QueryPlan
from test_api_engine import _activate, _client, built  # noqa: F401  (module fixture + helpers)

API = "/api/v1"


@pytest.fixture
def client(built):  # noqa: F811
    fs, settings, cat, _ = built
    _activate(settings)
    c, state = _client(settings, cat)
    state.settings = settings.model_copy(update={"anthropic_api_key": None})
    yield c, state, fs
    c.__exit__(None, None, None)


def _search(c, **plan):
    return c.post(f"{API}/nlq/search", json={"plan": plan})


def test_parse_keyword_fallback_reports_reason(client):
    c, _, _ = client
    r = c.post(f"{API}/nlq/parse", json={"text": "summer cropland near rivers, SAR"})
    assert r.status_code == 200
    j = r.json()
    assert j["parser"] == "keyword" and j["target_modality"] == "s1" and j["season"] == ["summer"]
    assert j["include_classes"] == ["Arable land", "Inland waters"]
    assert "not configured" in j["fallback_reason"]
    assert "sk-" not in r.text and "api_key" not in j


def test_parse_validates_text_length_and_extras(client):
    c, _, _ = client
    assert c.post(f"{API}/nlq/parse", json={"text": ""}).status_code == 422
    assert c.post(f"{API}/nlq/parse", json={"text": "x" * 301}).status_code == 422
    assert c.post(f"{API}/nlq/parse", json={"text": "ok", "extra": 1}).status_code == 422
    assert c.post(f"{API}/nlq/parse", json={"text": "x" * 300}).status_code == 200


def test_parse_uses_mocked_llm_when_configured(client, monkeypatch):
    c, state, _ = client
    state.settings = state.settings.model_copy(update={"anthropic_api_key": SecretStr("sk-ant-test-xyz")})
    mock = MagicMock()
    mock.beta.messages.parse.return_value = SimpleNamespace(
        stop_reason="end_turn", parsed_output=LLMPlan(include_classes=["Pastures"], summary="pastures"))
    monkeypatch.setattr(llm_mod, "make_client", lambda s: mock)
    j = c.post(f"{API}/nlq/parse", json={"text": "grazing land"}).json()
    assert j["parser"] == "llm" and j["include_classes"] == ["Pastures"] and j["fallback_reason"] is None
    assert "sk-ant" not in str(j)
    mock.beta.messages.parse.assert_called_once()


def test_label_search_ranks_by_predicted_probability(client):
    c, state, fs = client
    eng = state.get_engine()
    cls = BEN19.index("Pastures")
    r = _search(c, include_classes=["Pastures"], target_modality="s2", top_k=8)
    assert r.status_code == 200
    j = r.json()
    NLQSearchResponse.model_validate(j)
    res = j["results"]
    assert len(res) == 8 and [x["rank"] for x in res] == list(range(1, 9))
    assert all(x["modality"] == "s2" for x in res)
    probs = [eng.label_probs["s2"][eng.pos["s2"][x["patch_id"]], cls] for x in res]
    assert probs == sorted(probs, reverse=True)
    assert [x["scores"]["similarity"] for x in res] == pytest.approx(probs, abs=1e-6)
    top_possible = np.sort(eng.label_probs["s2"][:, cls])[::-1][:8]
    assert probs == pytest.approx(list(top_possible), abs=1e-6)
    x = res[0]
    assert x["confidence"] is None and x["scores"]["semantic"] is None and x["evidence"]["predicted_query_labels"] is None
    assert x["explanation"].startswith("Model predicts") and "Pastures" in x["explanation"]
    assert j["n_candidates"] == len(eng.ids["s2"])
    assert [s["name"] for s in j["trace"]["stages"]] == ["plan", "filter", "rank", "explain"]
    assert j["index"]["version"] == "v_api"


def test_season_filter_and_modality_default_and_s1(client):
    c, state, _ = client
    eng = state.get_engine()
    j = _search(c, include_classes=["Pastures"], season=["summer"], target_modality="s1", top_k=50).json()
    assert j["results"] and all(x["modality"] == "s1" for x in j["results"])
    cat = state.catalog
    assert all(cat.get(x["patch_id"])["season"] == "summer" for x in j["results"])
    n_summer = sum(1 for r in eng.meta["s1"]["rows"] if r["season"] == "summer")
    assert j["n_candidates"] == n_summer
    assert _search(c, include_classes=["Pastures"]).json()["results"][0]["modality"] == "s2"  # default s2


def test_region_filter(client):
    c, state, _ = client
    box = dict(name="box", lat_min=40.0, lat_max=40.6, lon_min=10.0, lon_max=14.0)
    j = _search(c, include_classes=["Pastures"], region=box, top_k=50).json()
    assert j["results"]
    assert all(40.0 <= x["lat"] <= 40.6 and 10.0 <= x["lon"] <= 14.0 for x in j["results"])
    empty = _search(c, include_classes=["Pastures"],
                    region=dict(name="far", lat_min=60.0, lat_max=61.0, lon_min=25.0, lon_max=26.0)).json()
    assert empty["results"] == [] and empty["n_candidates"] == 0


def test_exclude_class_hard_filter_and_penalty(client):
    c, state, _ = client
    eng = state.get_engine()
    inc, exc = BEN19.index("Pastures"), BEN19.index("Mixed forest")
    j = _search(c, include_classes=["Pastures"], exclude_classes=["Mixed forest"], top_k=50).json()
    pr = eng.label_probs["s2"]
    for x in j["results"]:
        g = eng.pos["s2"][x["patch_id"]]
        assert pr[g, exc] <= 0.5
        assert x["scores"]["similarity"] == pytest.approx(pr[g, inc] - pr[g, exc], abs=1e-6)
    assert j["n_candidates"] == int((pr[:, exc] <= 0.5).sum())


def test_similar_to_patch_uses_engine(client):
    c, state, fs = client
    pid = fs.patch_ids[10]
    j = _search(c, similar_to_patch_id=pid, target_modality="s2", top_k=5).json()
    assert 1 <= len(j["results"]) <= 5 and all(x["patch_id"] != pid or x["modality"] == "s2" for x in j["results"])
    assert all(x["confidence"] is not None for x in j["results"])  # image-retrieval cards keep their confidence
    assert [x["rank"] for x in j["results"]] == list(range(1, len(j["results"]) + 1))
    # S1 id of the same patch is resolved to the same patch
    j2 = _search(c, similar_to_patch_id="S1_" + pid, target_modality="s2", top_k=5).json()
    assert j2["results"]
    # season refinement
    j3 = _search(c, similar_to_patch_id=pid, target_modality="s2", season=["winter"], top_k=5).json()
    assert all(state.catalog.get(x["patch_id"])["season"] == "winter" for x in j3["results"])


def test_errors(client):
    c, _, _ = client
    r = _search(c)  # nothing to search for
    assert r.status_code == 422 and r.json()["error"]["code"] == "NLQ_NO_CRITERIA"
    r = _search(c, similar_to_patch_id="NOPE")
    assert r.status_code == 404 and r.json()["error"]["code"] == "PATCH_NOT_FOUND"
    assert _search(c, include_classes=["Spaceport"]).status_code == 422
    assert _search(c, include_classes=["Pastures"], top_k=51).status_code == 422
    assert _search(c, include_classes=["Pastures"], region=dict(name="x", lat_min=0, lat_max=1, lon_min=0, lon_max=1)).status_code == 422
    assert c.post(f"{API}/nlq/search", json={"plan": {}, "extra": 1}).status_code == 422


def test_no_index_gives_503(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from test_train_helpers import fresh_settings

    with TestClient(create_app(fresh_settings(tmp_path))) as c:
        r = c.post(f"{API}/nlq/search", json={"plan": {"include_classes": ["Pastures"]}})
        assert r.status_code == 503 and r.json()["error"]["code"] == "INDEX_NOT_BUILT"
        # parsing still works without an index
        assert c.post(f"{API}/nlq/parse", json={"text": "lakes"}).status_code == 200


def test_metadata_reports_nl_query_component(client):
    c, _, _ = client
    comp = {x["id"]: x for x in c.get(f"{API}/metadata").json()["components"]}["nl_query"]
    assert comp["status"] == "available"
    assert comp["note"] == "keyword parser always; LLM not configured"


def test_execute_plan_directly_matches_endpoint(client):
    c, state, _ = client
    plan = QueryPlan(include_classes=["Pastures"], top_k=3)
    direct = execute_plan(state.get_engine(), plan)
    viaapi = _search(c, include_classes=["Pastures"], top_k=3).json()
    assert [r["patch_id"] for r in direct["results"]] == [r["patch_id"] for r in viaapi["results"]]
    only_test = execute_plan(state.get_engine(), plan, split="test")
    assert all(state.catalog.get(r["patch_id"])["split"] == "test" for r in only_test["results"])
