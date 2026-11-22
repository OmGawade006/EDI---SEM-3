"""API wiring of the retrieval engine and GET /evaluation, over a synthetic index (no real data)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.schemas import SearchResponse
from app.evaluation import report as R
from app.main import create_app
from app.retrieval.builder import build_index_dir
from app.training.runs import embed_all, frozen_embeddings, load_run, run_path
from app.training.trainer import TrainConfig, train_heads
from test_train_helpers import fresh_settings, make_catalog, make_feature_set

API = "/api/v1"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    fs = make_feature_set(n=100)
    settings = fresh_settings(tmp_path_factory.mktemp("apieng"))
    out = run_path(settings, "r0")
    train_heads(fs, TrainConfig(encoder="synth", epochs=3, lr=2e-3, batch_size=32, patience=5), out,
                extra_config={"run_id": "r0"})
    model, _ = load_run(settings, "r0")
    emb, probs = embed_all(model, fs)
    report, bundle, verifier = R.build_report(fs=fs, run_id="r0", frozen_emb=frozen_embeddings(fs),
                                              heads=(emb, probs), n_boot=10)
    eval_out = settings.artifacts_dir / "eval" / "r0"
    eval_out.mkdir(parents=True)
    (eval_out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    bundle.save(eval_out / "confidence.json")
    build_index_dir(settings, fs, emb, probs, version="v_api", run_id="r0", embedding="heads", backend="numpy",
                    verification_weight=verifier["weight"], confidence_path=eval_out / "confidence.json",
                    heads_path=out / "heads.pt", eval_id="r0", activate=False)
    return fs, settings, make_catalog(fs), report


def _client(settings, cat):
    """TestClient whose state uses the synthetic catalog (the lifespan finds no dataset)."""
    c = TestClient(create_app(settings))
    c.__enter__()
    state = c.app.state.edi
    state.catalog, state.catalog_error = cat, None
    state.engine_recheck_s = 0.0
    return c, state


def _activate(settings, version="v_api"):
    (settings.artifacts_dir / "index" / "active.json").write_text(json.dumps({"version": version}), encoding="utf-8")


def _body(fs, **over):
    body = {"query": {"patch_id": fs.patch_ids[10], "modality": "s1"}, "target_modality": "s2", "top_k": 5}
    body.update(over)
    return body


def test_search_uses_engine_when_index_exists(built):
    fs, settings, cat, _ = built
    idx_active = settings.artifacts_dir / "index" / "active.json"
    idx_active.unlink(missing_ok=True)
    c, state = _client(settings, cat)
    try:
        # no active.json: the newest manifest wins, so the index is picked up
        r = c.post(f"{API}/retrieval/search", json=_body(fs))
        assert r.status_code == 200, r.text
        SearchResponse.model_validate(r.json())
        assert r.json()["index"]["version"] == "v_api" and len(r.json()["results"]) == 5
    finally:
        c.__exit__(None, None, None)


def test_search_503_without_index(tmp_path):
    fs = make_feature_set(n=20)
    settings = fresh_settings(tmp_path)
    c, state = _client(settings, make_catalog(fs))
    try:
        r = c.post(f"{API}/retrieval/search", json=_body(fs))
        assert r.status_code == 503 and r.json()["error"]["code"] == "INDEX_NOT_BUILT"
        stages = r.json()["error"]["detail"]["trace"]["stages"]
        assert stages[0]["status"] == "executed" and all(s["status"] == "skipped" for s in stages[1:])
        assert c.get(f"{API}/evaluation").json()["available"] is False
    finally:
        c.__exit__(None, None, None)


def test_search_passes_filters_options_and_errors(built):
    fs, settings, cat, _ = built
    _activate(settings)
    c, _ = _client(settings, cat)
    try:
        pid = fs.patch_ids[10]
        r = c.post(f"{API}/retrieval/search", json=_body(fs, options={"semantic_verification": False, "explain": False},
                                                          filters={"exclude_same_location": False}, top_k=50))
        assert r.status_code == 200
        out = r.json()
        assert pid in {x["patch_id"] for x in out["results"]}  # exact pair visible when exclusion is off
        st = {s["name"]: s["status"] for s in out["trace"]["stages"]}
        assert st["verify"] == "skipped" and st["explain"] == "skipped" and st["retrieve"] == "executed"
        # patch 0 has no S2 features -> engine error is surfaced in the envelope
        bad = c.post(f"{API}/retrieval/search", json={"query": {"patch_id": fs.patch_ids[0], "modality": "s2"},
                                                      "target_modality": "s1"})
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "QUERY_MODALITY_UNAVAILABLE"
        # unknown patch is still a 404 from the catalog check
        nf = c.post(f"{API}/retrieval/search", json={"query": {"patch_id": "nope", "modality": "s1"},
                                                     "target_modality": "s2"})
        assert nf.status_code == 404 and nf.json()["error"]["code"] == "PATCH_NOT_FOUND"
        # validation errors are unchanged
        assert c.post(f"{API}/retrieval/search", json=_body(fs, top_k=0)).status_code == 422
    finally:
        c.__exit__(None, None, None)


def test_metadata_statuses_and_modes_follow_artifacts(built):
    fs, settings, cat, _ = built
    _activate(settings)
    c, _ = _client(settings, cat)
    try:
        m = c.get(f"{API}/metadata").json()
        comps = {x["id"]: x for x in m["components"]}
        for cid in ("encoder", "index", "semantic_verifier", "confidence", "explainer", "reranker"):
            assert comps[cid]["status"] == "available", (cid, comps[cid])
        assert "v_api" in comps["index"]["note"]
        assert len(m["retrieval_modes"]) == 4
        assert all(x["supported"] and x["reason"] is None for x in m["retrieval_modes"])
    finally:
        c.__exit__(None, None, None)


def test_encoder_available_from_features_without_index(tmp_path):
    fs = make_feature_set(n=20)
    settings = fresh_settings(tmp_path)
    feat = settings.artifacts_dir / "features" / "croma_base"
    feat.mkdir(parents=True)
    (feat / "meta.json").write_text(json.dumps({"valid_s1": 20, "valid_s2": 19}), encoding="utf-8")
    c, _ = _client(settings, make_catalog(fs))
    try:
        m = c.get(f"{API}/metadata").json()
        comps = {x["id"]: x for x in m["components"]}
        assert comps["encoder"]["status"] == "available" and "croma_base" in comps["encoder"]["note"]
        assert comps["index"]["status"] == "not_built" and comps["reranker"]["status"] == "not_built"
        assert not any(x["supported"] for x in m["retrieval_modes"])
    finally:
        c.__exit__(None, None, None)


def test_evaluation_endpoint_passes_report_through(built):
    fs, settings, cat, report = built
    _activate(settings)
    c, _ = _client(settings, cat)
    try:
        r = c.get(f"{API}/evaluation")
        assert r.status_code == 200
        body = r.json()
        assert body["available"] is True and body["run_id"] == "r0" and body["encoder"] == "synth"
        assert body["hardware"] == report["hardware"]
        assert len(body["modes"]) == 4 and [a["id"] for a in body["ablation"]] == ["A", "B", "C"]
        m0 = body["modes"][0]
        assert set(m0["metrics"]["map@10"]) == {"value", "ci_low", "ci_high"}
        assert body["modes"][1]["metrics"]["pair_recall@10"]["value"] == report["modes"][1]["metrics"]["pair_recall@10"]["value"]
        assert body["confidence"]["ece"] == report["confidence"]["ece"]
        assert "latency" in body  # extra keys survive
    finally:
        c.__exit__(None, None, None)


def test_evaluation_picks_manifest_eval_then_newest(built, tmp_path):
    from app.services.evaluation import find_report_path

    fs, settings, cat, _ = built
    _activate(settings)
    assert find_report_path(settings).parent.name == "r0"  # manifest eval_id
    # a manifest-less settings dir with two reports -> newest wins
    s2 = fresh_settings(tmp_path)
    for i, name in enumerate(("old", "new")):
        d = s2.artifacts_dir / "eval" / name
        d.mkdir(parents=True)
        (d / "report.json").write_text(json.dumps({"available": True, "run_id": name}), encoding="utf-8")
        import os
        os.utime(d / "report.json", (1_000_000 + i * 100, 1_000_000 + i * 100))
    assert find_report_path(s2).parent.name == "new"
    # corrupt report -> unavailable, not a crash
    (s2.artifacts_dir / "eval" / "new" / "report.json").write_text("{not json", encoding="utf-8")
    from app.services.evaluation import load_active_report
    assert load_active_report(s2)["available"] is False


def test_evaluation_null_metrics_allowed(tmp_path):
    settings = fresh_settings(tmp_path)
    d = settings.artifacts_dir / "eval" / "x"
    d.mkdir(parents=True)
    rep = {"available": True, "run_id": "x", "encoder": "e", "hardware": "h",
           "modes": [{"query": "s1", "target": "s2", "kind": "cross_modal",
                      "metrics": {"pair_mrr": {"value": 0.1, "ci_low": None, "ci_high": None}}}],
           "ablation": [], "confidence": None}
    (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    c, _ = _client(settings, make_catalog(make_feature_set(n=20)))
    try:
        body = c.get(f"{API}/evaluation").json()
        assert body["modes"][0]["metrics"]["pair_mrr"] == {"value": 0.1, "ci_low": None, "ci_high": None}
    finally:
        c.__exit__(None, None, None)
