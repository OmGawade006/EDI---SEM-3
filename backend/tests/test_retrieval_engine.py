"""Vector index parity, builder + engine end to end (synthetic features)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.api.schemas import SearchResponse
from app.core.errors import AppError
from app.evaluation import report as R
from app.retrieval import index as vindex
from app.retrieval.builder import build_index_dir
from app.retrieval.engine import RetrievalEngine, STAGES
from app.retrieval.index import VectorIndex
from app.retrieval.verifier import soft_jaccard
from app.training.runs import embed_all, frozen_embeddings, load_run, run_path
from app.training.trainer import TrainConfig, train_heads
from test_train_helpers import fresh_settings, make_catalog, make_feature_set


# ---------------------------------------------------------------- index
def _unit(n, d, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_numpy_index_exact_search_and_allow_mask():
    v = _unit(50, 8)
    idx = VectorIndex(v, backend="numpy")
    q = _unit(3, 8, seed=1)
    s, i = idx.search(q, 5)
    brute = np.argsort(-(q @ v.T), axis=1)[:, :5]
    assert np.array_equal(i, brute)
    assert np.allclose(s, np.take_along_axis(q @ v.T, brute, axis=1), atol=1e-6)
    allow = np.ones(50, bool)
    allow[brute[0][:2]] = False
    s2, i2 = idx.search(q[:1], 5, allow)
    assert set(i2[0]).isdisjoint(brute[0][:2]) and (np.diff(s2[0]) <= 0).all()
    assert idx.search(q[:1], 5, np.zeros(50, bool))[1].shape == (1, 0)
    assert idx.search(q[:1], 500)[1].shape == (1, 50)


def test_index_save_load_roundtrip(tmp_path):
    v = _unit(20, 4)
    idx = VectorIndex(v, backend="numpy")
    path = idx.save(tmp_path / "s1")
    assert path.suffix == ".npy"
    again = VectorIndex.load(tmp_path / "s1")
    assert again.ntotal == 20 and np.allclose(again.vectors(), v)


@pytest.mark.skipif(not vindex.HAVE_FAISS, reason="faiss not installed")
def test_faiss_numpy_parity(tmp_path):
    v = _unit(300, 16)
    f, n = VectorIndex(v, backend="faiss"), VectorIndex(v, backend="numpy")
    q = _unit(10, 16, seed=2)
    allow = np.random.default_rng(3).uniform(size=300) > 0.3
    for a in (None, allow):
        sf, if_ = f.search(q, 10, a)
        sn, in_ = n.search(q, 10, a)
        assert np.array_equal(if_, in_) and np.allclose(sf, sn, atol=1e-5)
    f.save(tmp_path / "x")
    assert np.allclose(VectorIndex.load(tmp_path / "x").vectors(), v)


def test_soft_jaccard_values():
    p = np.array([[1.0, 0.0, 0.5]])
    y = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]])
    out = soft_jaccard(p, y)[0]
    assert out[0] == pytest.approx(1 / (1.5 + 1 - 1))
    assert out[1] == pytest.approx(0.5 / (1.5 + 1 - 0.5))
    assert out[2] == 0.0 and out[3] == 0.0
    assert soft_jaccard(np.zeros((1, 3)), np.zeros((1, 3)))[0, 0] == 0.0


# ---------------------------------------------------------------- engine end to end
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    fs = make_feature_set(n=160)
    settings = fresh_settings(tmp_path_factory.mktemp("eng"))
    out = run_path(settings, "r0")
    train_heads(fs, TrainConfig(encoder="synth", epochs=10, lr=2e-3, batch_size=32, patience=10), out,
                extra_config={"run_id": "r0"})
    model, _ = load_run(settings, "r0")
    emb, probs = embed_all(model, fs)
    report, bundle, verifier = R.build_report(fs=fs, run_id="r0", frozen_emb=frozen_embeddings(fs), heads=(emb, probs), n_boot=20)
    cat = make_catalog(fs)
    conf_path = settings.artifacts_dir / "eval" / "r0" / "confidence.json"
    bundle.save(conf_path)
    d = build_index_dir(settings, fs, emb, probs, version="v_test", run_id="r0", embedding="heads", backend="numpy",
                        verification_weight=verifier["weight"], confidence_path=conf_path,
                        heads_path=out / "heads.pt", eval_id="r0")
    return fs, settings, cat, d, report, verifier


def test_report_has_all_ablation_rows(env):
    *_, report, verifier = env
    assert [a["id"] for a in report["ablation"]] == ["A", "B", "C"] and report["headline_config"] == "C"
    assert verifier["weight"] in R.WEIGHT_GRID and len(verifier["grid"]) == len(R.WEIGHT_GRID)
    assert report["confidence"]["model"] == "with_semantic"
    abl = {a["id"]: a["metrics"] for a in report["ablation"]}
    # heads must align the planted structure that frozen (unaligned) features lack
    assert abl["B"]["s1->s2/pair_recall@10"]["value"] > abl["A"]["s1->s2/pair_recall@10"]["value"]
    json.dumps(report)  # JSON-serialisable (no numpy leaks)
    assert "| s1->s2" in R.render_markdown(report)


def test_index_dir_contents(env):
    fs, settings, cat, d, *_ = env
    m = json.loads((d / "manifest.json").read_text())
    assert m["n"]["s2"] == int(fs.has_s2.sum()) == fs.n - 1 and m["n"]["s1"] == fs.n
    assert m["label_head"] and m["run_id"] == "r0" and m["dim"] == 256 and set(m["files"]) >= {"ids.json", "s1.npy", "s2.npy"}
    ids = json.loads((d / "ids.json").read_text())
    assert fs.patch_ids[0] not in ids["s2"] and fs.patch_ids[0] in ids["s1"]
    assert json.loads((settings.artifacts_dir / "index" / "active.json").read_text())["version"] == "v_test"


@pytest.fixture(scope="module")
def engine(env):
    fs, settings, cat, *_ = env
    eng = RetrievalEngine.load(settings, catalog=cat)
    assert eng is not None
    return eng


def test_load_returns_none_without_index(tmp_path):
    assert RetrievalEngine.load(fresh_settings(tmp_path), catalog=make_catalog(make_feature_set(n=20))) is None


@pytest.mark.parametrize("q,t", [("s1", "s1"), ("s1", "s2"), ("s2", "s1"), ("s2", "s2")])
def test_search_schema_valid_all_modes(env, engine, q, t):
    fs = env[0]
    pid = fs.patch_ids[10]
    out = engine.search(pid, q, t, top_k=10)
    resp = SearchResponse.model_validate(out)  # integration's pydantic schema accepts the engine output
    assert resp.mode == ("same_modal" if q == t else "cross_modal") and len(resp.results) == 10
    assert [r.rank for r in resp.results] == list(range(1, 11))
    assert [s.name for s in resp.trace.stages] == list(STAGES)
    ex = {s.name: s for s in resp.trace.stages}
    for name in ("validate", "encode", "retrieve", "verify", "context", "confidence", "explain", "rank"):
        assert ex[name].status == "executed" and ex[name].ms is not None and ex[name].ms >= 0
    for r in resp.results:
        assert r.modality == t and r.explanation and 0 <= r.confidence.p_relevant <= 1 and r.confidence.calibrated
        assert r.scores.fused is not None
    fused = [r.scores.fused for r in resp.results]
    assert fused == sorted(fused, reverse=True)


def test_default_excludes_query_and_same_location(env, engine):
    fs = env[0]
    pid = fs.patch_ids[10]
    for t in ("s1", "s2"):
        got = {r["patch_id"] for r in engine.search(pid, "s1", t, top_k=50)["results"]}
        assert pid not in got and fs.patch_ids[11] not in got  # twin at the same location
    got = {r["patch_id"] for r in engine.search(pid, "s1", "s2", 50, filters={"exclude_same_location": False})["results"]}
    assert pid in got  # the exact cross-modal pair becomes retrievable
    same = {r["patch_id"] for r in engine.search(pid, "s1", "s1", 50, filters={"exclude_same_location": False})["results"]}
    assert pid not in same  # a query never retrieves itself


def test_filters_apply(env, engine):
    fs = env[0]
    pid = fs.patch_ids[10]
    out = engine.search(pid, "s1", "s2", 20, filters={"season": ["winter"], "climatezone": [1, 2]})
    by_id = {p: i for i, p in enumerate(fs.patch_ids)}
    assert out["results"]
    for r in out["results"]:
        i = by_id[r["patch_id"]]
        assert fs.season[i] == "winter" and fs.climatezone[i] in (1, 2)
    near = engine.search(pid, "s1", "s2", 20, filters={"max_distance_km": 100.0, "exclude_same_location": True})
    assert near["results"] and all(
        1.3 < __import__("app.data.geo", fromlist=["x"]).haversine_km(fs.lat[10], fs.lon[10], r["lat"], r["lon"]) <= 100.0
        for r in near["results"])


def test_options_off_skip_stages(env, engine):
    pid = env[0].patch_ids[10]
    out = engine.search(pid, "s1", "s2", 5, options={"semantic_verification": False, "explain": False})
    st = {s["name"]: s for s in out["trace"]["stages"]}
    assert st["verify"]["status"] == "skipped" and st["explain"]["status"] == "skipped"
    r = out["results"][0]
    assert r["scores"]["semantic"] is None and r["scores"]["fused"] is None and r["explanation"] is None
    assert r["confidence"] is not None  # no_semantic confidence variant
    sims = [x["scores"]["similarity"] for x in out["results"]]
    assert sims == sorted(sims, reverse=True)


def test_deterministic_given_same_request(env, engine):
    pid = env[0].patch_ids[20]
    a = engine.search(pid, "s2", "s1", 10)
    b = engine.search(pid, "s2", "s1", 10)
    assert [r["patch_id"] for r in a["results"]] == [r["patch_id"] for r in b["results"]]
    assert [r["explanation"] for r in a["results"]] == [r["explanation"] for r in b["results"]]


def test_errors(env, engine):
    fs = env[0]
    with pytest.raises(AppError) as e:
        engine.search("nope", "s1", "s2")
    assert e.value.code == "PATCH_NOT_FOUND" and e.value.status == 404
    with pytest.raises(AppError) as e:
        engine.search(fs.patch_ids[0], "s2", "s1")  # patch 0 has no S2 features
    assert e.value.code == "QUERY_MODALITY_UNAVAILABLE" and e.value.status == 422
    with pytest.raises(AppError) as e:
        engine.search(fs.patch_ids[3], "s9", "s1")
    assert e.value.code == "INVALID_REQUEST"
    with pytest.raises(AppError):
        engine.search(fs.patch_ids[3], "s1", "s2", top_k=0)


def test_component_status(engine):
    st = engine.component_status()
    assert all(st[k]["status"] == "available" for k in ("encoder", "index", "semantic_verifier", "confidence", "explainer"))


def test_frozen_index_has_no_verifier(env, tmp_path):
    fs, _, cat, *_ = env
    settings = fresh_settings(tmp_path)
    build_index_dir(settings, fs, frozen_embeddings(fs), None, version="frozen", run_id=None, embedding="frozen", backend="numpy")
    eng = RetrievalEngine.load(settings, catalog=cat)
    out = eng.search(fs.patch_ids[10], "s1", "s2", 5)
    st = {s["name"]: s for s in out["trace"]["stages"]}
    assert st["verify"]["status"] == "skipped" and st["confidence"]["status"] == "skipped"
    assert out["results"][0]["confidence"] is None and out["results"][0]["evidence"]["predicted_query_labels"] is None
    SearchResponse.model_validate(out)
    assert eng.component_status()["semantic_verifier"]["status"] == "not_built"
