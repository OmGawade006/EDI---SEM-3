"""Visual explanations (SPEC 7.8): fast tests with tiny random-weight models; no real data, no CROMA weights."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from app.api.explain_schemas import ExplainResponse
from app.core.config import Settings
from app.core.errors import AppError
from app.explainability import faithfulness as faith
from app.explainability import render, saliency, stats
from app.explainability.model import LiveModel, affine_params
from app.explainability.pipeline import evaluate_pair, select_pairs
from app.explainability.service import ExplainerService
from app.main import create_app
from app.models.croma import preprocess_s1, preprocess_s2
from app.preprocessing.normalize import BandStats
from app.services.evaluation import find_report_path, load_active_report, load_explanations_block
from app.training.heads import AlignmentModel, HeadConfig
from tests.conftest import P_NORMAL, P_NESTED

API = "/api/v1"
DIM = 16


# ---------------------------------------------------------------- tiny model doubles
class TinyEmbedder(nn.Module):
    """Stand-in for CromaEmbedder: stride-8 conv + GELU + mean pool, random weights."""

    def __init__(self, seed: int):
        super().__init__()
        g = torch.manual_seed(seed)  # noqa: F841
        self.c1, self.c2 = nn.Conv2d(2, 6, 8, stride=8), nn.Conv2d(12, 6, 8, stride=8)
        self.f1, self.f2 = nn.Linear(6, DIM), nn.Linear(6, DIM)

    def encode_s1(self, x):
        return self.f1(nn.functional.gelu(self.c1(x)).mean((2, 3)))

    def encode_s2(self, x):
        return self.f2(nn.functional.gelu(self.c2(x)).mean((2, 3)))


def _stats(c: int, mean0: float, std0: float, jitter: float = 0.0) -> BandStats:
    rng = np.random.default_rng(int(jitter * 100) + c)
    mean = mean0 + jitter * std0 * rng.normal(size=c)
    std = std0 * (1 + jitter * rng.random(c))
    return BandStats([f"b{i}" for i in range(c)], mean, std, mean - 2 * std, mean + 2 * std, 1, 1)


def make_model(seed: int = 0) -> LiveModel:
    torch.manual_seed(seed)
    frozen, ft = TinyEmbedder(seed), TinyEmbedder(seed + 1)
    heads = AlignmentModel(HeadConfig(in_dim=2 * DIM, hidden_dim=24, out_dim=8))
    for h in (heads.head_s1, heads.head_s2):
        h.set_input_stats(np.random.default_rng(seed).normal(size=2 * DIM) * 0.1, np.full(2 * DIM, 0.3))
    fs = {"s1": _stats(2, -12.0, 5.0), "s2": _stats(12, 1500.0, 600.0)}
    fts = {"s1": _stats(2, -11.0, 6.0, 0.1), "s2": _stats(12, 1400.0, 700.0, 0.1)}
    return LiveModel(frozen, ft, heads, fs, fts)


def raw_like(model: LiveModel, modality: str, seed: int) -> np.ndarray:
    """Raw image whose standardised values lie in (-1.5, 1.5): no clip saturation anywhere."""
    st = model.stats[modality]
    rng = np.random.default_rng(seed)
    u = np.clip(rng.normal(size=(len(st.mean), 120, 120)), -1.5, 1.5)
    # smooth it a bit so regions exist
    u = 0.5 * u + np.sin(np.linspace(0, 3, 120))[None, None, :] * 0.8
    return (u * st.std.reshape(-1, 1, 1) + st.mean.reshape(-1, 1, 1)).astype(np.float32)


# ---------------------------------------------------------------- model rebuild
@pytest.mark.parametrize("modality,prep,c", [("s1", preprocess_s1, 2), ("s2", preprocess_s2, 12)])
def test_encoder_inputs_equal_official_preprocessing(modality, prep, c):
    model = make_model()
    raw = raw_like(model, modality, 1)
    xf, xt = model.encoder_inputs(modality, model.to_u(modality, raw))
    ref_f = prep(raw, model.stats[modality].mean, model.stats[modality].std)
    ref_t = prep(raw, model.ft_stats[modality].mean, model.ft_stats[modality].std)
    assert torch.allclose(xf, ref_f, atol=2e-5)
    assert torch.allclose(xt, ref_t, atol=2e-5)


def test_affine_params_identity_for_same_stats():
    s = _stats(3, 5.0, 2.0)
    a, b = affine_params(s, s)
    assert np.allclose(a, 0.25) and np.allclose(b, 0.5)


def test_embed_matches_manual_pipeline_and_is_unit_norm():
    model = make_model()
    raw = raw_like(model, "s2", 3)
    u = model.to_u("s2", raw)
    z = model.embed("s2", u)
    xf = preprocess_s2(raw, model.stats["s2"].mean, model.stats["s2"].std)
    xt = preprocess_s2(raw, model.ft_stats["s2"].mean, model.ft_stats["s2"].std)
    with torch.no_grad():
        feats = torch.cat([nn.functional.normalize(model.frozen.encode_s2(xf), dim=-1),
                           nn.functional.normalize(model.ft.encode_s2(xt), dim=-1)], -1)
        ref = model.heads.embed_numpy("s2", feats.numpy())
    assert np.allclose(z.detach().numpy(), ref, atol=1e-5)
    assert abs(float(z.norm()) - 1.0) < 1e-5


def test_only_the_input_requires_grad():
    model = make_model()
    assert not any(p.requires_grad for m in (model.frozen, model.ft, model.heads) for p in m.parameters())
    u = model.to_u("s1", raw_like(model, "s1", 0)).requires_grad_(True)
    other = model.to_u("s2", raw_like(model, "s2", 1))[0]
    fn = model.score_fn("s1", "s2", other)
    fn(u).sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all() and float(u.grad.abs().sum()) > 0


# ---------------------------------------------------------------- saliency
def _pair(model, seed=0):
    uq = model.to_u("s1", raw_like(model, "s1", seed))[0]
    uc = model.to_u("s2", raw_like(model, "s2", seed + 1))[0]
    return uq, uc, model.score_fn("s2", "s1", uq)


def test_gradients_nonzero_finite_all_methods():
    model = make_model()
    _, uc, fn = _pair(model)
    base = model.baseline("s2")
    for method in saliency.ALL_METHODS:
        m = saliency.compute(method, fn, uc, base, ig_steps=8)
        assert m.shape == (120, 120) and m.dtype == np.float32
        assert np.isfinite(m).all() and float(np.abs(m).max()) > 0, method
    assert saliency.gradxinput(fn, uc).min() >= 0


def test_ig_completeness():
    model = make_model()
    _, uc, fn = _pair(model)
    m, info = saliency.integrated_gradients(fn, uc, model.baseline("s2"), steps=64, return_info=True)
    diff = info["score_x"] - info["score_baseline"]
    assert abs(info["sum_attribution"] - float(m.sum())) < 1e-4
    assert abs(info["completeness_gap"]) < 0.05 * max(abs(diff), 1e-3) + 1e-3


def test_occlusion_cell_equals_manual_score_drop():
    model = make_model()
    _, uc, fn = _pair(model)
    base = model.baseline("s2")
    m = saliency.occlusion(fn, uc, base)
    with torch.no_grad():
        s0 = float(fn(uc[None])[0])
        xo = uc.clone()
        xo[:, 40:60, 20:40] = base[:, 40:60, 20:40]
        manual = s0 - float(fn(xo[None])[0])
    assert np.allclose(m[40:60, 20:40], manual, atol=1e-5)
    # 6 x 6 grid of constant cells
    cells = m.reshape(6, 20, 6, 20)
    assert np.allclose(cells, cells[:, :1, :, :1])


def test_random_map_seeded_and_uniform():
    a, b = saliency.random_map(seed=3), saliency.random_map(seed=3)
    assert np.array_equal(a, b) and not np.array_equal(a, saliency.random_map(seed=4))
    assert 0.0 <= a.min() and a.max() < 1.0 and abs(float(a.mean()) - 0.5) < 0.02


def _synthetic_score(region_slice, weight):
    """score(u) = tanh(weight * mean of u[0] over a fixed region): a known ground truth for sign checks."""
    r0, r1, c0, c1 = region_slice

    def fn(u: torch.Tensor) -> torch.Tensor:
        return torch.tanh(weight * u[:, 0, r0:r1, c0:c1].mean((1, 2)))

    return fn


@pytest.mark.parametrize("weight", [3.0, -3.0])
def test_occlusion_sign_consistent_with_ig_on_synthetic_score(weight):
    region = (20, 60, 40, 80)
    fn = _synthetic_score(region, weight)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(0.4, 0.2, size=(2, 120, 120)).astype(np.float32))
    base = torch.zeros_like(x)
    ig = saliency.integrated_gradients(fn, x, base, steps=32)
    occ = saliency.occlusion(fn, x, base)
    pooled = ig.reshape(6, 20, 6, 20).sum((1, 3))
    occ_cells = occ.reshape(6, 20, 6, 20).mean((1, 3))
    inside = np.zeros((6, 6), bool)
    inside[1:3, 2:4] = True
    # sign: the region raises (weight > 0) or lowers (weight < 0) the score under both methods; elsewhere ~0
    s = np.sign(weight)
    assert (np.sign(pooled[inside]) == s).all() and (np.sign(occ_cells[inside]) == s).all()
    assert np.abs(pooled[~inside]).max() < 1e-4 and np.abs(occ_cells[~inside]).max() < 1e-4
    assert np.corrcoef(pooled.ravel(), occ_cells.ravel())[0, 1] > 0.95


# ---------------------------------------------------------------- faithfulness
def test_perturbed_images_pixel_counts_and_endpoints():
    x = torch.randn(2, 120, 120) + 5.0
    base = torch.zeros_like(x)
    sal = np.random.default_rng(0).random((120, 120))
    d = faith.perturbed_images(x, base, sal, "deletion", 20)
    i = faith.perturbed_images(x, base, sal, "insertion", 20)
    assert d.shape == (21, 2, 120, 120)
    assert torch.equal(d[0], x) and torch.equal(d[-1], base) and torch.equal(i[0], base) and torch.equal(i[-1], x)
    for k in (1, 5, 10, 20):
        n_base = int((d[k][0] == 0).sum())
        assert n_base == round(k / 20 * 14400)
        assert int((i[k][0] != 0).sum()) == round(k / 20 * 14400)
    # deletion removes the MOST salient pixels first
    top = np.argsort(-sal.ravel())[:720]
    assert (d[1][0].numpy().ravel()[top] == 0).all()


def test_faithfulness_prefers_true_map_over_reversed_and_random():
    w = torch.zeros(120, 120)
    w[30:70, 30:70] = 1.0
    x = torch.rand(2, 120, 120) + 0.5
    base = torch.zeros_like(x)

    def fn(u):
        return (u[:, 0] * w).sum((1, 2)) / 1000.0

    true_map = (x[0] * w).numpy()
    good = faith.faithfulness(fn, x, base, true_map)
    bad = faith.faithfulness(fn, x, base, -true_map)
    rnd = faith.faithfulness(fn, x, base, saliency.random_map(seed=1))
    assert good["deletion_auc"] < rnd["deletion_auc"] < bad["deletion_auc"]
    assert good["insertion_auc"] > rnd["insertion_auc"] > bad["insertion_auc"]
    assert abs(good["deletion_curve"][0] - good["score_full"]) < 1e-6 and abs(good["deletion_curve"][-1]) < 1e-6
    assert np.all(np.diff(good["deletion_curve"]) <= 1e-6)      # perfect ordering: monotone drop
    assert 0.0 <= good["deletion_auc"] <= 1.0 and 0.0 <= good["insertion_auc"] <= 1.0


def test_faithfulness_zero_score_gives_nan_not_crash():
    x = torch.zeros(2, 120, 120)
    r = faith.faithfulness(lambda u: u.sum((1, 2, 3)), x, torch.zeros_like(x), np.ones((120, 120)))
    assert np.isnan(r["deletion_auc"]) and np.isnan(r["insertion_auc"])


def test_evaluate_pair_structure_on_tiny_model():
    model = make_model()
    out = evaluate_pair(model, "s1", raw_like(model, "s1", 0), "s2", raw_like(model, "s2", 1), ig_steps=4,
                        faith_steps=4, keep_maps=True)
    assert set(out["sides"]) == {"candidate", "query"}
    for side in out["sides"].values():
        assert set(side) == set(saliency.ALL_METHODS)
        for r in side.values():
            assert r["map_finite"] and len(r["deletion_curve"]) == 5
    assert out["maps"]["candidate"]["occlusion"].shape == (120, 120)
    # the pair score equals the explained side's unperturbed score
    assert abs(out["score"] - out["sides"]["candidate"]["gradxinput"]["score_full"]) < 1e-5


# ---------------------------------------------------------------- statistics + pair selection
def test_cluster_bootstrap_and_paired_difference():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 2)
    a = rng.normal(0.2, 0.05, 60)
    b = rng.normal(0.5, 0.05, 60)
    ci = stats.cluster_bootstrap_mean(a, groups, n_boot=500, seed=1)
    assert abs(ci["value"] - a.mean()) < 1e-12 and ci["ci_low"] < ci["value"] < ci["ci_high"] and ci["n"] == 60
    pd_ = stats.paired_difference(a, b, groups, n_boot=500, seed=1)
    assert pd_["value"] < 0 and pd_["ci_high"] < 0 and pd_["p_value"] < 0.01 and pd_["frac_a_lower"] > 0.95
    nan = stats.cluster_bootstrap_mean(np.array([np.nan, np.nan]), np.array([0, 1]))
    assert nan["value"] is None


def test_aggregate_headline_candidate_and_query_side():
    recs = []
    rng = np.random.default_rng(0)
    for i in range(10):
        sides = {}
        for side in ("candidate", "query"):
            sides[side] = {m: {"deletion_auc": float(rng.normal(0.3 if m != "random" else 0.5, 0.02)),
                               "insertion_auc": float(rng.normal(0.6 if m != "random" else 0.5, 0.02)),
                               "saliency_s": 1.0, "faithfulness_s": 2.0} for m in ("gradxinput", "random")}
        recs.append({"query": f"q{i}", "q_mod": "s1", "kind": "true", "sides": sides})
    rows = stats.aggregate(recs, ["gradxinput", "random"], n_boot=200)
    g = next(r for r in rows if r["method"] == "gradxinput")
    assert g["deletion_auc"]["value"] < 0.4 and g["paired_vs_random"]["deletion_auc"]["value"] < 0
    assert g["query_side"]["insertion_auc"]["value"] > 0.55 and "by_kind" in g
    assert "paired_vs_random" not in next(r for r in rows if r["method"] == "random")


def test_select_pairs_true_and_top1():
    rng = np.random.default_rng(0)
    ids = [f"p{i}" for i in range(12)]
    v1 = rng.normal(size=(12, 8)).astype(np.float32)
    v2 = rng.normal(size=(12, 8)).astype(np.float32)
    v2[3] = v1[3]  # patch p3: its S2 vector is the best match for its S1 query -> top1 == true
    pairs = select_pairs(ids, v1, v2, ids, ids, n_queries=8, seed=0)
    again = select_pairs(ids, v1, v2, ids, ids, n_queries=8, seed=0)
    assert pairs == again
    queries = {(p["query"], p["q_mod"]) for p in pairs}
    assert len(queries) == 8 and len({q for q, _ in queries}) == 8       # disjoint patches
    assert sum(1 for q in queries if q[1] == "s1") == 4
    for p in pairs:
        if p["kind"] == "true":
            assert p["candidate"] == p["query"]
        else:
            assert p["candidate"] != p["query"]
            qv = (v1 if p["q_mod"] == "s1" else v2)[ids.index(p["query"])]
            gal = v2 if p["c_mod"] == "s2" else v1
            assert p["candidate"] == ids[int(np.argmax(gal @ qv))]
    assert [p["index"] for p in pairs] == list(range(len(pairs)))


# ---------------------------------------------------------------- rendering
def test_render_colormap_overlay_regions_and_uri():
    c = render.colorize(np.array([[0.0, 1.0]]))
    assert tuple(c[0, 0]) == (68, 1, 84) and tuple(c[0, 1]) == (253, 231, 37)
    m = np.zeros((120, 120), np.float32)
    m[0:20, 100:120] = 2.0
    m[60:80, 0:20] = -5.0                       # negative contributions are not drawn
    assert render.positive_unit(m).min() == 0 and render.positive_unit(m).max() == 1
    regs = render.top_regions(m)
    assert regs == [{"row": 0, "col": 5, "share": 1.0}]
    heat = render.heatmap_image(m)
    assert heat.size == (256, 256)
    base = Image.new("RGB", (256, 256), (10, 20, 30))
    ov = render.overlay_image(m, base)
    assert ov.getpixel((5, 250)) == (10, 20, 30)            # no saliency: preview untouched
    assert ov.getpixel((250, 5)) != (10, 20, 30)
    uri = render.data_uri(heat)
    assert uri.startswith("data:image/png;base64,")
    assert Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).size == (256, 256)
    assert render.top_regions(np.zeros((120, 120))) == []
    assert np.isfinite(render.positive_unit(np.full((4, 4), np.nan))).all()


# ---------------------------------------------------------------- service + API
class FakeStore:
    def __init__(self, model):
        self.model = model

    def raw(self, patch_id, modality):
        if patch_id == "nos2" and modality == "s2":
            raise AppError("MODALITY_UNAVAILABLE", "no s2", status=422)
        return raw_like(self.model, modality, abs(hash((patch_id, modality))) % 1000)


def tiny_service(settings) -> ExplainerService:
    svc = ExplainerService(settings, catalog=None)
    svc._model = make_model()
    svc._store = FakeStore(svc._model)
    return svc


def test_service_explain_response_matches_schema(settings):
    svc = tiny_service(settings)
    for method in saliency.METHODS:
        out = svc.explain(("a", "s1"), ("b", "s2"), method=method, with_faithfulness=True)
        r = ExplainResponse.model_validate(out)
        assert r.method == method and -1.0 <= r.score <= 1.0 and r.runtime_ms > 0
        assert r.faithfulness is not None and r.faithfulness.deletion_auc is not None
        assert out["faithfulness"]["side"] == "candidate" and out["faithfulness"]["steps"] == 20
        for side in (r.query, r.candidate):
            assert side.heatmap_png.startswith("data:image/png;base64,")
            assert side.overlay_png.startswith("data:image/png;base64,")
            assert all(0 <= t.row < 6 and 0 <= t.col < 6 for t in side.top_regions)
        assert "Bright areas raised the match score" in r.note
    assert svc.explain(("a", "s1"), ("b", "s2"), method="occlusion")["faithfulness"] is None


def test_service_errors(settings):
    svc = tiny_service(settings)
    with pytest.raises(AppError) as e:
        svc.explain(("a", "s1"), ("b", "s2"), method="nope")
    assert e.value.status == 422
    with pytest.raises(AppError) as e:
        svc.explain(("a", "s1"), ("nos2", "s2"))
    assert e.value.code == "MODALITY_UNAVAILABLE"


def test_service_unavailable_when_nothing_is_built(settings):
    svc = ExplainerService(settings)
    assert svc.unavailable_reason() is not None
    with pytest.raises(AppError) as e:
        svc.explain(("a", "s1"), ("b", "s2"))
    assert e.value.code == "EXPLAINER_UNAVAILABLE" and e.value.status == 503


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c


def _body(**over):
    body = {"query": {"patch_id": P_NORMAL, "modality": "s1"}, "candidate": {"patch_id": P_NESTED, "modality": "s2"}}
    body.update(over)
    return body


def test_api_explain_503_when_unavailable(client):
    r = client.post(f"{API}/explain", json=_body())
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "EXPLAINER_UNAVAILABLE" and r.json()["error"]["detail"]["reason"]


def test_api_explain_404_and_422(client):
    r = client.post(f"{API}/explain", json=_body(candidate={"patch_id": "nope", "modality": "s2"}))
    assert r.status_code == 404 and r.json()["error"]["code"] == "PATCH_NOT_FOUND"
    assert client.post(f"{API}/explain", json=_body(method="shap")).status_code == 422
    assert client.post(f"{API}/explain", json=_body(extra=1)).status_code == 422
    assert client.post(f"{API}/explain", json={"query": _body()["query"]}).status_code == 422


def test_api_explain_success_with_injected_service(client, settings):
    client.app.state.edi.explainer = tiny_service(settings)
    r = client.post(f"{API}/explain", json=_body())
    assert r.status_code == 200
    body = r.json()
    assert body["method"] == "integrated_gradients" and body["faithfulness"] is None
    ExplainResponse.model_validate(body)
    r = client.post(f"{API}/explain", json=_body(method="gradxinput", with_faithfulness=True))
    assert r.status_code == 200 and r.json()["faithfulness"]["deletion_auc"] is not None


def test_metadata_explainer_note_unavailable_and_available(client, monkeypatch):
    comp = {c["id"]: c for c in client.get(f"{API}/metadata").json()["components"]}
    assert comp["explainer"]["status"] == "not_built"
    from app.explainability import model as em

    monkeypatch.setattr(em.ExplainerPaths, "unavailable_reason", lambda self: None)
    comp = {c["id"]: c for c in client.get(f"{API}/metadata").json()["components"]}
    assert comp["explainer"]["status"] == "available"
    note = comp["explainer"]["note"]
    assert "Integrated Gradients" in note and "Grad x Input" in note and "Occlusion" in note


# ---------------------------------------------------------------- /evaluation explanations block
def _write_expl(settings, name, mtime_offset=0, **extra):
    d = settings.artifacts_dir / "eval" / name
    d.mkdir(parents=True)
    ci = {"value": 0.3, "ci_low": 0.2, "ci_high": 0.4}
    rep = {"run_id": name, "n_pairs": 7, "methods": [
        {"method": "integrated_gradients", "deletion_auc": ci, "insertion_auc": ci, "query_side": {"deletion_auc": ci},
         "saliency_s_mean": 3.0},
        {"method": "random", "deletion_auc": {**ci, "value": 0.5}, "insertion_auc": {**ci, "value": 0.5}}], **extra}
    (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    return d


def test_evaluation_explanations_block_and_fallback_ignores_it(settings):
    assert "explanations" not in load_active_report(settings)
    _write_expl(settings, "explanations_x")
    # the explanations report must never be mistaken for the retrieval report
    assert find_report_path(settings) is None
    rep = load_active_report(settings)
    assert rep["available"] is False
    blk = rep["explanations"]
    assert blk["run_id"] == "explanations_x" and blk["n_pairs"] == 7
    assert [m["method"] for m in blk["methods"]] == ["integrated_gradients"]
    assert set(blk["methods"][0]) == {"method", "deletion_auc", "insertion_auc", "query_side"}
    assert blk["random_baseline"]["deletion_auc"]["value"] == 0.5
    # a real retrieval report next to it is still the one chosen
    other = settings.artifacts_dir / "eval" / "real_run"
    other.mkdir()
    (other / "report.json").write_text(json.dumps({"run_id": "real_run", "modes": []}), encoding="utf-8")
    assert find_report_path(settings).parent.name == "real_run"
    assert load_active_report(settings)["run_id"] == "real_run"
    assert load_explanations_block(settings)["run_id"] == "explanations_x"


def test_evaluation_endpoint_passes_explanations_through(client, settings):
    _write_expl(settings, "explanations_y")
    body = client.get(f"{API}/evaluation").json()
    assert body["available"] is False and body["explanations"]["run_id"] == "explanations_y"
