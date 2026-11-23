"""Tests for scripts/evaluate_reben.py on tiny synthetic embeddings (no real data, no heavy compute)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_reben as ER  # noqa: E402

from app.data.labels import BEN19  # noqa: E402
from app.evaluation import protocol as P  # noqa: E402
from app.training.data import FeatureSet  # noqa: E402
from app.training.heads import AlignmentModel, HeadConfig  # noqa: E402

D, N = 16, 90


def _l2(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_meta(n=N, seed=0):
    rng = np.random.default_rng(seed)
    lat = 47.0 + rng.uniform(0, 0.5, n)
    lon = 11.0 + rng.uniform(0, 0.5, n)
    lat[10:20], lon[10:20] = lat[0], lon[0] + rng.normal(0, 0.003, 10)      # 10 patches within ~0.3 km of patch 0
    lat[30:33], lon[30:33] = lat[5] + rng.normal(0, 0.002, 3), lon[5]       # and 3 around patch 5
    labs = [[BEN19[int(c)] for c in sorted(rng.choice(19, size=int(rng.integers(1, 4)), replace=False))] for _ in range(n)]
    return pd.DataFrame({
        "patch_id": [f"S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_{k}_7" for k in range(n)],
        "s1_name": [f"S1A_x_33UUP_{k}_7" for k in range(n)], "labels_19": labs, "lat": lat, "lon": lon, "country": "Austria",
        "contains_cloud_or_shadow": (np.arange(n) % 5 == 0), "contains_seasonal_snow": np.zeros(n, bool),
        "tile": "33UUP", "i": np.arange(n), "j": 7, "encoded": True,
    })


def make_fs(meta, seed=1):
    rng = np.random.default_rng(seed)
    n = len(meta)
    y = ER.labels_to_y19(meta["labels_19"])
    base = rng.normal(size=(n, D)).astype(np.float32)
    return FeatureSet(encoder="e", patch_ids=list(meta["patch_id"]), s1=base + 0.8 * rng.normal(size=(n, D)).astype(np.float32),
                      s2=base + 0.8 * rng.normal(size=(n, D)).astype(np.float32), has_s1=np.ones(n, bool), has_s2=np.ones(n, bool),
                      lat=meta["lat"].to_numpy(), lon=meta["lon"].to_numpy(), y19=y, has_labels=np.ones(n, bool),
                      split=np.full(n, "test", dtype="<U5")), y


def test_labels_to_y19_uses_backend_order():
    y = ER.labels_to_y19([[BEN19[0]], [BEN19[18], BEN19[3]]])
    assert y[0].tolist() == [1.0] + [0.0] * 18 and y[1, 18] == 1 and y[1, 3] == 1 and y.sum() == 3
    with pytest.raises(ValueError):
        ER.labels_to_y19([["Not a class"]])


@pytest.mark.parametrize("use_sem", [False, True])
def test_chunked_equals_protocol_evaluate_mode(use_sem):
    meta = make_meta()
    fs, y = make_fs(meta)
    emb = {"s1": _l2(fs.s1), "s2": _l2(fs.s2)}
    rng = np.random.default_rng(5)
    probs = {m: rng.uniform(0, 1, size=(len(meta), 19)) for m in ("s1", "s2")} if use_sem else None
    w = 0.7 if use_sem else None
    for q, t in P.MODES:
        ref = P.evaluate_mode(fs, q, t, "test", emb, probs, w)
        got = ER.evaluate_mode_chunked(fs, q, t, emb, probs, w, chunk=7).res
        assert (got.n_pair_queries, got.n_sem_queries, got.gallery_size) == (ref.n_pair_queries, ref.n_sem_queries, ref.gallery_size)
        assert set(got.pair) == set(ref.pair) and set(got.semantic) == set(ref.semantic)
        for k in ref.pair:
            np.testing.assert_allclose(got.pair[k], ref.pair[k], atol=1e-12)
        for k in ref.semantic:
            np.testing.assert_allclose(got.semantic[k], ref.semantic[k], atol=1e-12, equal_nan=True)


def test_same_modal_excludes_same_location_but_cross_modal_does_not():
    meta = make_meta()
    fs, _ = make_fs(meta)
    # make patch 3's S1 vector identical to patch 12's (12 is ~0.3 km from patch 0, 3 is far): with exclusion not relevant;
    # instead check directly: patches 10..19 and 0 are mutually <= 1.3 km, so none may appear in each other's top lists
    emb = {"s1": _l2(fs.s1), "s2": _l2(fs.s2)}
    emb["s1"][11] = emb["s1"][0]            # identical vector, same location -> must still be excluded for s1->s1
    cr = ER.evaluate_mode_chunked(fs, "s1", "s1", emb, chunk=11)
    # the query itself and same-location patches never count: base rate is computed over the non-excluded gallery only
    q0 = int(np.flatnonzero(cr.queries == 0)[0])
    yq = fs.y19[0]
    shared = (fs.y19 @ yq) > 0
    from app.data.geo import haversine_km
    far = haversine_km(fs.lat[0], fs.lon[0], fs.lat, fs.lon) > 1.3
    assert cr.res.semantic["base_rate"][q0] == pytest.approx((shared & far).sum() / far.sum())
    assert cr.res.gallery_size == N and len(cr.queries) == N
    cross = ER.evaluate_mode_chunked(fs, "s1", "s2", emb, chunk=11)
    assert set(cross.res.pair) == {"pair_recall@1", "pair_recall@5", "pair_recall@10", "pair_mrr"}


def _model(seed):
    import torch

    torch.manual_seed(seed)
    m = AlignmentModel(HeadConfig(in_dim=D, hidden_dim=12, out_dim=8))
    m.eval()
    return m


def _data(tmp_path, with_dir=False):
    meta = make_meta()
    rng = np.random.default_rng(3)
    base = rng.normal(size=(N, D)).astype(np.float32)
    emb = {
        # frozen: S1/S2 unrelated (cross-modal retrieval is at chance); ft: identical vectors (exact pair always ranks first)
        "frozen": {"s1": rng.normal(size=(N, D)).astype(np.float32), "s2": rng.normal(size=(N, D)).astype(np.float32)},
        "ft": {"s1": base, "s2": base.copy()},
    }
    return ER.RebenData(meta=meta, emb=emb, run_info={"selection": {"subset_requested": N, "seed": 42, "exclusion_sha256": "x" * 64}},
                        n_dropped=0, data_dir=tmp_path)


def test_build_report_two_encoders_slices_per_class(tmp_path):
    data = _data(tmp_path)
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            np.save(tmp_path / f"embeddings_{e}_{m}.npy", data.emb[e][m].astype(np.float16))
    data.meta.to_parquet(tmp_path / "meta.parquet", index=False)
    heads = {"frozen": {"model": _model(0), "encoder": "croma_base", "run_id": "run_frozen", "weight": 1.0, "verifier_src": "v.json"},
             "ft": {"model": _model(1), "encoder": "croma_base_reben_ft_ep8", "run_id": "run_ft", "weight": None, "verifier_src": None}}
    rep = ER.build_reben_report(data=data, heads=heads, eval_id="reben_test_x", n_boot=50, seed=0, chunk=16)
    json.dumps(rep)  # serialisable
    assert rep["kind"] == "reben_test" and rep["protocol"]["n_gallery"] == N and rep["protocol"]["nothing_tuned_on_reben"]
    f, t = rep["encoders"]["frozen"], rep["encoders"]["ft"]
    assert [a["id"] for a in f["ablation"]] == ["A", "B", "C"] and [a["id"] for a in t["ablation"]] == ["A", "B"]   # C needs a VAL weight
    assert f["headline_config"] == "C" and t["headline_config"] == "B" and rep["headline_config"] == "B" and rep["encoder"] == t["encoder"]
    # sanity of the two encoders' embeddings: ft (identical s1/s2 vectors) config A retrieves the exact pair first, frozen is at chance
    ft_a = {k: v for k, v in t["ablation"][0]["metrics"].items()}
    assert ft_a["s1->s2/pair_recall@1"]["value"] == 1.0 and ft_a["s2->s1/pair_mrr"]["value"] == 1.0
    assert f["ablation"][0]["metrics"]["s1->s2/pair_recall@1"]["value"] < 0.2
    # every metric family is present with CIs, for all four modes
    for mode in ("s1->s1", "s1->s2", "s2->s1", "s2->s2"):
        for name in ("precision@10", "recall@10", "f1@10", "map@10", "ndcg@10", "strict_precision@10", "strict_f1@10", "strict_map@10",
                     "base_rate", "strict_base_rate", "map@5", "map@20"):
            v = f["ablation"][0]["metrics"][f"{mode}/{name}"]
            assert v["value"] is not None and v["ci_low"] is not None, (mode, name)
    assert "s1->s1/pair_recall@10" not in f["ablation"][0]["metrics"]                 # same-modal has no exact pair
    # slices: cloud flag True = every 5th row
    sl = {(s["flag"], s["value"]): s for s in t["slices"]["B"]}
    assert sl[("contains_cloud_or_shadow", True)]["n_patches"] == len(range(0, N, 5))
    assert sl[("contains_seasonal_snow", True)]["n_patches"] == 0
    assert all(m["metrics"] == {} for m in sl[("contains_seasonal_snow", True)]["modes"])    # empty slice handled
    s_true = sl[("contains_cloud_or_shadow", True)]["modes"][1]
    assert s_true["n_queries"] == len(range(0, N, 5)) and s_true["metrics"]["pair_recall@10"]["value"] is not None
    # per-class strict P@10 equals a manual mean over queries whose label set contains the class
    fs = ER.make_featureset("e", data.meta, data.emb["ft"]["s1"], data.emb["ft"]["s2"])
    from app.training.runs import embed_all
    emb_b, _ = embed_all(heads["ft"]["model"], fs)
    cr = ER.evaluate_mode_chunked(fs, "s1", "s2", emb_b, chunk=16)
    ci = 4
    m = fs.y19[cr.queries, ci] > 0
    pc = t["per_class_strict_precision@10"]["B"][BEN19[ci]]["s1->s2"]
    assert pc["n_queries"] == int(m.sum())
    assert pc["strict_precision@10"]["value"] == pytest.approx(cr.res.semantic["strict_precision@10"][m].mean())
    assert pc["strict_base_rate"] == pytest.approx(cr.res.semantic["strict_base_rate"][m].mean())
    md = ER.render_markdown(rep)
    assert "Per-class strict P@10" in md and "Slices (config B)" in md and "## Encoder `frozen`" in md and BEN19[0] in md


def test_dim_mismatch_between_embeddings_and_heads(tmp_path):
    data = _data(tmp_path)
    bad = AlignmentModel(HeadConfig(in_dim=D + 1, hidden_dim=12, out_dim=8))
    with pytest.raises(SystemExit):
        ER.build_reben_report(data=data, heads={"ft": {"model": bad, "encoder": "x", "run_id": "r"}}, eval_id="reben_test_y", n_boot=0)


def test_load_reben_data_drops_unencoded_zero_and_unlabeled(tmp_path):
    meta = make_meta(40)
    meta.loc[3, "encoded"] = False
    meta.at[5, "labels_19"] = []
    rng = np.random.default_rng(0)
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            a = rng.normal(size=(40, D)).astype(np.float16)
            a[7] = 0                                       # flagged encoded but all-zero -> dropped
            a[3] = 0
            np.save(tmp_path / f"embeddings_{e}_{m}.npy", a)
    meta.to_parquet(tmp_path / "meta.parquet", index=False)
    (tmp_path / "run_info.json").write_text(json.dumps({"selection": {"seed": 42}}))
    d = ER.load_reben_data(tmp_path)
    assert len(d.meta) == 37 and d.n_dropped == 3
    assert set(d.meta.index) == set(range(37)) and 3 not in set(d.meta.patch_id.map(lambda p: int(p.split("_")[-2])))
    assert d.emb["ft"]["s1"].shape == (37, D) and d.emb["ft"]["s1"].dtype == np.float32
    np.save(tmp_path / "embeddings_ft_s1.npy", np.zeros((39, D), np.float16))
    with pytest.raises(SystemExit):
        ER.load_reben_data(tmp_path)                      # not row-aligned with meta


def test_load_heads_checks_encoder_and_verifier(tmp_path, monkeypatch):
    import app.training.runs as runs

    model = _model(0)
    monkeypatch.setattr(runs, "load_run", lambda settings, rid: (model, {"encoder": "croma_base"}))
    st = SimpleNamespace(artifacts_dir=tmp_path)
    logs = []
    with pytest.raises(SystemExit):   # heads trained on frozen features must not be used for the fine-tuned embeddings
        ER.load_heads(st, "ft", "rid", "croma_base_reben_ft_ep8", None, False, logs.append)
    ev = tmp_path / "eval" / "some_eval"
    ev.mkdir(parents=True)
    (ev / "report.json").write_text(json.dumps({"run_id": "rid"}))
    (ev / "verifier.json").write_text(json.dumps({"weight": 1.5, "tuned_on": "val", "objective": "balanced"}))
    h = ER.load_heads(st, "frozen", "rid", "croma_base", None, False, logs.append)
    assert h["weight"] == 1.5 and h["verifier_src"].endswith("verifier.json")
    assert ER.load_heads(st, "frozen", "rid", "croma_base", None, True, logs.append)["weight"] is None      # --no-verify
    (ev / "verifier.json").write_text(json.dumps({"weight": 1.5, "tuned_on": "test"}))
    with pytest.raises(SystemExit):
        ER.load_heads(st, "frozen", "rid", "croma_base", None, False, logs.append)
    (ev / "verifier.json").unlink()
    h3 = ER.load_heads(st, "frozen", "rid", "croma_base", None, False, logs.append)
    assert h3["weight"] is None and any("config C is skipped" in l for l in logs)


def test_concat_embeddings_built_like_features_concat():
    rng = np.random.default_rng(11)
    fr = {m: (rng.normal(size=(N, 768)) * 5).astype(np.float16).astype(np.float32) for m in ("s1", "s2")}
    ft = {m: (rng.normal(size=(N, 768)) * 0.2 + 1).astype(np.float16).astype(np.float32) for m in ("s1", "s2")}
    out = ER.build_concat_embeddings(fr, ft)
    for m in ("s1", "s2"):
        assert out[m].shape == (N, 1536) and out[m].dtype == np.float32
        np.testing.assert_allclose(out[m][:, :768], fr[m] / np.linalg.norm(fr[m], axis=1, keepdims=True), atol=1e-6)
        np.testing.assert_allclose(out[m][:, 768:], ft[m] / np.linalg.norm(ft[m], axis=1, keepdims=True), atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(out[m][:, :768], axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(out[m][:, 768:], axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(out[m], axis=1), np.sqrt(2), atol=1e-5)
    with pytest.raises(ValueError):
        ER.build_concat_embeddings(fr, {"s1": ft["s1"][:5], "s2": ft["s2"][:5]})


def test_load_reben_data_concat_and_three_model_report(tmp_path):
    meta = make_meta()
    rng = np.random.default_rng(2)
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            np.save(tmp_path / f"embeddings_{e}_{m}.npy", rng.normal(size=(N, D)).astype(np.float16))
    meta.to_parquet(tmp_path / "meta.parquet", index=False)
    assert "concat" not in ER.load_reben_data(tmp_path).emb
    d = ER.load_reben_data(tmp_path, concat=True)
    assert d.emb["concat"]["s1"].shape == (N, 2 * D)
    np.testing.assert_allclose(d.emb["concat"]["s2"][:, :D], ER.l2_normalize32(d.emb["frozen"]["s2"]), atol=1e-7)
    np.testing.assert_allclose(d.emb["concat"]["s2"][:, D:], ER.l2_normalize32(d.emb["ft"]["s2"]), atol=1e-7)

    def mk(seed, in_dim):
        import torch

        torch.manual_seed(seed)
        m = AlignmentModel(HeadConfig(in_dim=in_dim, hidden_dim=12, out_dim=8))
        m.eval()
        return m

    heads = {"frozen": {"model": mk(0, D), "encoder": "croma_base", "run_id": "rf_s0_x", "weight": 1.0, "verifier_src": "a"},
             "ft": {"model": mk(1, D), "encoder": "croma_base_reben_ft_ep8", "run_id": "rt_s0_x", "weight": 0.75, "verifier_src": "b"},
             "concat": {"model": mk(2, 2 * D), "encoder": "croma_concat_frozen_ft", "run_id": "rc_s0_x", "weight": 1.5, "verifier_src": "c"}}
    rep = ER.build_reben_report(data=d, heads=heads, eval_id="reben_test_z", n_boot=20, chunk=32)
    assert list(rep["encoders"]) == ["frozen", "ft", "concat"] and rep["encoder"] == "croma_concat_frozen_ft"
    assert rep["encoders"]["concat"]["headline_config"] == "C" and rep["encoders"]["concat"]["verifier"]["weight"] == 1.5
    md = ER.render_markdown(rep)
    assert "## Side by side: frozen / fine-tuned / combined (frozen|ft)" in md and "## Encoder `concat`" in md
    assert "rc_s0_x" in md and "ONE training run per model" in md and "Combined model" in md
    # concat heads on 1536-d expect in_dim 2D; frozen heads (D) must be refused for the concat embeddings
    bad = {"concat": {**heads["frozen"], "encoder": "croma_concat_frozen_ft"}}
    with pytest.raises(SystemExit):
        ER.build_reben_report(data=d, heads=bad, eval_id="reben_test_w", n_boot=0)
    with pytest.raises(SystemExit):   # concat requested but not built
        ER.build_reben_report(data=_data(tmp_path), heads={"concat": heads["concat"]}, eval_id="reben_test_v", n_boot=0)


def test_load_heads_concat_encoder_check_and_verifier_lookup(tmp_path, monkeypatch):
    import app.training.runs as runs

    model = _model(0)
    enc = {"v": "croma_concat_frozen_ft"}
    monkeypatch.setattr(runs, "load_run", lambda settings, rid: (model, {"encoder": enc["v"]}))
    st = SimpleNamespace(artifacts_dir=tmp_path)
    ev = tmp_path / "eval" / "croma_concat_frozen_ft_v1"
    ev.mkdir(parents=True)
    (ev / "report.json").write_text(json.dumps({"run_id": "croma_concat_frozen_ft_heads_s0_X"}))
    (ev / "verifier.json").write_text(json.dumps({"weight": 1.5, "tuned_on": "val", "objective": "balanced"}))
    h = ER.load_heads(st, "concat", "croma_concat_frozen_ft_heads_s0_X", ER.DEFAULT_CONCAT_ENCODER, None, False, print)
    assert h["encoder"] == "croma_concat_frozen_ft" and h["weight"] == 1.5 and "croma_concat_frozen_ft_v1" in h["verifier_src"]
    enc["v"] = "croma_base"
    with pytest.raises(SystemExit):
        ER.load_heads(st, "concat", "croma_concat_frozen_ft_heads_s0_X", ER.DEFAULT_CONCAT_ENCODER, None, False, print)


def test_real_verifier_json_found_for_the_three_run_ids():
    from app.core.config import get_settings

    st = get_settings()
    want = {"croma_base_heads_s0_20261122T024911": 1.0, "croma_base_reben_ft_ep8_heads_s0_20261122T044317": 0.75,
            "croma_concat_frozen_ft_heads_s0_20261122T045054": 1.5}
    for rid, w in want.items():
        vj = ER.find_verifier_json(st, rid)
        if vj is None:
            pytest.skip("local eval artifacts not present")
        assert json.loads(vj.read_text())["weight"] == w


def _mk_model(seed, in_dim):
    import torch

    torch.manual_seed(seed)
    m = AlignmentModel(HeadConfig(in_dim=in_dim, hidden_dim=12, out_dim=8))
    m.eval()
    return m


def test_parse_modes():
    assert ER.parse_modes(None) == list(P.MODES)
    assert ER.parse_modes(["s2->s1", "s1->s2"]) == [m for m in P.MODES if m in {("s1", "s2"), ("s2", "s1")}]
    assert ER.parse_modes(["s1-s1"]) == [("s1", "s1")]
    with pytest.raises(SystemExit):
        ER.parse_modes(["s1->s3"])


def test_multi_seed_mean_std_and_subsets(tmp_path):
    data = _data(tmp_path)
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            np.save(tmp_path / f"embeddings_{e}_{m}.npy", data.emb[e][m].astype(np.float16))
    data.meta.to_parquet(tmp_path / "meta.parquet", index=False)
    mk = lambda s, w: {"model": _mk_model(s, D), "encoder": "croma_base_reben_ft_ep8", "run_id": f"r_s{s}", "weight": w, "verifier_src": "v"}  # noqa: E731
    heads = {"ft": [mk(0, 1.0), mk(1, 1.0), mk(2, 1.0)]}
    rep = ER.build_reben_report(data=data, heads=heads, eval_id="reben_test_ms", n_boot=10, chunk=32)
    json.dumps(rep)
    enc = rep["encoders"]["ft"]
    assert enc["run_ids"] == ["r_s0", "r_s1", "r_s2"] and enc["run_id"] == "r_s0"
    ms = {a["id"]: a for a in enc["multi_seed"]["ablation"]}
    assert set(ms) == {"A", "B", "C"} and ms["A"]["n_seeds"] == 1 and ms["B"]["n_seeds"] == 3
    key = "s1->s2/pair_mrr"
    vals = [next(a for a in s["ablation"] if a["id"] == "B")["metrics"][key]["value"] for s in enc["multi_seed"]["per_seed"]]
    assert ms["B"]["metrics"][key]["values"] == vals
    assert ms["B"]["metrics"][key]["mean"] == pytest.approx(np.mean(vals))
    assert ms["B"]["metrics"][key]["std"] == pytest.approx(np.std(vals, ddof=1)) and ms["B"]["metrics"][key]["std"] > 0
    assert ms["A"]["metrics"][key]["std"] == 0.0 and ms["A"]["seed_independent"]
    # seed 0 of the multi-seed run == the single-seed run
    single = ER.build_reben_report(data=data, heads={"ft": heads["ft"][0]}, eval_id="reben_test_s", n_boot=10, chunk=32)
    assert single["encoders"]["ft"]["ablation"][1]["metrics"][key] == enc["ablation"][1]["metrics"][key]   # seed 0 == single-seed B
    assert "multi_seed" not in single["encoders"]["ft"] and "ONE training run" in "\n".join(single["notes"])
    md = ER.render_markdown(rep)
    assert "Multi-seed summary" in md and "±" in md and "SEVERAL training runs" in md and "r_s2" in md
    # subsets: configs B,C and two modes only
    sub = ER.build_reben_report(data=data, heads=heads, eval_id="reben_test_sub", n_boot=10, chunk=32, configs=("B", "C"), modes=["s1->s2", "s2->s1"])
    se = sub["encoders"]["ft"]
    assert [a["id"] for a in se["ablation"]] == ["B", "C"] and sub["protocol"]["modes"] == ["s1->s2", "s2->s1"]
    assert {k.split("/")[0] for k in se["ablation"][0]["metrics"]} == {"s1->s2", "s2->s1"}
    assert [a["id"] for a in se["multi_seed"]["ablation"]] == ["B", "C"] and all(a["n_seeds"] == 3 for a in se["multi_seed"]["ablation"])
    md2 = ER.render_markdown(sub)
    assert "s1->s1" not in md2.split("## Notes")[0] and "Subset run" in md2
    only_a = ER.build_reben_report(data=data, heads=heads, eval_id="reben_test_a", n_boot=0, chunk=32, configs=("A",), modes=["s1->s2"])
    assert [a["id"] for a in only_a["encoders"]["ft"]["ablation"]] == ["A"] and "multi_seed" not in only_a["encoders"]["ft"]


def test_load_head_runs_override_and_weight_reuse(tmp_path, monkeypatch):
    import app.training.runs as runs

    model = _model(0)
    monkeypatch.setattr(runs, "load_run", lambda settings, rid: (model, {"encoder": "croma_base"}))
    st = SimpleNamespace(artifacts_dir=tmp_path)
    ev = tmp_path / "eval" / "e0"
    ev.mkdir(parents=True)
    (ev / "report.json").write_text(json.dumps({"run_id": "a_s0"}))
    (ev / "verifier.json").write_text(json.dumps({"weight": 1.0, "tuned_on": "val"}))
    logs = []
    hs = ER.load_head_runs(st, "frozen", ["a_s0", "a_s1", "a_s2"], "croma_base", None, False, logs.append)
    assert [h["weight"] for h in hs] == [1.0, 1.0, 1.0] and "reused" in hs[1]["verifier_src"] and not any("skipped" in l for l in logs)
    hs = ER.load_head_runs(st, "frozen", ["a_s0", "a_s1"], "croma_base", None, False, logs.append, weight_override=2.5)
    assert [h["weight"] for h in hs] == [2.5, 2.5] and "override" in hs[0]["verifier_src"]
    hs = ER.load_head_runs(st, "frozen", ["a_s0", "a_s1"], "croma_base", None, True, logs.append, weight_override=2.5)
    assert [h["weight"] for h in hs] == [None, None]                         # --no-verify wins
    assert ER._run_ids(["a,b", "c"]) == ["a", "b", "c"]


def test_cli_smoke_multi_seed_with_overrides(tmp_path, monkeypatch):
    import app.training.runs as runs

    meta = make_meta(60)
    rng = np.random.default_rng(4)
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            np.save(tmp_path / f"embeddings_{e}_{m}.npy", rng.normal(size=(60, D)).astype(np.float16))
    meta.to_parquet(tmp_path / "meta.parquet", index=False)
    models = {f"r_s{i}": _mk_model(i, D) for i in range(3)}
    monkeypatch.setattr(runs, "load_run", lambda settings, rid: (models[rid], {"encoder": "croma_base"}))
    st = SimpleNamespace(artifacts_dir=tmp_path / "art")
    (tmp_path / "art").mkdir()
    monkeypatch.setattr(ER._common, "init", lambda name: (st, __import__("logging").getLogger("t")))
    monkeypatch.setattr(ER, "eval_dir", lambda s: tmp_path / "art" / "eval")
    rc = ER.main(["--data-dir", str(tmp_path), "--frozen-run-id", "r_s0", "r_s1", "r_s2", "--verifier-weight-frozen", "0.5",
                  "--configs", "B", "C", "--modes", "s1->s2", "--n-boot", "5", "--limit", "50", "--eval-id", "cli"])
    assert rc == 0
    rep = json.loads((tmp_path / "art" / "eval" / "reben_test_cli" / "report.json").read_text())
    enc = rep["encoders"]["frozen"]
    assert enc["verifier"]["weight"] == 0.5 and rep["protocol"]["n_gallery"] == 50 and len(enc["run_ids"]) == 3
    assert (tmp_path / "art" / "eval" / "reben_test_cli" / "report.md").read_text(encoding="utf-8").count("±") > 0
    # single run id keeps the single-seed format
    ER.main(["--data-dir", str(tmp_path), "--frozen-run-id", "r_s0", "--no-verify", "--configs", "B", "--modes", "s1->s2", "--n-boot", "0", "--eval-id", "one"])
    one = json.loads((tmp_path / "art" / "eval" / "reben_test_one" / "report.json").read_text())
    assert "multi_seed" not in one["encoders"]["frozen"] and one["encoders"]["frozen"]["run_id"] == "r_s0"
