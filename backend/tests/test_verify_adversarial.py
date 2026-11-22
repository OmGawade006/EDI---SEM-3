"""Adversarial verification tests (independent re-derivations; written by the verifier role).

* InfoNCE false-negative masking compared with a from-scratch numpy computation.
* Metrics compared with brute-force loops.
* The engine never returns the query or same-location patches, swept over many queries and all modes.
* 12-band order and S1 handling agree across backend, cache, features and the Kaggle script.
* Evaluation protocol: test split never used for selection (val-only tuning/fitting).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from app.data.geo import haversine_km
from app.evaluation import metrics as M
from app.evaluation import protocol as P
from app.evaluation import report as R
from app.models.croma import CROMA_S2_BANDS, croma_norm_params, preprocess_s1, preprocess_s2
from app.preprocessing.sentinel2 import S2_BANDS_CROMA
from app.retrieval.builder import build_index_dir
from app.retrieval.engine import RetrievalEngine
from app.training.heads import AlignmentModel, HeadConfig, alignment_loss, info_nce, same_location_mask
from app.training.runs import embed_all, frozen_embeddings, load_run, run_path
from app.training.trainer import TrainConfig, train_heads
from test_train_helpers import fresh_settings, make_catalog, make_feature_set


# ------------------------------------------------------------------ InfoNCE masking
def _manual_nce(z1: np.ndarray, z2: np.ndarray, scale: float, same: np.ndarray) -> float:
    """Symmetric InfoNCE; for row i the denominator holds the positive plus negatives j != i with not same[i, j]."""
    n = len(z1)
    logits = scale * z1 @ z2.T
    def one_direction(lg: np.ndarray) -> float:
        tot = 0.0
        for i in range(n):
            keep = [j for j in range(n) if j == i or not same[i, j]]
            den = sum(math.exp(lg[i, j]) for j in keep)
            tot += -(lg[i, i] - math.log(den))
        return tot / n
    return 0.5 * (one_direction(logits) + one_direction(logits.T))


def test_infonce_mask_matches_manual_with_shared_location():
    torch.manual_seed(1)
    z1 = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    z2 = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    # items 1 and 3 share a location (0.3 km apart); others are far away
    lat = torch.tensor([40.0, 41.0, 42.0, 41.0 + 0.3 / 111.19, 43.0])
    lon = torch.tensor([10.0, 11.0, 12.0, 11.0, 13.0])
    same = same_location_mask(lat, lon).numpy()
    assert same[1, 3] and same[3, 1] and same.sum() == 5 + 2
    scale = 14.0
    got = info_nce(z1, z2, torch.tensor(scale), torch.as_tensor(same)).item()
    want = _manual_nce(z1.numpy().astype(np.float64), z2.numpy().astype(np.float64), scale, same)
    assert got == pytest.approx(want, rel=1e-5)
    unmasked = _manual_nce(z1.numpy().astype(np.float64), z2.numpy().astype(np.float64), scale, np.eye(5, dtype=bool))
    assert got != pytest.approx(unmasked, rel=1e-6)  # the mask really changes the loss


def test_infonce_masked_entry_value_is_irrelevant():
    """The value of a same-location off-diagonal logit must not matter: loss equals the manual masked loss
    whether that logit is at its maximum (+1) or minimum (-1)."""
    torch.manual_seed(2)
    z1 = torch.nn.functional.normalize(torch.randn(4, 6), dim=1).requires_grad_(True)
    z2 = torch.nn.functional.normalize(torch.randn(4, 6), dim=1)
    fn = torch.zeros(4, 4, dtype=torch.bool)
    fn[0, 1] = fn[1, 0] = True
    base = info_nce(z1, z2, torch.tensor(10.0), fn).item()
    # moving z2[1] along z1[0]'s direction changes logits[0,1] only through the masked entry and logits[1,1]...
    # so instead verify directly: loss with item-1 pair replaced by a hugely similar pair is unchanged when masked
    z2b = z2.clone()
    z2b[1] = z1[0].detach()                      # logit[0,1] becomes 1 (the maximum)
    z2c = z2.clone()
    z2c[1] = -z1[0].detach()                     # logit[0,1] becomes -1 (the minimum)
    # row-0 and column-0 terms ignore the masked entry; only logits[1,1]/[1,*] terms differ between b and c,
    # so compare against a manual computation that drops the masked entries
    for z2x in (z2b, z2c):
        got = info_nce(z1, z2x, torch.tensor(10.0), fn).item()
        want = _manual_nce(z1.detach().numpy().astype(np.float64), z2x.numpy().astype(np.float64), 10.0, fn.numpy())
        assert got == pytest.approx(want, rel=1e-5)
    assert base == base  # finite


def test_alignment_loss_uses_haversine_mask_end_to_end():
    torch.manual_seed(3)
    m = AlignmentModel(HeadConfig(in_dim=8, dropout=0.0)).eval()
    x1, x2 = torch.randn(4, 8), torch.randn(4, 8)
    lat = torch.tensor([45.0, 45.0 + 0.5 / 111.19, 46.0, 47.0])  # items 0 and 1 are 0.5 km apart
    lon = torch.tensor([10.0, 10.0, 10.0, 10.0])
    y = torch.zeros(4, 19)
    out_mask = alignment_loss(m, x1, x2, lat, lon, y, torch.zeros(4, dtype=torch.bool), use_false_negative_mask=True)
    z1, z2 = m.encode("s1", x1), m.encode("s2", x2)
    same = same_location_mask(lat, lon).numpy()
    want = _manual_nce(z1.detach().numpy().astype(np.float64), z2.detach().numpy().astype(np.float64),
                       float(m.logit_scale), same)
    assert out_mask["nce"].item() == pytest.approx(want, rel=1e-4)


# ------------------------------------------------------------------ metrics vs brute force
def test_metrics_vs_bruteforce_random():
    rng = np.random.default_rng(0)
    Q, K, G = 30, 20, 60
    rel_full = rng.random((Q, G)) < 0.2
    n_rel = rel_full.sum(1)
    order = np.argsort(rng.random((Q, G)), axis=1)[:, :K]
    rel = np.take_along_axis(rel_full, order, axis=1)
    for k in (5, 10, 20):
        p, r, f, ap = (M.precision_at_k(rel, k), M.recall_at_k(rel, n_rel, k), M.f1_at_k(rel, n_rel, k),
                       M.average_precision_at_k(rel, n_rel, k))
        for q in range(Q):
            hits = int(rel[q, :k].sum())
            assert p[q] == pytest.approx(hits / k)
            if n_rel[q] == 0:
                assert math.isnan(r[q]) and math.isnan(ap[q])
                continue
            assert r[q] == pytest.approx(hits / n_rel[q])
            pr = hits / k
            rc = hits / n_rel[q]
            assert f[q] == pytest.approx(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
            s, c = 0.0, 0
            for i in range(k):
                if rel[q, i]:
                    c += 1
                    s += c / (i + 1)
            assert ap[q] == pytest.approx(s / min(n_rel[q], k))
    gain_full = rng.random((Q, G)) * rel_full
    gain = np.take_along_axis(gain_full, order, axis=1)
    ideal = -np.sort(-gain_full, axis=1)[:, :10]
    nd = M.ndcg_at_k(gain, ideal, 10)
    for q in range(Q):
        dcg = sum(gain[q, i] / math.log2(i + 2) for i in range(10))
        idcg = sum(ideal[q, i] / math.log2(i + 2) for i in range(10))
        if idcg == 0:
            assert math.isnan(nd[q])
        else:
            assert nd[q] == pytest.approx(dcg / idcg)


def test_pair_rank_brute_force_and_ties():
    rng = np.random.default_rng(1)
    fs = make_feature_set(n=60)
    emb = {"s1": rng.normal(size=(60, 8)).astype(np.float32), "s2": rng.normal(size=(60, 8)).astype(np.float32)}
    md = P.build_mode(fs, "s1", "s2", "train")
    sim = P.similarity(emb, md)
    ranks = P.pair_ranks(sim, md)
    for qi in range(len(md.query_rows)):
        true = sim[qi, md.pair_col[qi]]
        assert ranks[qi] == 1 + sum(1 for g in range(sim.shape[1]) if sim[qi, g] > true)


# ------------------------------------------------------------------ evaluation protocol: leak freedom
def test_same_modal_gallery_never_contains_query_or_neighbours_all_rows():
    fs = make_feature_set(n=120)
    for mod in ("s1", "s2"):
        md = P.build_mode(fs, mod, mod, "test")
        for qi, qrow in enumerate(md.query_rows):
            for gi, grow in enumerate(md.gallery_rows):
                d = haversine_km(fs.lat[qrow], fs.lon[qrow], fs.lat[grow], fs.lon[grow])
                if qrow == grow or d <= 1.3:
                    assert md.exclude[qi, gi]
                else:
                    assert not md.exclude[qi, gi]


def test_ranking_never_returns_excluded_items():
    fs = make_feature_set(n=120)
    rng = np.random.default_rng(0)
    emb = {m: rng.normal(size=(fs.n, 8)).astype(np.float32) for m in ("s1", "s2")}
    md = P.build_mode(fs, "s1", "s1", "test", require_labels=True)
    sim = P.similarity(emb, md)
    rk = P.rank_candidates(sim, md.exclude, rng.random(sim.shape), 0.5, depth=20)
    for qi in range(len(md.query_rows)):
        for c, v in zip(rk.cand[qi], rk.valid[qi]):
            if v:
                assert not md.exclude[qi, c]


def test_report_tunes_only_on_val_test_labels_do_not_change_weight_or_confidence(tmp_path):
    """Scrambling TEST labels/features must leave the VAL-tuned weight and the confidence model unchanged."""
    fs = make_feature_set(n=160)
    settings = fresh_settings(tmp_path)
    out = run_path(settings, "r0")
    train_heads(fs, TrainConfig(encoder="synth", epochs=4, lr=2e-3, batch_size=32, patience=5), out, extra_config={"run_id": "r0"})
    model, _ = load_run(settings, "r0")
    emb, probs = embed_all(model, fs)
    rep1, b1, v1 = R.build_report(fs=fs, run_id="r0", frozen_emb=frozen_embeddings(fs), heads=(emb, probs), n_boot=0)
    test = fs.split == "test"
    rng = np.random.default_rng(9)
    fs2 = make_feature_set(n=160)
    fs2.y19[test] = rng.permutation(fs2.y19[test])           # destroy the TEST label structure only
    emb2 = {m: v.copy() for m, v in emb.items()}
    for m in emb2:
        emb2[m][test] = rng.normal(size=emb2[m][test].shape)
        emb2[m][test] /= np.linalg.norm(emb2[m][test], axis=1, keepdims=True)
    rep2, b2, v2 = R.build_report(fs=fs2, run_id="r0", frozen_emb=frozen_embeddings(fs2), heads=(emb2, probs), n_boot=0)
    assert v1["weight"] == v2["weight"] and v1["grid"] == v2["grid"]
    assert b1.to_dict() == b2.to_dict()
    # ... while the test numbers themselves do change
    k = "s1->s2/pair_recall@10"
    a1 = {a["id"]: a["metrics"] for a in rep1["ablation"]}["B"][k]["value"]
    a2 = {a["id"]: a["metrics"] for a in rep2["ablation"]}["B"][k]["value"]
    assert a1 != a2


# ------------------------------------------------------------------ engine: never the query / same location
def test_engine_sweep_no_query_no_same_location(tmp_path):
    fs = make_feature_set(n=160)
    settings = fresh_settings(tmp_path)
    out = run_path(settings, "r0")
    train_heads(fs, TrainConfig(encoder="synth", epochs=3, lr=2e-3, batch_size=32, patience=5), out, extra_config={"run_id": "r0"})
    model, _ = load_run(settings, "r0")
    emb, probs = embed_all(model, fs)
    cat = make_catalog(fs)
    build_index_dir(settings, fs, emb, probs, version="v", run_id="r0", embedding="heads", backend="numpy",
                    verification_weight=0.5, heads_path=out / "heads.pt", eval_id="r0")
    eng = RetrievalEngine.load(settings, catalog=cat)
    assert eng is not None
    by = {p: i for i, p in enumerate(fs.patch_ids)}
    for qi in range(0, fs.n, 3):
        pid = fs.patch_ids[qi]
        for q in ("s1", "s2"):
            if not fs.has(q)[qi]:
                continue
            for t in ("s1", "s2"):
                res = eng.search(pid, q, t, top_k=50)["results"]
                for r in res:
                    j = by[r["patch_id"]]
                    assert r["patch_id"] != pid
                    assert haversine_km(fs.lat[qi], fs.lon[qi], fs.lat[j], fs.lon[j]) > 1.3
                    assert fs.has(t)[j]
                # with the filter off, same-modal still never returns the query
                res2 = eng.search(pid, q, t, top_k=50, filters={"exclude_same_location": False})["results"]
                if q == t:
                    assert pid not in {r["patch_id"] for r in res2}


# ------------------------------------------------------------------ preprocessing / band order contract
def test_croma_preprocess_matches_readme_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 12, 6, 6)).astype(np.float32) * 400 + 1000
    mean, std = rng.uniform(800, 1200, 12), rng.uniform(200, 500, 12)
    got = preprocess_s2(x, mean, std).numpy()
    for c in range(12):
        lo, hi = mean[c] - 2 * std[c], mean[c] + 2 * std[c]
        want = np.clip((x[:, c] - lo) / (hi - lo), 0, 1)
        np.testing.assert_allclose(got[:, c], want, atol=1e-5)
    assert got.min() >= 0 and got.max() <= 1
    lo, hi = croma_norm_params(mean, std)
    np.testing.assert_allclose(hi - lo, 4 * std, rtol=1e-5)
    s1 = preprocess_s1(rng.normal(-15, 5, (1, 2, 4, 4)), [-15, -22], [5, 6])
    assert s1.shape == (1, 2, 4, 4) and float(s1.min()) >= 0 and float(s1.max()) <= 1


def test_band_order_identical_everywhere():
    from app.data.paths import S2_BANDS_ALL

    expected = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
    assert tuple(CROMA_S2_BANDS) == tuple(S2_BANDS_CROMA) == tuple(S2_BANDS_ALL) == expected
    kpath = Path(__file__).resolve().parents[2] / "kaggle" / "reben_finetune.py"
    spec = importlib.util.spec_from_file_location("reben_ft_verify", kpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert tuple(mod.CROMA_S2_BANDS) == expected
    # concatenated native-resolution storage order permuted into CROMA order must reproduce the band names
    cat = [b for g in ("s2_10", "s2_20", "s2_60") for b in mod.S2_GROUPS[g][0]]
    assert tuple(cat[i] for i in mod.S2_TO_CROMA_PERM) == expected
    assert tuple(mod.S1_BANDS) == ("VV", "VH")


def test_kaggle_s1_inputs_match_backend_clipping():
    """The Kaggle script must feed the encoder the same clipped-dB S1 the backend cache holds (train/inference match)."""
    kpath = Path(__file__).resolve().parents[2] / "kaggle" / "reben_finetune.py"
    spec = importlib.util.spec_from_file_location("reben_ft_verify2", kpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    from app.preprocessing.sentinel1 import CLIP_RANGE_DB

    raw = np.zeros((1, 2, 4, 4), np.float32)
    raw[0, 0] = np.linspace(-40, 5, 16).reshape(4, 4)     # VV, beyond both clip bounds
    raw[0, 1] = np.linspace(-45, 5, 16).reshape(4, 4)     # VH
    raw[0, 0, 0, 0] = np.nan
    mean1, std1 = np.array([-15.0, -22.0]), np.array([5.0, 6.0])
    batch = {"s1": torch.from_numpy(raw).half(), "s2_10": torch.zeros(1, 4, 120, 120, dtype=torch.int16),
             "s2_20": torch.zeros(1, 6, 60, 60, dtype=torch.int16), "s2_60": torch.zeros(1, 2, 20, 20, dtype=torch.int16)}
    stats = {"s1": {"mean": mean1, "std": std1}, "s2": {"mean": np.full(12, 1000.0), "std": np.full(12, 300.0)}}
    s1, _ = mod.to_croma_inputs(batch, stats, torch.device("cpu"), aug=False)
    ref = raw.copy()
    for c, pol in enumerate(("VV", "VH")):
        lo, hi = CLIP_RANGE_DB[pol]
        ref[0, c] = np.clip(np.nan_to_num(ref[0, c], nan=lo, posinf=hi, neginf=lo), lo, hi)
    want = preprocess_s1(ref.astype(np.float16).astype(np.float32), mean1, std1)
    # the shard stores float16, so the reference is quantised the same way
    assert torch.allclose(s1[:, :, 1:, :], want[:, :, 1:, :], atol=2e-3)
    assert torch.allclose(s1[0, :, 0, 0], want[0, :, 0, 0], atol=2e-3)
