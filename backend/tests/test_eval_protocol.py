"""Protocol: gallery/query construction, exclusions, ranking and per-query metrics."""

from __future__ import annotations

import numpy as np
import pytest

from app.evaluation import protocol as P
from app.evaluation import report as R
from app.retrieval.confidence import fit_bundle
from app.training.runs import frozen_embeddings
from test_train_helpers import make_feature_set


@pytest.fixture(scope="module")
def fs():
    return make_feature_set()


def test_same_modal_excludes_self_and_same_location(fs):
    md = P.build_mode(fs, "s1", "s1", "test")
    assert len(md.query_rows) == len(md.gallery_rows) > 10
    haversine = P.haversine_matrix(fs.lat[md.query_rows], fs.lon[md.query_rows], fs.lat[md.gallery_rows], fs.lon[md.gallery_rows])
    assert np.array_equal(md.exclude, haversine <= 1.3)
    qi = np.arange(len(md.query_rows))
    assert md.exclude[qi, qi].all()  # self excluded
    # the co-located twin (same location id) is excluded too
    q0 = md.query_rows[0]
    twin = q0 ^ 1
    assert md.exclude[0, list(md.gallery_rows).index(twin)]
    # a far-away patch is not excluded
    assert (~md.exclude[0]).sum() == len(md.gallery_rows) - 2
    assert (md.pair_col == -1).all()


def test_missing_b03_excluded_from_s2_gallery_and_queries(fs):
    assert fs.split[0] == "train"  # patch 0 lives in train; use that split to look at it
    for q, t in (("s2", "s2"), ("s1", "s2"), ("s2", "s1")):
        md = P.build_mode(fs, q, t, "train")
        if t == "s2":
            assert 0 not in set(md.gallery_rows)
        if q == "s2":
            assert 0 not in set(md.query_rows)
    md = P.build_mode(fs, "s1", "s2", "train")
    assert 0 not in set(md.query_rows)  # cross-modal queries need the pair to exist
    assert 0 in set(P.build_mode(fs, "s1", "s1", "train").query_rows)  # but S1->S1 may use it


def test_cross_modal_has_no_exclusions_and_pairs_aligned(fs):
    md = P.build_mode(fs, "s1", "s2", "test")
    assert not md.exclude.any()
    assert np.array_equal(md.gallery_rows[md.pair_col], md.query_rows)


def test_require_labels_drops_unlabeled(fs):
    md_all = P.build_mode(fs, "s1", "s1", "train")
    md_lab = P.build_mode(fs, "s1", "s1", "train", require_labels=True)
    assert len(md_lab.query_rows) == len(md_all.query_rows) - 4  # patches 1..4
    assert fs.has_labels[md_lab.gallery_rows].all()


def test_pair_ranks_hand_computed():
    md = P.ModeData("s1", "s2", np.arange(3), np.arange(4), np.zeros((3, 4), bool), np.array([0, 1, 2]))
    sim = np.array([[0.9, 0.5, 0.1, 0.0],     # true=.9 -> rank 1
                    [0.8, 0.7, 0.75, 0.0],    # true=.7 -> two higher -> rank 3
                    [0.1, 0.2, 0.3, 0.4]], dtype=np.float32)  # true=.3 -> rank 2
    assert P.pair_ranks(sim, md).tolist() == [1, 3, 2]
    md.exclude[1, 0] = True  # excluded items cannot outrank the pair
    assert P.pair_ranks(sim, md).tolist() == [1, 2, 2]


def test_semantic_metrics_hand_computed():
    md = P.ModeData("s1", "s2", np.array([0]), np.arange(4), np.zeros((1, 4), bool), np.array([0]))
    sim = np.array([[0.9, 0.8, 0.7, 0.1]], dtype=np.float32)
    yq = np.array([[1, 0]], dtype=np.float32)
    yg = np.array([[1, 0], [0, 1], [1, 1], [0, 1]], dtype=np.float32)
    rk = P.rank_candidates(sim, md.exclude)
    out = P.semantic_metrics(rk, md, yq, yg)
    assert rk.cand[0].tolist() == [0, 1, 2, 3]
    assert out["precision@5"][0] == pytest.approx(2 / 5)
    assert out["recall@5"][0] == pytest.approx(1.0)
    assert out["map@5"][0] == pytest.approx((1 + 2 / 3) / 2)
    # jaccard gains [1, 0, .5, 0]; ideal [1, .5, 0, 0]
    dcg = 1 + 0.5 / np.log2(4)
    idcg = 1 + 0.5 / np.log2(3)
    assert out["ndcg@10"][0] == pytest.approx(dcg / idcg)


def _strict_example():
    yq = np.array([[1, 1, 0]], dtype=np.float32)
    # Jaccard with the query: 1.0, 0.5, 1/3 (shares a label but NOT strict), 0.0
    yg = np.array([[1, 1, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype=np.float32)
    sim = np.array([[0.9, 0.8, 0.7, 0.1]], dtype=np.float32)
    return yq, yg, sim


def test_strict_relevance_hand_computed():
    yq, yg, sim = _strict_example()
    md = P.ModeData("s1", "s2", np.array([0]), np.arange(4), np.zeros((1, 4), bool), np.array([0]))
    out = P.semantic_metrics(P.rank_candidates(sim, md.exclude), md, yq, yg)
    # any shared label: items 0,1,2 relevant
    assert out["precision@5"][0] == pytest.approx(3 / 5)
    # strict (J >= 0.5): items 0,1 relevant (J == 0.5 counts), item 2 (J = 1/3) does not
    assert out["strict_precision@5"][0] == pytest.approx(2 / 5)
    assert out["strict_recall@5"][0] == pytest.approx(1.0)
    assert out["strict_f1@5"][0] == pytest.approx(2 * 0.4 * 1.0 / 1.4)
    assert out["strict_map@5"][0] == pytest.approx(1.0)
    # raising the threshold to 0.9 keeps only the identical label set
    hi = P.semantic_metrics(P.rank_candidates(sim, md.exclude), md, yq, yg, strict_jaccard=0.9)
    assert hi["strict_precision@5"][0] == pytest.approx(1 / 5)
    for k in P.K_VALUES:
        for name in ("precision", "recall", "f1", "map"):
            assert f"strict_{name}@{k}" in out


def test_base_rates_hand_computed():
    yq, yg, sim = _strict_example()
    md = P.ModeData("s1", "s2", np.array([0]), np.arange(4), np.zeros((1, 4), bool), np.array([0]))
    out = P.semantic_metrics(P.rank_candidates(sim, md.exclude), md, yq, yg)
    assert out["base_rate"][0] == pytest.approx(3 / 4)
    assert out["strict_base_rate"][0] == pytest.approx(2 / 4)
    # excluded gallery items leave both the numerator and the denominator
    excl = np.array([[True, False, False, False]])
    md2 = P.ModeData("s1", "s1", np.array([0]), np.arange(4), excl, np.array([-1]))
    out2 = P.semantic_metrics(P.rank_candidates(sim, excl), md2, yq, yg)
    assert out2["base_rate"][0] == pytest.approx(2 / 3)
    assert out2["strict_base_rate"][0] == pytest.approx(1 / 3)


def test_grid_edge_warning_and_extended_grid():
    assert R.WEIGHT_GRID[-1] >= 12.0 and 3.0 in R.WEIGHT_GRID
    assert R.grid_edge_warning(12.0, R.WEIGHT_GRID) is not None
    assert "largest" in R.grid_edge_warning(12.0, R.WEIGHT_GRID)
    assert R.grid_edge_warning(1.5, R.WEIGHT_GRID) is None
    assert R.grid_edge_warning(0.0, R.WEIGHT_GRID) is None


def test_total_ram_positive():
    ram = R.total_ram_bytes()
    assert ram is not None and ram > 2**28
    assert "0.0 GB" not in R.hardware_string()


def test_semantic_metrics_respect_exclusion():
    # the best-scoring relevant item is excluded -> must not be counted as relevant nor as retrievable
    excl = np.array([[True, False, False]])
    md = P.ModeData("s1", "s1", np.array([0]), np.arange(3), excl, np.array([-1]))
    sim = np.array([[0.9, 0.5, 0.4]], dtype=np.float32)
    yq = np.array([[1, 0]], dtype=np.float32)
    yg = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    rk = P.rank_candidates(sim, excl)
    assert rk.cand[0][:2].tolist() == [1, 2] and rk.valid[0].tolist() == [True, True, False]
    out = P.semantic_metrics(rk, md, yq, yg)
    assert out["recall@5"][0] == pytest.approx(1.0)  # only item 1 is relevant and not excluded
    assert out["precision@5"][0] == pytest.approx(1 / 5)


def test_rank_candidates_semantic_rerank_reorders_top_m():
    sim = np.array([[0.90, 0.89, 0.50, 0.10]])
    sem = np.array([[0.0, 1.0, 0.0, 0.0]])
    plain = P.rank_candidates(sim, np.zeros((1, 4), bool))
    fused = P.rank_candidates(sim, np.zeros((1, 4), bool), sem, weight=0.5, depth=3)
    assert plain.cand[0].tolist() == [0, 1, 2, 3]
    assert fused.cand[0].tolist() == [1, 0, 2]          # 0.89+0.5 > 0.90; depth 3 -> item 3 never considered
    assert fused.fused[0, 0] == pytest.approx(1.39)


def test_evaluate_all_modes_and_report_schema(fs):
    emb = frozen_embeddings(fs)
    report, bundle, verifier = R.build_report(fs=fs, run_id="frozen_synth", frozen_emb=emb, heads=None, n_boot=50)
    assert verifier is None and report["headline_config"] == "A"
    assert {(m["query"], m["target"]) for m in report["modes"]} == set(P.MODES)
    cross = [m for m in report["modes"] if m["kind"] == "cross_modal"]
    same = [m for m in report["modes"] if m["kind"] == "same_modal"]
    for m in cross:
        v = m["metrics"]["pair_recall@10"]
        assert 0 <= v["ci_low"] <= v["value"] <= v["ci_high"] <= 1
        assert v["value"] >= m["metrics"]["pair_recall@5"]["value"] >= m["metrics"]["pair_recall@1"]["value"]
        assert "pair_mrr" in m["metrics"]
    for m in same:
        assert "pair_recall@1" not in m["metrics"] and "map@10" in m["metrics"]
    assert report["ablation"][0]["id"] == "A" and "s1->s2/map@10" in report["ablation"][0]["metrics"]
    for m in report["modes"]:
        for k in ("strict_precision@10", "strict_recall@10", "strict_f1@10", "strict_map@10", "base_rate", "strict_base_rate"):
            assert k in m["metrics"]
        assert m["metrics"]["strict_base_rate"]["value"] <= m["metrics"]["base_rate"]["value"]
    assert "s1->s2/strict_map@10" in report["ablation"][0]["metrics"]
    assert report["protocol"]["strict_jaccard"] == 0.5
    md_text = R.render_markdown(report)
    assert "strict_precision@10" in md_text and "Jaccard" in md_text
    assert report["confidence"]["ece"] >= 0 and len(report["confidence"]["bins"]) == 15
    assert bundle.no_semantic is not None and bundle.with_semantic is None
    assert report["hardware"] and report["protocol"]["split"] == "grouped_v1:test"
    # the synthetic modalities use unrelated random maps, so FROZEN features are unaligned: ~chance (10 / gallery)
    gal = cross[0]["gallery_size"]
    assert cross[0]["metrics"]["pair_recall@10"]["value"] < 10 / gal + 0.25


def test_fit_bundle_degenerate_labels():
    rows = {k: np.array([0.5, 0.6]) for k in ("similarity", "semantic", "rank", "margin")}
    rows["y"] = np.array([0.0, 0.0])
    b = fit_bundle(rows, rows)
    p = b.no_semantic.predict_proba(np.array([[0.5, 1.0, 0.0]]))
    assert 0 < p[0] < 0.5


# ------------------------------------------------------------------ balanced weight objective
def test_balanced_objective_formula():
    assert R.balanced_objective(0.4, 0.8) == pytest.approx(0.6)
    assert R.balanced_objective(0.0, 1.0) == pytest.approx(0.5)


def _fake_results(w):
    """Synthetic VAL curves: loose mAP rises with w up to 6 (saturating), pair recall collapses for w > 1,
    strict mAP rises mildly."""
    from types import SimpleNamespace as NS

    loose = {0.0: 0.80, 1.0: 0.84, 6.0: 0.86}[w]
    strict = {0.0: 0.20, 1.0: 0.26, 6.0: 0.27}[w]
    pair = {0.0: 0.96, 1.0: 0.95, 6.0: 0.70}[w]
    sem = {"map@10": np.array([loose]), "strict_map@10": np.array([strict])}
    cross = NS(pair={"pair_recall@10": np.array([pair])}, semantic=sem)
    same = NS(pair={}, semantic=sem)
    return {("s1", "s1"): same, ("s2", "s2"): same, ("s1", "s2"): cross, ("s2", "s1"): cross}


def test_balanced_picks_smaller_weight_than_loose_map(monkeypatch):
    monkeypatch.setattr(R, "run_modes", lambda fs, split, emb, probs=None, weight=None, strict_jaccard=0.5:
                        (_ for _ in ()).throw(AssertionError(split)) if split != "val" else _fake_results(weight))
    grid = (0.0, 1.0, 6.0)
    w_loose, t_loose = R.tune_weight(None, {}, {}, grid, objective="loose_map")
    w_bal, t_bal = R.tune_weight(None, {}, {}, grid, objective="balanced")
    assert w_loose == 6.0
    assert w_bal == 1.0
    row = {r["weight"]: r for r in t_bal}[1.0]
    assert row["objective"] == pytest.approx(0.5 * 0.26 + 0.5 * 0.95)
    assert row["val_strict_map@10"] == pytest.approx(0.26) and row["val_pair_recall@10"] == pytest.approx(0.95)
    assert row["val_map@10"] == pytest.approx(0.84)
    assert t_bal == t_loose or [r["weight"] for r in t_bal] == [0.0, 1.0, 6.0]


def test_select_weight_ties_prefer_smaller_and_rejects_unknown():
    tab = [{"weight": 0.0, "objective": 0.5, "val_map@10": 0.5}, {"weight": 2.0, "objective": 0.5, "val_map@10": 0.5}]
    assert R.select_weight(tab, "balanced") == 0.0
    assert R.select_weight([{"weight": 1.0, "objective": float("nan"), "val_map@10": 0.1}], "balanced") == 0.0
    with pytest.raises(ValueError):
        R.select_weight(tab, "nope")


def test_report_records_objective_and_marks_selected(fs):
    from app.training.heads import AlignmentModel  # noqa: F401  (import check only)
    rng = np.random.default_rng(0)
    emb = {m: rng.normal(size=(fs.n, 8)).astype(np.float32) for m in ("s1", "s2")}
    probs = {m: rng.random((fs.n, 19)).astype(np.float32) for m in ("s1", "s2")}
    rep, _, ver = R.build_report(fs=fs, run_id="x", frozen_emb=frozen_embeddings(fs), heads=(emb, probs), n_boot=0)
    assert rep["protocol"]["weight_objective"]["name"] == "balanced"
    assert "pair_recall@10" in rep["protocol"]["weight_objective"]["formula"]
    assert ver["weight"] in R.WEIGHT_GRID and all("objective" in g for g in ver["grid"])
    md = R.render_markdown(rep)
    assert md.count("**selected**") == 1 and "val strict mAP@10" in md
