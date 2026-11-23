"""Config C': semantic verification with PREDICTED candidate labels (no candidate ground truth in the ranking)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.evaluation import protocol as P
from app.evaluation import report as R
from app.training.runs import frozen_embeddings
from test_train_helpers import make_feature_set


@pytest.fixture(scope="module")
def fs():
    return make_feature_set()


@pytest.fixture(scope="module")
def heads(fs):
    rng = np.random.default_rng(0)
    emb = {m: rng.normal(size=(fs.n, 8)).astype(np.float32) for m in ("s1", "s2")}
    emb = {m: e / np.linalg.norm(e, axis=1, keepdims=True) for m, e in emb.items()}
    probs = {m: rng.random((fs.n, 19)).astype(np.float32) for m in ("s1", "s2")}
    return emb, probs


def test_predicted_label_sets_threshold_and_top1_fallback():
    p = np.array([[0.9, 0.2, 0.6], [0.1, 0.4, 0.3], [0.5, 0.5, 0.0]])
    y = P.predicted_label_sets(p)
    assert y.tolist() == [[1, 0, 1], [0, 1, 0], [1, 1, 0]]  # row 1: none >= 0.5 -> argmax kept; 0.5 counts
    assert P.predicted_label_sets(np.zeros((0, 3))).shape == (0, 3)


def test_candidate_labels_sources(fs, heads):
    _, probs = heads
    rows = np.arange(10)
    assert np.array_equal(P.candidate_labels(fs, probs, "s2", rows, "catalog"), fs.y19[rows])
    pred = P.candidate_labels(fs, probs, "s2", rows, "predicted")
    assert np.array_equal(pred, P.predicted_label_sets(probs["s2"][rows]))  # target modality's head
    assert (pred.sum(axis=1) >= 1).all()
    with pytest.raises(ValueError):
        P.candidate_labels(fs, None, "s2", rows, "predicted")
    with pytest.raises(ValueError):
        P.candidate_labels(fs, probs, "s2", rows, "nope")


def test_predicted_verification_ignores_candidate_ground_truth(fs, heads):
    """Scrambling the catalogue labels must not change C' rankings, but does change C rankings."""
    import dataclasses

    emb, probs = heads
    rng = np.random.default_rng(1)
    fs2 = dataclasses.replace(fs, y19=fs.y19[rng.permutation(fs.n)])
    a = P.evaluate_mode(fs, "s1", "s2", "test", emb, probs, 2.0, verify_labels="predicted")
    b = P.evaluate_mode(fs2, "s1", "s2", "test", emb, probs, 2.0, verify_labels="predicted")
    np.testing.assert_array_equal(a.pair["pair_recall@10"], b.pair["pair_recall@10"])
    # ranking of the labelled-only gallery is identical where the labelled sets coincide (same has_labels)
    np.testing.assert_array_equal(a.sem_ranking.cand, b.sem_ranking.cand)
    c1 = P.evaluate_mode(fs, "s1", "s2", "test", emb, probs, 2.0)
    c2 = P.evaluate_mode(fs2, "s1", "s2", "test", emb, probs, 2.0)
    assert not np.array_equal(c1.sem_ranking.cand, c2.sem_ranking.cand)


def test_catalog_default_is_unchanged(fs, heads):
    emb, probs = heads
    for q, t in P.MODES:
        a = P.evaluate_mode(fs, q, t, "test", emb, probs, 1.0)
        b = P.evaluate_mode(fs, q, t, "test", emb, probs, 1.0, verify_labels="catalog")
        np.testing.assert_array_equal(a.sem_ranking.cand, b.sem_ranking.cand)
    with pytest.raises(ValueError):
        P.evaluate_mode(fs, "s1", "s2", "test", emb, probs, 1.0, verify_labels="bad")


def test_report_default_has_no_c_prime(fs, heads):
    rep, _, ver = R.build_report(fs=fs, run_id="x", frozen_emb=frozen_embeddings(fs), heads=heads, n_boot=0)
    assert [a["id"] for a in rep["ablation"]] == ["A", "B", "C"]
    assert "verifier_predicted" not in rep and rep["protocol"]["verify_labels"] == "catalog"


def test_report_with_predicted_adds_c_prime_tuned_on_val(fs, heads, monkeypatch):
    calls = []
    orig = R.run_modes

    def spy(fs_, split, emb, probs=None, weight=None, strict_jaccard=0.5, verify_labels="catalog"):
        calls.append((split, weight, verify_labels))
        return orig(fs_, split, emb, probs, weight, strict_jaccard, verify_labels=verify_labels)

    monkeypatch.setattr(R, "run_modes", spy)
    base, _, ver_base = R.build_report(fs=fs, run_id="x", frozen_emb=frozen_embeddings(fs), heads=heads, n_boot=0)
    rep, _, ver = R.build_report(fs=fs, run_id="x", frozen_emb=frozen_embeddings(fs), heads=heads, n_boot=0,
                                 verify_labels="predicted")
    ids = [a["id"] for a in rep["ablation"]]
    assert ids == ["A", "B", "C", "C'"]
    # A/B/C, headline and verifier unchanged by the option
    assert rep["headline_config"] == "C" and ver["weight"] == ver_base["weight"]
    for i in range(3):
        assert rep["ablation"][i]["metrics"] == base["ablation"][i]["metrics"]
    assert rep["modes"] == base["modes"]
    vp = rep["verifier_predicted"]
    assert vp["config"] == "C'" and vp["tuned_on"] == "val" and vp["weight"] in R.WEIGHT_GRID
    assert len(vp["grid"]) == len(R.WEIGHT_GRID) and vp["candidate_labels"] == "predicted"
    # predicted-label tuning only touched VAL; TEST was scored once with the selected weight
    pred_calls = [c for c in calls if c[2] == "predicted"]
    assert [c for c in pred_calls if c[0] == "test"] == [("test", vp["weight"], "predicted")]
    assert sum(c[0] == "val" for c in pred_calls) == len(R.WEIGHT_GRID)
    assert rep["protocol"]["verify_labels"] == "catalog+predicted"
    cp = rep["ablation"][3]["metrics"]
    assert "s1->s2/pair_recall@10" in cp and "s1->s1/strict_map@10" in cp
    md = R.render_markdown(rep)
    assert "### C':" in md and "config C'" in md and md.count("**selected**") == 2
    json.dumps(rep)  # serialisable


def test_frozen_report_with_predicted_notes_and_skips(fs):
    rep, _, ver = R.build_report(fs=fs, run_id="f", frozen_emb=frozen_embeddings(fs), heads=None, n_boot=0,
                                 verify_labels="predicted")
    assert ver is None and [a["id"] for a in rep["ablation"]] == ["A"]
    assert any("C'" in n for n in rep["notes"])


def test_aggregate_seeds_ablation_metrics(fs, heads):
    emb, probs = heads
    reps = [R.build_report(fs=fs, run_id=f"s{i}", frozen_emb=frozen_embeddings(fs), heads=(emb, probs), n_boot=0,
                           fixed_weight=1.0, verify_labels="predicted")[0] for i in range(2)]
    agg = R.aggregate_seeds(reps)
    am = agg["ablation_metrics"]
    assert set(am) == {"A", "B", "C", "C'"}
    d = am["C'"]["s1->s2/pair_recall@10"]
    assert d["n"] == 2 and d["std"] == pytest.approx(0.0)  # identical inputs
    reps[0]["seeds"] = agg
    assert "Ablation configs over seeds" in R.render_markdown(reps[0])
    # without C' the seeds block keeps its old shape
    plain = [R.build_report(fs=fs, run_id="p", frozen_emb=frozen_embeddings(fs), heads=heads, n_boot=0,
                            fixed_weight=1.0)[0]] * 2
    assert "ablation_metrics" not in R.aggregate_seeds(plain)


def test_api_schema_accepts_c_prime_report(fs, heads):
    from app.api.schemas import EvaluationResponse

    rep, _, _ = R.build_report(fs=fs, run_id="x", frozen_emb=frozen_embeddings(fs), heads=heads, n_boot=0,
                               fixed_weight=1.0, verify_labels="predicted")
    out = EvaluationResponse.model_validate(rep).model_dump()
    assert [a["id"] for a in out["ablation"]] == ["A", "B", "C", "C'"]
    assert out["verifier_predicted"]["weight"] == 1.0


def test_limit_splits_smoke_helper(fs):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate as E

    assert E.limit_splits(fs, None) is fs
    small = E.limit_splits(fs, 5)
    for s in ("train", "val", "test"):
        assert (small.split == s).sum() == min(5, (fs.split == s).sum())
    assert (fs.split != "").sum() > (small.split != "").sum()  # original untouched
