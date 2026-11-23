"""scripts/tune_verifier_gallery.py: cross-split gallery protocol, consistency with report.tune_weight, outputs."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tune_verifier_gallery as T  # noqa: E402

from app.evaluation import protocol as P  # noqa: E402
from app.evaluation import report as R  # noqa: E402
from app.training.heads import AlignmentModel, HeadConfig  # noqa: E402
from app.training.runs import frozen_embeddings  # noqa: E402
from test_train_helpers import fresh_settings, make_feature_set  # noqa: E402


@pytest.fixture(scope="module")
def fs():
    return make_feature_set(n=240, dim=32, seed=1)


@pytest.fixture(scope="module")
def emb_probs(fs):
    emb = frozen_embeddings(fs)
    rng = np.random.default_rng(3)
    probs = {m: np.clip(0.6 * fs.y19 + 0.4 * rng.random(fs.y19.shape), 0, 1) for m in ("s1", "s2")}
    return emb, probs


def test_default_rows_exclude_test_and_keep_pairs(fs):
    q, g = T.default_rows(fs)
    assert set(fs.split[q]) == {"val"}
    assert set(fs.split[g]) == {"val", "train"}
    assert np.isin(q, g).all()
    assert len(g) == int(((fs.split == "val") | (fs.split == "train")).sum())
    q2, g2 = T.default_rows(fs, limit=10, gallery_limit=20)
    assert len(q2) == 10 and len(g2) == int((fs.split == "val").sum()) + 20
    assert np.isin(q2, g2).all()  # subsampling distractors never drops a query's own pair
    with pytest.raises(ValueError):
        T.default_rows(fs, gallery_splits=("val", "test"))


def test_build_mode_gallery_matches_protocol_on_single_split(fs):
    rows = np.flatnonzero(fs.split == "val")
    for q, t in P.MODES:
        for lab in (False, True):
            a = P.build_mode(fs, q, t, "val", require_labels=lab)
            b = T.build_mode_gallery(fs, q, t, rows, rows, require_labels=lab)
            assert np.array_equal(a.query_rows, b.query_rows)
            assert np.array_equal(a.gallery_rows, b.gallery_rows)
            assert np.array_equal(a.exclude, b.exclude)
            assert np.array_equal(a.pair_col, b.pair_col)


def test_build_mode_gallery_cross_split(fs):
    q, g = T.default_rows(fs)
    md = T.build_mode_gallery(fs, "s1", "s2", q, g)
    assert np.array_equal(md.gallery_rows[md.pair_col], md.query_rows)  # exact pair is the R1 target
    assert not md.exclude.any()
    assert 0 not in set(md.gallery_rows)  # patch 0 (train) has no S2 features
    ms = T.build_mode_gallery(fs, "s1", "s1", q, g)
    assert set(fs.split[ms.gallery_rows]) == {"val", "train"}
    assert 0 in set(ms.gallery_rows)
    qi = np.arange(len(ms.query_rows))
    self_col = np.searchsorted(ms.gallery_rows, ms.query_rows)
    assert ms.exclude[qi, self_col].all()
    twin_col = np.searchsorted(ms.gallery_rows, ms.query_rows ^ 1)  # co-located twin (same split by construction)
    assert ms.exclude[qi, twin_col].all()


def test_val_only_gallery_reproduces_report_tune_weight(fs, emb_probs):
    emb, probs = emb_probs
    grid = (0.0, 0.25, 1.0, 4.0)
    w_ref, ref = R.tune_weight(fs, emb, probs, grid=grid, objective="balanced")
    rows = np.flatnonzero(fs.split == "val")
    w, table = T.tune_gallery_weight(fs, emb, probs, rows, rows, grid)
    assert w == w_ref
    for a, b in zip(ref, table):
        for k in ("weight", "val_strict_map@10", "val_pair_recall@10", "val_map@10", "objective"):
            assert a[k] == pytest.approx(b[k], abs=1e-12, nan_ok=True)


def test_large_gallery_table(fs, emb_probs):
    emb, probs = emb_probs
    q, g = T.default_rows(fs)
    w, table = T.tune_gallery_weight(fs, emb, probs, q, g, T.DEFAULT_GRID)
    assert w in T.DEFAULT_GRID
    assert set(T.REQUIRED_GRID) <= {r["weight"] for r in table}
    r0 = table[0]
    assert r0["per_mode"]["s1->s2"]["gallery_size"] > int((fs.split == "val").sum())
    assert set(r0["per_mode"]) == {"s1->s1", "s1->s2", "s2->s1", "s2->s2"}
    for r in table:
        assert r["objective"] == pytest.approx(0.5 * r["val_strict_map@10"] + 0.5 * r["val_pair_recall@10"])
    assert w == R.select_weight(table, "balanced")


def test_main_writes_artifacts(fs, tmp_path, monkeypatch):
    import _common

    import app.training.data as D
    import app.training.runs as RU

    settings = fresh_settings(tmp_path)
    ref = D.eval_dir(settings) / "ref_eval"
    ref.mkdir(parents=True)
    (ref / "verifier.json").write_text(json.dumps({"weight": 0.3, "tuned_on": "val", "objective": "balanced"}))
    (ref / "confidence.json").write_text(json.dumps({"with_semantic": None, "no_semantic": None}))
    model = AlignmentModel(HeadConfig(in_dim=fs.s1.shape[1])).eval()
    monkeypatch.setattr(_common, "init", lambda name: (settings, logging.getLogger(name)))
    monkeypatch.setattr(RU, "load_run", lambda s, rid: (model, {"encoder": "synth"}))
    monkeypatch.setattr(D, "load_feature_set", lambda s, enc: fs)
    monkeypatch.setattr(sys, "argv", ["tune_verifier_gallery.py", "--run-id", "runX", "--reference-eval", "ref_eval",
                                      "--limit", "15", "--grid", "0", "0.5", "--threads", "1"])
    assert T.main() == 0
    out = D.eval_dir(settings) / "verifier_gallery_runX"
    v = json.loads((out / "verifier.json").read_text())
    assert v["tuned_on"] == "val" and v["objective"] == "balanced" and v["subset"] is True
    g = json.loads((out / "grid.json").read_text())
    assert [r["weight"] for r in g["grid"]] == [0.0, 0.3, 0.5]  # reference weight added
    assert g["weight"] == v["weight"] and g["n_query_patches"] == 15
    assert (out / "confidence.json").is_file()
    assert "SMOKE" in (out / "report.md").read_text()
    # refit path writes a usable confidence bundle
    monkeypatch.setattr(sys, "argv", ["tune_verifier_gallery.py", "--run-id", "runX", "--fit-confidence",
                                      "--limit", "20", "--grid", "0", "1", "--out-id", "fitted"])
    assert T.main() == 0
    from app.retrieval.confidence import ConfidenceBundle

    b = ConfidenceBundle.load(D.eval_dir(settings) / "fitted" / "confidence.json")
    assert b is not None and b.no_semantic is not None and b.with_semantic is not None
