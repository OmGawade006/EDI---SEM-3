"""Real-model check of the explainer (SPEC 7.8): rebuilt live model == live index, gradients real.

Uses the preprocessing cache, the CROMA weights and the active index (no dataset reads). Skipped if any is missing.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from app.core.config import Settings
from app.explainability import saliency
from app.explainability.model import ExplainerPaths, LiveModel, PatchStore
from app.retrieval.index import VectorIndex
from app.training.data import index_root

_settings = Settings()
_paths = ExplainerPaths.resolve(_settings)
_reason = _paths.unavailable_reason()
pytestmark = [
    pytest.mark.dataset,
    pytest.mark.skipif(_reason is not None, reason=f"explainer artifacts unavailable: {_reason}"),
]


@pytest.fixture(scope="module")
def live():
    store = PatchStore(_settings.cache_dir)
    model = LiveModel.load(_paths, threads=4)
    idir = index_root(_settings) / _paths.index_version
    ids = json.loads((idir / "ids.json").read_text(encoding="utf-8"))
    vecs = {m: VectorIndex.load(idir / m).vectors() for m in ("s1", "s2")}
    pos = {m: {p: i for i, p in enumerate(ids[m])} for m in ids}
    both = [p for p in ids["s1"] if p in pos["s2"]]
    return model, store, vecs, pos, both


def test_pair_score_equals_live_index_cosine_on_three_pairs(live):
    model, store, vecs, pos, both = live
    a, b, c = both[10], both[200], both[3000]
    pairs = [("s1", a, "s2", a), ("s1", a, "s2", b), ("s2", b, "s1", c)]
    for qm, qid, cm, cid in pairs:
        uq = model.to_u(qm, store.raw(qid, qm))[0]
        uc = model.to_u(cm, store.raw(cid, cm))[0]
        got = model.pair_score(qm, uq, cm, uc)
        want = float(vecs[qm][pos[qm][qid]] @ vecs[cm][pos[cm][cid]])
        assert abs(got - want) < 1e-3, (qm, qid, cm, cid, got, want)


def test_real_gradients_nonzero_and_finite(live):
    model, store, _, _, both = live
    pid = both[10]
    uq = model.to_u("s2", store.raw(pid, "s2"))[0]
    uc = model.to_u("s1", store.raw(pid, "s1"))[0]
    fn = model.score_fn("s1", "s2", uq)
    base = model.baseline("s1")
    g = saliency.gradxinput(fn, uc, base)
    ig, info = saliency.integrated_gradients(fn, uc, base, steps=4, return_info=True)
    for m in (g, ig):
        assert m.shape == (120, 120) and np.isfinite(m).all() and float(np.abs(m).max()) > 0
    assert np.isfinite(info["completeness_gap"])
