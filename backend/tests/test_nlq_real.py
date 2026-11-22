"""Real-artifact check (marker ``dataset``, excluded by ``-m "not dataset"``): the live index answers a text query.

Needs backend/artifacts (catalog parquet + active index with label head). No dataset rasters and no API key needed.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.data.labels import BEN19
from app.main import create_app
from app.retrieval.engine import resolve_active_version

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def client():
    s = get_settings()
    if resolve_active_version(s) is None or not s.catalog_path.is_file():
        pytest.skip("no real catalog / active index under artifacts")
    s = s.model_copy(update={"anthropic_api_key": None})  # never call the API from tests
    with TestClient(create_app(s)) as c:
        if c.app.state.edi.get_engine() is None or c.app.state.edi.get_engine().label_probs is None:
            pytest.skip("active index has no label head")
        yield c


def test_summer_cropland_near_rivers_sar(client):
    plan = client.post("/api/v1/nlq/parse", json={"text": "summer cropland near rivers, SAR"}).json()
    assert plan["parser"] == "keyword" and plan["target_modality"] == "s1" and plan["season"] == ["summer"]
    r = client.post("/api/v1/nlq/search", json={"plan": {k: v for k, v in plan.items() if k != "fallback_reason"}})
    assert r.status_code == 200
    j = r.json()
    res = j["results"]
    assert len(res) == 10 and all(x["modality"] == "s1" for x in res)
    eng = client.app.state.edi.get_engine()
    cols = [BEN19.index("Arable land"), BEN19.index("Inland waters")]
    pr = eng.label_probs["s1"]
    got = np.array([pr[eng.pos["s1"][x["patch_id"]], cols] for x in res])
    summer = np.array([r_["season"] == "summer" for r_ in eng.meta["s1"]["rows"]])
    pop = pr[summer][:, cols].mean(axis=0)
    assert (got.mean(axis=0) > pop).all()               # both classes are favoured over the summer-S1 population
    assert got.mean() > 0.5                              # and clearly predicted for the returned patches
    # the predicted top-2 classes of the returned patches are dominated by the two requested classes
    top2 = np.argsort(-pr[[eng.pos["s1"][x["patch_id"]] for x in res]], axis=1)[:, :2]
    assert np.isin(top2, cols).mean() > 0.5
    print("\nresults mean predicted p [Arable, Inland waters]:", got.mean(axis=0).round(3),
          "| summer-S1 population mean:", pop.round(3), "| n_candidates:", j["n_candidates"])
