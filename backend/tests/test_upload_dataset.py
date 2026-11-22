"""Real-data check of the upload query (SPEC 7.10): a real BEN-GE patch uploaded as GeoTIFFs finds its counterpart.

Uses the real dataset files, the live model (CROMA weights + heads) and the active index; skipped if any is missing.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.data.cache import USABLE_S2, CacheLayout
from app.data.paths import s1_patch_dir, s2_patch_dir
from app.explainability.model import ExplainerPaths
from app.main import create_app
from app.preprocessing.sentinel2 import S2_BANDS_CROMA

_settings = Settings()
_reason = None if _settings.dataset_root_exists else "EDI_DATASET_ROOT not available"
_reason = _reason or ExplainerPaths.resolve(_settings).unavailable_reason()
pytestmark = [pytest.mark.dataset, pytest.mark.skipif(_reason is not None, reason=f"unavailable: {_reason}")]

API = "/api/v1"
NO_EXCLUDE = json.dumps({"exclude_same_location": False})


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(_settings)) as c:
        c.app.state.edi.get_engine(force=True)
        yield c


@pytest.fixture(scope="module")
def patch():
    idx = pd.read_parquet(CacheLayout(_settings.cache_dir).index_path)
    row = idx[idx.status.isin(USABLE_S2)].iloc[6000]          # a patch whose pair is retrieved at rank 1 by patch queries
    return row["patch_id"], row["patch_id_s1"]


def _files(paths):
    return [("files", (p.name, p.read_bytes(), "image/tiff")) for p in paths]


def test_real_s1_files_find_their_s2_counterpart_at_rank_1(client, patch):
    pid, pid1 = patch
    d = s1_patch_dir(_settings.dataset_root, pid1)
    r = client.post(f"{API}/retrieval/search/upload", files=_files([d / f"{pid1}_VV.tif", d / f"{pid1}_VH.tif"]),
                    data={"target_modality": "s2", "top_k": "10", "filters": NO_EXCLUDE})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["results"][0]["patch_id"] == pid and body["results"][0]["modality"] == "s2"
    up = body["upload"]
    assert up["matched_dataset_patch_id"] == pid and up["detected_modality"] == "s1" and up["bands"] == ["VV", "VH"]
    assert up["centre_lat_lon"] is not None and up["pixel_size_m"] == 10 and not up["cropped"]
    encode = {s["name"]: s for s in body["trace"]["stages"]}["encode"]
    assert encode["status"] == "executed" and encode["ms"] > 0
    # with the default filter the location is known (CRS in the files), so the co-located counterpart is excluded
    r2 = client.post(f"{API}/retrieval/search/upload", files=_files([d / f"{pid1}_VV.tif", d / f"{pid1}_VH.tif"]),
                     data={"target_modality": "s2"})
    assert r2.status_code == 200 and pid not in [x["patch_id"] for x in r2.json()["results"]]


def test_real_s2_band_files_find_their_s1_counterpart(client, patch):
    pid, _ = patch
    d = s2_patch_dir(_settings.dataset_root, pid)
    r = client.post(f"{API}/retrieval/search/upload", files=_files([d / f"{pid}_{b}.tif" for b in S2_BANDS_CROMA]),
                    data={"target_modality": "s1", "filters": NO_EXCLUDE})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["results"][0]["patch_id"] == pid
    up = body["upload"]
    assert up["matched_dataset_patch_id"] == pid and up["detected_modality"] == "s2" and len(up["bands"]) == 12
    assert any("20 m -> 10 m" in a for a in up["assumptions"]) and any("60 m -> 10 m" in a for a in up["assumptions"])


def test_uploaded_embedding_equals_index_vector(client, patch):
    """The upload path reproduces the dataset embedding (same preprocessing + same model)."""
    pid, pid1 = patch
    d = s1_patch_dir(_settings.dataset_root, pid1)
    r = client.post(f"{API}/retrieval/search/upload", files=_files([d / f"{pid1}_VV.tif", d / f"{pid1}_VH.tif"]),
                    data={"target_modality": "s2", "filters": NO_EXCLUDE})
    eng = client.app.state.edi.get_engine()
    sims = [x["scores"]["similarity"] for x in r.json()["results"]]
    ref = eng.search(pid, "s1", "s2", top_k=10, filters={"exclude_same_location": False})
    assert np.allclose(sims, [x["scores"]["similarity"] for x in ref["results"]], atol=1e-4)


def test_rgb_uint8_is_rejected_with_a_clear_message(client):
    import io
    import tifffile

    buf = io.BytesIO()
    tifffile.imwrite(buf, np.random.default_rng(0).integers(0, 255, (120, 120, 3)).astype(np.uint8), photometric="rgb")
    r = client.post(f"{API}/retrieval/search/upload", files=[("files", ("rgb.tif", buf.getvalue(), "image/tiff"))],
                    data={"target_modality": "s2"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "UNSUPPORTED_IMAGE"
    assert "RGB" in r.json()["error"]["message"] and "Sentinel" in r.json()["error"]["message"]
