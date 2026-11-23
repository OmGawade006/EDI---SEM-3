"""API tests over a tiny synthetic dataset (see conftest.py); no real dataset access."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import create_app
from app.services.previews import PREVIEW_RENDER_VERSION
from tests.conftest import P_NESTED, P_NOB03, P_NORMAL, P_NORMAL_S1

API = "/api/v1"
ORIGIN = "http://localhost:5173"


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c


def _assert_envelope(body: dict, code: str) -> dict:
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "detail"}
    assert body["error"]["code"] == code
    return body["error"]


def _search_body(**over):
    body = {"query": {"patch_id": P_NORMAL, "modality": "s2"}, "target_modality": "s1", "top_k": 5}
    body.update(over)
    return body


def test_health(client: TestClient):
    r = client.get(f"{API}/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.1.0", "dataset_root_exists": True,
                        "catalog_loaded": True, "catalog_source": "csv_fallback"}


def test_health_when_catalog_unavailable(tmp_path):
    s = Settings(_env_file=None, dataset_root=tmp_path / "missing", artifacts_dir=tmp_path / "a")
    with TestClient(create_app(s)) as c:
        r = c.get(f"{API}/health")
        assert r.json()["catalog_loaded"] is False and r.json()["dataset_root_exists"] is False
        _assert_envelope(c.get(f"{API}/patches").json(), "CATALOG_UNAVAILABLE")


def test_metadata_shape(client: TestClient):
    r = client.get(f"{API}/metadata")
    assert r.status_code == 200
    m = r.json()
    ds = m["dataset"]
    assert ds["name"] == "BEN-GE-8K" and ds["n_patches"] == 3
    assert ds["active_split"] == "original"
    assert ds["split_counts"] == {"train": 2, "val": 0, "test": 1}
    assert ds["label_scheme"] == "BigEarthNet-19" and ds["n_label_classes"] == 19
    s2 = next(x for x in ds["modalities"] if x["id"] == "s2")
    assert len(s2["bands"]) == 10 and s2["bands_available"] == 12

    comps = {c["id"]: c for c in m["components"]}
    assert set(comps) == {"catalog", "grouped_split", "preprocessing_cache", "encoder", "index",
                          "semantic_verifier", "confidence", "explainer", "reranker", "nl_query"}
    assert comps["catalog"]["status"] == "available"
    assert comps["grouped_split"]["status"] == "not_built"
    assert comps["preprocessing_cache"]["status"] == "not_built"
    for cid in ("encoder", "index", "semantic_verifier", "confidence", "explainer", "reranker"):
        assert comps[cid]["status"] == "not_built"

    src = {x["id"]: x["status"] for x in m["sources"]}
    assert src["worldcover"] == "quarantined" and src["dem"] == "excluded" and src["era5"] == "unvalidated"

    assert len(m["retrieval_modes"]) == 4
    assert all(x["supported"] is False and x["reason"] == "index not built" for x in m["retrieval_modes"])
    kinds = {(x["query"], x["target"]): x["kind"] for x in m["retrieval_modes"]}
    assert kinds[("s1", "s2")] == "cross_modal" and kinds[("s2", "s2")] == "same_modal"
    assert {"split_leakage", "missing_b03"} <= {i["id"] for i in m["known_issues"]}


def test_status_reflects_artifacts(settings: Settings):
    import pandas as pd

    settings.grouped_split_dir.mkdir(parents=True)
    settings.cache_dir.mkdir(parents=True)
    pd.DataFrame({"row": [0, 1], "patch_id": ["a", "b"], "patch_id_s1": ["c", "d"],
                  "status": ["done", "pending"]}).to_parquet(settings.cache_dir / "index.parquet")
    with TestClient(create_app(settings)) as c:
        comps = {x["id"]: x for x in c.get(f"{API}/metadata").json()["components"]}
    assert comps["grouped_split"]["status"] == "available"
    assert comps["preprocessing_cache"]["status"] == "available"
    assert "1 of 2" in comps["preprocessing_cache"]["note"]


def test_patches_pagination_and_filters(client: TestClient):
    r = client.get(f"{API}/patches")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3 and body["limit"] == 24 and body["offset"] == 0
    ids = [i["patch_id"] for i in body["items"]]
    assert ids == sorted(ids)
    item = next(i for i in body["items"] if i["patch_id"] == P_NORMAL)
    assert set(item) == {"patch_id", "patch_id_s1", "split", "lat", "lon", "timestamp_s2", "timestamp_s1",
                         "season_s2", "climatezone", "labels_19", "quality_flags"}
    assert item["split"] == "train" and isinstance(item["season_s2"], float) and item["labels_19"] is None
    assert "labels_not_loaded" in item["quality_flags"]

    page = client.get(f"{API}/patches", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 3 and len(page["items"]) == 1 and page["offset"] == 2

    assert client.get(f"{API}/patches", params={"split": "test"}).json()["total"] == 1
    assert client.get(f"{API}/patches", params={"split": "val"}).json()["total"] == 0
    winter = client.get(f"{API}/patches", params={"season": "winter"}).json()
    assert [i["patch_id"] for i in winter["items"]] == [P_NESTED]
    assert client.get(f"{API}/patches", params={"q": "20170930"}).json()["total"] == 1
    # labels are not loaded in the CSV fallback, so a label filter matches nothing (never fabricates)
    assert client.get(f"{API}/patches", params={"label": "Vineyards"}).json()["total"] == 0

    for bad in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"split": "nope"}, {"season": "monsoon"}):
        r = client.get(f"{API}/patches", params=bad)
        assert r.status_code == 422
        err = _assert_envelope(r.json(), "VALIDATION_ERROR")
        assert err["detail"]["errors"]


def test_patch_detail(client: TestClient):
    r = client.get(f"{API}/patches/{P_NORMAL}")
    assert r.status_code == 200
    d = r.json()
    assert d["patch_id"] == P_NORMAL and d["patch_id_s1"] == P_NORMAL_S1
    assert d["labels_43"] is None and d["season_s1"] == 0.5
    assert d["era5"]["status"] == "unvalidated" and d["era5"]["values"] is None  # synthetic root has no ERA5 csv
    assert d["worldcover"]["status"] == "quarantined" and d["worldcover"]["note"]
    previews = {(p["modality"], p["variant"]) for p in d["available_previews"]}
    assert previews == {("s2", "rgb"), ("s2", "falsecolor"), ("s1", "vv"), ("s1", "vh"), ("s1", "composite")}

    nob03 = client.get(f"{API}/patches/{P_NOB03}").json()
    assert {p["modality"] for p in nob03["available_previews"]} == {"s1"}
    assert "missing_band_B03" in nob03["quality_flags"]


def test_patch_detail_404(client: TestClient):
    r = client.get(f"{API}/patches/does_not_exist")
    assert r.status_code == 404
    _assert_envelope(r.json(), "PATCH_NOT_FOUND")


def test_unknown_route_uses_envelope(client: TestClient):
    r = client.get(f"{API}/nope")
    assert r.status_code == 404
    _assert_envelope(r.json(), "NOT_FOUND")


@pytest.mark.parametrize("modality,variant", [("s2", "rgb"), ("s2", "falsecolor"),
                                              ("s1", "vv"), ("s1", "vh"), ("s1", "composite")])
def test_preview_png(client: TestClient, settings: Settings, modality: str, variant: str):
    r = client.get(f"{API}/patches/{P_NORMAL}/preview.png",
                   params={"modality": modality, "variant": variant, "size": 128})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "public, max-age=86400"
    assert Image.open(io.BytesIO(r.content)).size == (128, 128)
    cached = settings.previews_dir / PREVIEW_RENDER_VERSION / modality / variant / f"{P_NORMAL}_128.png"
    assert cached.is_file() and cached.read_bytes() == r.content
    # second request is served from disk and is byte-identical
    assert client.get(f"{API}/patches/{P_NORMAL}/preview.png",
                      params={"modality": modality, "variant": variant, "size": 128}).content == r.content


def test_preview_default_size_256(client: TestClient):
    r = client.get(f"{API}/patches/{P_NORMAL}/preview.png", params={"modality": "s1", "variant": "vv"})
    assert Image.open(io.BytesIO(r.content)).size == (256, 256)


def test_preview_validation(client: TestClient):
    url = f"{API}/patches/{P_NORMAL}/preview.png"
    r = client.get(url, params={"modality": "s1", "variant": "rgb"})  # rgb is S2-only
    assert r.status_code == 422
    _assert_envelope(r.json(), "INVALID_PREVIEW")
    assert client.get(url, params={"modality": "s3", "variant": "vv"}).status_code == 422
    assert client.get(url, params={"modality": "s1", "variant": "vv", "size": 100}).status_code == 422
    assert client.get(url, params={"modality": "s1"}).status_code == 422  # variant missing
    r = client.get(f"{API}/patches/unknown/preview.png", params={"modality": "s1", "variant": "vv"})
    assert r.status_code == 404
    _assert_envelope(r.json(), "PATCH_NOT_FOUND")


def test_preview_rejects_paths(client: TestClient):
    # a traversal-style id is just an unknown id: it is never turned into a file path
    r = client.get(f"{API}/patches/..%2F..%2Fsecret/preview.png", params={"modality": "s1", "variant": "vv"})
    assert r.status_code in (404,)


def test_preview_missing_b03(client: TestClient):
    r = client.get(f"{API}/patches/{P_NOB03}/preview.png", params={"modality": "s2", "variant": "rgb"})
    assert r.status_code == 422
    _assert_envelope(r.json(), "MISSING_BAND")
    ok = client.get(f"{API}/patches/{P_NOB03}/preview.png", params={"modality": "s1", "variant": "vv"})
    assert ok.status_code == 200


def test_search_index_not_built(client: TestClient):
    r = client.post(f"{API}/retrieval/search", json=_search_body(
        filters={"season": ["winter"], "climatezone": [26], "max_distance_km": 50.0, "exclude_same_location": True},
        options={"semantic_verification": True, "explain": False}))
    assert r.status_code == 503
    err = _assert_envelope(r.json(), "INDEX_NOT_BUILT")
    assert err["message"] == "No retrieval index has been built yet."
    stages = err["detail"]["trace"]["stages"]
    assert [s["name"] for s in stages] == ["validate", "encode", "retrieve", "verify", "context",
                                           "confidence", "explain", "rank"]
    assert stages[0]["status"] == "executed" and stages[0]["ms"] is not None
    assert all(s["status"] == "skipped" and s["note"] for s in stages[1:])


@pytest.mark.parametrize("patch", [
    {"top_k": 0}, {"top_k": 51}, {"target_modality": "s3"}, {"query": {"patch_id": P_NORMAL, "modality": "x"}},
    {"query": {"patch_id": "", "modality": "s1"}}, {"filters": {"season": ["monsoon"]}},
    {"filters": {"max_distance_km": -1}}, {"unexpected": 1},
])
def test_search_validation_error(client: TestClient, patch: dict):
    r = client.post(f"{API}/retrieval/search", json=_search_body(**patch))
    assert r.status_code == 422
    _assert_envelope(r.json(), "VALIDATION_ERROR")


def test_search_unknown_patch_404(client: TestClient):
    r = client.post(f"{API}/retrieval/search",
                    json=_search_body(query={"patch_id": "nope", "modality": "s2"}))
    assert r.status_code == 404
    _assert_envelope(r.json(), "PATCH_NOT_FOUND")


def test_search_missing_body_is_validation_error(client: TestClient):
    r = client.post(f"{API}/retrieval/search")
    assert r.status_code == 422
    _assert_envelope(r.json(), "VALIDATION_ERROR")


def test_upload_route_validates_form(client: TestClient):
    # the 501 stub was replaced by the SPEC 7.10 implementation: a wrong form is a validation error, bad content 422
    r = client.post(f"{API}/retrieval/search/upload",
                    files={"file": ("q.tif", b"not a real tiff", "image/tiff")}, data={"modality": "s2"})
    assert r.status_code == 422
    _assert_envelope(r.json(), "VALIDATION_ERROR")
    r = client.post(f"{API}/retrieval/search/upload", files={"files": ("q.tif", b"not a real tiff", "image/tiff")},
                    data={"target_modality": "s2"})
    assert r.status_code == 422
    _assert_envelope(r.json(), "UNSUPPORTED_IMAGE")


def test_cors_headers(client: TestClient):
    r = client.get(f"{API}/health", headers={"Origin": ORIGIN})
    assert r.headers["access-control-allow-origin"] == ORIGIN
    pre = client.options(f"{API}/retrieval/search", headers={
        "Origin": ORIGIN, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == ORIGIN
    other = client.get(f"{API}/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    # errors carry CORS headers too
    err = client.get(f"{API}/patches/nope", headers={"Origin": ORIGIN})
    assert err.headers["access-control-allow-origin"] == ORIGIN
