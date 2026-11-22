"""SPEC 7.10 upload queries: reader (synthetic GeoTIFFs), engine.search_vector parity and the route (stub encoder)."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from app.api.upload_schemas import UploadSearchResponse
from app.core.errors import AppError
from app.main import create_app
from app.preprocessing.sentinel2 import bilinear_resize
from app.retrieval.builder import build_index_dir
from app.retrieval.engine import RetrievalEngine
from app.training.runs import embed_all, load_run, run_path
from app.training.trainer import TrainConfig, train_heads
from app.upload import reader as R
from test_train_helpers import fresh_settings, make_catalog, make_feature_set

API = "/api/v1"
S2_NAMES = list(R.S2_BANDS_CROMA)


# ---------------------------------------------------------------- synthetic GeoTIFF writers
def _geo_tags(pix: float, x: float = 500000.0, y: float = 4500000.0, epsg: int = 32633):
    keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    return [(33550, "d", 3, (pix, pix, 0.0)), (33922, "d", 6, (0.0, 0.0, 0.0, x, y, 0.0)), (34735, "H", len(keys), keys)]


def tif(arr: np.ndarray, pix: float | None = 10.0, planar: bool = True, **geo) -> bytes:
    buf = io.BytesIO()
    kw: dict = {}
    if arr.ndim == 3:
        kw = {"photometric": "minisblack", "planarconfig": "separate" if planar else "contig"}
        if not planar and arr.shape[-1] != 3:
            kw["extrasamples"] = [0] * (arr.shape[-1] - 1)
    tifffile.imwrite(buf, arr, extratags=_geo_tags(pix, **geo) if pix else None, **kw)
    return buf.getvalue()


def s1_db(h=120, w=120, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-24, -2, (h, w)), rng.uniform(-30, -5, (h, w))]).astype(np.float32)


def s2_dn(h=120, w=120, bands=12, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(200, 4000, (bands, h, w)).astype(np.uint16)


# ---------------------------------------------------------------- reader
def test_two_band_s1_db_passthrough_and_location():
    a = s1_db()
    p = R.parse_upload([("q.tif", tif(a))])
    assert p.modality == "s1" and p.bands == ["VV", "VH"] and p.array.shape == (2, 120, 120)
    assert np.allclose(p.array, a.astype(np.float16).astype(np.float32))
    assert not p.cropped and p.pixel_size_m == 10 and p.original_shape == (120, 120)
    lat, lon = p.centre_lat_lon
    assert 40 < lat < 41 and 14.9 < lon < 15.1            # UTM 33N (500000, 4500000) ~ (40.6 N, 15 E)
    assert any("VV, VH assumed" in s for s in p.assumptions)


def test_contiguous_layout_and_no_geo_tags():
    a = s1_db()
    p = R.parse_upload([("q.tiff", tif(np.moveaxis(a, 0, -1), pix=None, planar=False))])    # (H, W, 2) interleaved, no geo
    assert p.modality == "s1" and p.centre_lat_lon is None
    assert np.allclose(p.array, a.astype(np.float16).astype(np.float32))
    assert any("no CRS" in s for s in p.assumptions) and any("no GeoTIFF pixel-size tag" in s for s in p.assumptions)


def test_linear_power_is_converted_to_db():
    lin = (10 ** (s1_db() / 10)).astype(np.float32)
    p = R.parse_upload([("q.tif", tif(lin))])
    assert np.allclose(p.array, np.clip(s1_db(), [[[-25]], [[-32.5]]], 0).astype(np.float16).astype(np.float32), atol=0.02)
    assert any("linear" in s for s in p.assumptions)


def test_s1_wrong_value_range_rejected():
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", tif((s1_db() * 0 + 5000).astype(np.float32)))])
    assert e.value.status == 422 and e.value.code == "UNSUPPORTED_IMAGE" and "dB" in e.value.message


def test_twelve_band_s2_roundtrip_and_13_band_drops_b10():
    a = s2_dn()
    p12 = R.parse_upload([("q.tif", tif(a))])
    assert p12.modality == "s2" and p12.bands == S2_NAMES and p12.array.dtype == np.uint16
    assert np.array_equal(p12.array, a)
    a13 = s2_dn(bands=13, seed=1)
    p13 = R.parse_upload([("q.tif", tif(a13))])
    assert np.array_equal(p13.array, np.delete(a13, 10, axis=0))
    assert any("B10" in s for s in p13.assumptions)


def test_s2_reflectance_0_1_and_rgb_uint8_and_bad_band_counts_rejected():
    refl = (np.random.default_rng(0).uniform(0, 0.5, (12, 120, 120))).astype(np.float32)
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", tif(refl))])
    assert "reflectance" in e.value.message
    rgb = np.random.default_rng(0).integers(0, 255, (120, 120, 3)).astype(np.uint8)
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", tif(rgb, planar=False))])
    assert e.value.status == 422 and "8-bit" in e.value.message and "RGB" in e.value.message
    for nb in (1, 3, 4, 5):
        with pytest.raises(AppError) as e:
            R.parse_upload([("q.tif", tif(s2_dn(bands=nb)))])
        assert e.value.code == "UNSUPPORTED_IMAGE"
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", b"GIF89a not a tiff at all")])
    assert "not a TIFF" in e.value.message
    with pytest.raises(AppError):
        R.parse_upload([("q.tif", tif(np.full((2, 120, 120), np.nan, np.float32)))])


def _band_files(prefix: str, with_pix=True):
    rng = np.random.default_rng(3)
    files, truth = [], {}
    for b in S2_NAMES:
        n = {10: 120, 20: 60, 60: 20}[int(R.S2_NOMINAL_PIXEL_M[b])]
        arr = rng.integers(200, 4000, (n, n)).astype(np.uint16)
        truth[b] = arr
        files.append((f"{prefix}_{b}.tif", tif(arr, pix=R.S2_NOMINAL_PIXEL_M[b] if with_pix else None)))
    return files, truth


def test_single_band_files_upsampled_like_the_dataset_reader():
    files, truth = _band_files("S2A_X_20170613T101032_64_56")
    rng = np.random.default_rng(1)
    rng.shuffle(files)                                      # order must not matter
    p = R.parse_upload(files)
    assert p.modality == "s2" and p.bands == S2_NAMES and p.array.shape == (12, 120, 120)
    for i, b in enumerate(S2_NAMES):
        t = truth[b]
        want = t if t.shape[0] == 120 else np.clip(np.rint(bilinear_resize(t, 120, 120)), 0, 65535).astype(np.uint16)
        assert np.array_equal(p.array[i], want), b
    assert any("B05: 20 m -> 10 m" in s for s in p.assumptions) and any("B01: 60 m -> 10 m" in s for s in p.assumptions)
    # same result when the files carry no pixel-size tag (nominal band resolution is assumed)
    q = R.parse_upload(_band_files("S2A_X_20170613T101032_64_56", with_pix=False)[0])
    assert np.array_equal(q.array, p.array)


def test_single_band_s1_files_and_errors():
    a = s1_db()
    p = R.parse_upload([("S1A_x_VH.tif", tif(a[1])), ("S1A_x_VV.tif", tif(a[0]))])
    assert p.modality == "s1" and np.allclose(p.array, a.astype(np.float16).astype(np.float32))
    files, _ = _band_files("S2A_X")
    with pytest.raises(AppError) as e:
        R.parse_upload([f for f in files if not f[0].endswith(("_B03.tif", "_B8A.tif"))])
    assert e.value.status == 422 and "B03, B8A" in e.value.message
    with pytest.raises(AppError) as e:
        R.parse_upload([("S1A_x_VV.tif", tif(a[0]))])
    assert "VH" in e.value.message
    with pytest.raises(AppError) as e:
        R.parse_upload([("S1A_x_VV.tif", tif(a[0])), ("S2A_x_B02.tif", tif(s2_dn()[0]))])
    assert "mix" in e.value.message
    with pytest.raises(AppError) as e:
        R.parse_upload([("mystery.tif", tif(a[0])), ("S1A_x_VH.tif", tif(a[1]))])
    assert "mystery.tif" in e.value.message
    with pytest.raises(AppError) as e:
        R.parse_upload([("a_VV.tif", tif(a[0])), ("b_VV.tif", tif(a[0]))])
    assert "twice" in e.value.message


def test_crop_resample_and_too_small():
    big = R.parse_upload([("q.tif", tif(s1_db(200, 160)))])
    assert big.cropped and big.original_shape == (200, 160) and big.array.shape == (2, 120, 120)
    small = s2_dn(90, 130)
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", tif(small))])
    assert "90x130" in e.value.message and "120x120" in e.value.message
    # a 20 m 12-band file of 70x70 px = 140x140 px at 10 m -> upsampled then cropped
    p = R.parse_upload([("q.tif", tif(s2_dn(70, 70), pix=20.0))])
    assert p.cropped and p.pixel_size_m == 20.0 and p.original_shape == (70, 70)
    # 20 m, 50x50 px = 100x100 px at 10 m -> too small after resampling
    with pytest.raises(AppError) as e:
        R.parse_upload([("q.tif", tif(s2_dn(50, 50), pix=20.0))])
    assert "100x100" in e.value.message
    # 5 m pixels (240x240) are brought down to 10 m = 120x120, no crop
    assert not R.parse_upload([("q.tif", tif(s1_db(240, 240), pix=5.0))]).cropped


def test_band_name_parsing():
    assert R.band_from_name("S2A_MSIL2A_x_B8A.tif") == "B8A" and R.band_from_name("a/b_VV.TIFF") == "VV"
    assert R.band_from_name("x_B13.tif") is None and R.band_from_name("x_VVV.tif") is None


# ---------------------------------------------------------------- engine.search_vector parity
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    fs = make_feature_set(n=100)
    settings = fresh_settings(tmp_path_factory.mktemp("upl"))
    out = run_path(settings, "r0")
    train_heads(fs, TrainConfig(encoder="synth", epochs=3, lr=2e-3, batch_size=32, patience=5), out,
                extra_config={"run_id": "r0"})
    model, _ = load_run(settings, "r0")
    emb, probs = embed_all(model, fs)
    build_index_dir(settings, fs, emb, probs, version="v_up", run_id="r0", embedding="heads", backend="numpy",
                    verification_weight=1.0, heads_path=out / "heads.pt", activate=True)
    return fs, settings, make_catalog(fs)


def test_search_vector_equals_search_for_a_patch_query(built):
    fs, settings, cat = built
    eng = RetrievalEngine.load(settings, catalog=cat)
    pid = fs.patch_ids[10]
    qpos = eng.pos["s1"][pid]
    flt = {"exclude_same_location": False}
    a = eng.search(pid, "s1", "s2", top_k=8, filters=flt)
    b = eng.search_vector(eng.vectors["s1"][qpos], "s1", "s2", top_k=8, filters=flt,
                          query_label_probs=eng.label_probs["s1"][qpos])
    assert [r["patch_id"] for r in a["results"]] == [r["patch_id"] for r in b["results"]]
    for x, y in zip(a["results"], b["results"]):
        assert x["scores"] == y["scores"] and x["confidence"] == y["confidence"]
    assert b["query"] == {"patch_id": None, "modality": "s1"} and b["mode"] == "cross_modal"
    # same-modal: vector search has no 'self' to drop, the patch query does
    s_same = eng.search_vector(eng.vectors["s1"][qpos], "s1", "s1", top_k=3)
    assert s_same["results"][0]["patch_id"] == pid
    # no location -> same-location exclusion is skipped and says so; a location enables it
    ctx = {s["name"]: s for s in b["trace"]["stages"]}["context"]["note"]
    assert "applied: none" in ctx
    c = eng.search_vector(eng.vectors["s1"][qpos], "s1", "s2", top_k=3)
    assert "skipped (query has no location): exclude_same_location" in {s["name"]: s for s in c["trace"]["stages"]}["context"]["note"]
    row = cat.get(pid)
    d = eng.search_vector(eng.vectors["s1"][qpos], "s1", "s2", top_k=50, query_lat_lon=(row["lat"], row["lon"]))
    assert pid not in {r["patch_id"] for r in d["results"]}
    with pytest.raises(AppError):
        eng.search_vector(np.zeros(3), "s1", "s2")


# ---------------------------------------------------------------- route with a stub encoder
class StubService:
    def __init__(self, eng, pid):
        self.eng, self.pid, self.calls = eng, pid, 0

    def encode(self, parsed):
        self.calls += 1
        pos = self.eng.pos[parsed.modality][self.pid]
        return self.eng.vectors[parsed.modality][pos], self.eng.label_probs[parsed.modality][pos], 12.5, self.pid


@pytest.fixture
def client(built):
    fs, settings, cat = built
    c = TestClient(create_app(settings))
    c.__enter__()
    st = c.app.state.edi
    st.catalog, st.catalog_error, st.engine_recheck_s = cat, None, 0.0
    st.upload_service = StubService(st.get_engine(force=True), fs.patch_ids[10])
    yield c, fs, st
    c.__exit__(None, None, None)


def _post(c, files, **data):
    data.setdefault("target_modality", "s2")
    return c.post(f"{API}/retrieval/search/upload", files=[("files", f) for f in files], data=data)


def test_route_success_contract(client):
    c, fs, st = client
    r = _post(c, [("vv_vh.tif", tif(s1_db()), "image/tiff")], top_k="7", filters=json.dumps({"exclude_same_location": False}))
    assert r.status_code == 200, r.text
    body = UploadSearchResponse.model_validate(r.json()).model_dump()
    assert len(body["results"]) == 7 and body["mode"] == "cross_modal" and body["target_modality"] == "s2"
    assert body["query"] == {"patch_id": None, "modality": "s1"}
    up = body["upload"]
    assert up["detected_modality"] == "s1" and up["bands"] == ["VV", "VH"] and up["matched_dataset_patch_id"] == fs.patch_ids[10]
    assert up["cropped"] is False and up["original_shape"] == [120, 120] and up["pixel_size_m"] == 10
    assert up["centre_lat_lon"] is not None and isinstance(up["assumptions"], list)
    st_ = {s["name"]: s for s in body["trace"]["stages"]}
    assert st_["validate"]["status"] == "executed" and "dB" in st_["validate"]["note"]
    assert st_["encode"]["ms"] == 12.5 and st_["retrieve"]["status"] == "executed"
    # same results as the equivalent patch query
    eng = st.get_engine()
    ref = eng.search(fs.patch_ids[10], "s1", "s2", top_k=7, filters={"exclude_same_location": False})
    assert [x["patch_id"] for x in ref["results"]] == [x["patch_id"] for x in body["results"]]


def test_route_errors(client):
    c, fs, _ = client
    rgb = np.random.default_rng(0).integers(0, 255, (120, 120, 3)).astype(np.uint8)
    r = _post(c, [("rgb.tif", tif(rgb, planar=False), "image/tiff")])
    assert r.status_code == 422 and r.json()["error"]["code"] == "UNSUPPORTED_IMAGE" and "RGB" in r.json()["error"]["message"]
    assert _post(c, [("a.png", b"x", "image/png")]).json()["error"]["code"] == "UNSUPPORTED_IMAGE"
    assert _post(c, [("a.tif", tif(s1_db()), "image/tiff")], target_modality="rgb").status_code == 422
    assert _post(c, [("a.tif", tif(s1_db()), "image/tiff")], top_k="0").json()["error"]["code"] == "INVALID_REQUEST"
    assert _post(c, [("a.tif", tif(s1_db()), "image/tiff")], filters="{bad").json()["error"]["code"] == "INVALID_REQUEST"
    big = _post(c, [("a.tif", b"II*\x00" + b"\0" * (R.MAX_FILE_BYTES + 5), "image/tiff")])
    assert big.status_code == 413 and big.json()["error"]["code"] == "FILE_TOO_LARGE"
    many = _post(c, [(f"x_B{i:02d}.tif", tif(s2_dn(bands=1)[0]), "image/tiff") for i in range(1, 15)])
    assert many.status_code == 422 and "13" in many.json()["error"]["message"]
    missing = _post(c, [("x_B02.tif", tif(s2_dn(bands=1)[0]), "image/tiff")])
    assert missing.status_code == 422 and "B01" in missing.json()["error"]["message"]


def test_route_503_without_index(tmp_path):
    settings = fresh_settings(tmp_path)
    c = TestClient(create_app(settings))
    c.__enter__()
    try:
        c.app.state.edi.catalog = make_catalog(make_feature_set(n=20))
        r = _post(c, [("a.tif", tif(s1_db()), "image/tiff")])
        assert r.status_code == 503 and r.json()["error"]["code"] == "INDEX_NOT_BUILT"
    finally:
        c.__exit__(None, None, None)
