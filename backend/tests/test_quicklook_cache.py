import numpy as np
import pytest
from PIL import Image

from app.core.errors import AppError, MissingBandError
from app.data.cache import STATUS_DONE, CacheLayout, open_cache, s1_shape, s2_shape
from app.preprocessing import quicklook
from app.preprocessing.normalize import compute_band_stats, load_stats, save_stats
from conftest import P_NOB03, P_NOB03_S1, P_NORMAL, P_NORMAL_S1


@pytest.mark.parametrize("modality,variant,mode", [
    ("s2", "rgb", "RGB"), ("s2", "falsecolor", "RGB"), ("s1", "vv", "L"), ("s1", "vh", "L"), ("s1", "composite", "RGB"),
])
def test_render_preview(settings, modality, variant, mode):
    row = {"patch_id": P_NORMAL, "patch_id_s1": P_NORMAL_S1}
    img = quicklook.render_preview(row, settings, modality, variant, 128)
    assert isinstance(img, Image.Image) and img.size == (128, 128) and img.mode == mode


def test_preview_invalid_combo_and_missing_b03(settings):
    row = {"patch_id": P_NORMAL, "patch_id_s1": P_NORMAL_S1}
    with pytest.raises(AppError) as e:
        quicklook.render_preview(row, settings, "s1", "rgb")
    assert e.value.status == 422
    bad = {"patch_id": P_NOB03, "patch_id_s1": P_NOB03_S1}
    with pytest.raises(MissingBandError):
        quicklook.render_preview(bad, settings, "s2", "rgb")
    assert quicklook.render_preview(bad, settings, "s1", "composite").size == (256, 256)  # S1 still fine


def test_stretch_constant_image():
    assert quicklook.percentile_stretch(np.full((4, 4), 5.0)).max() == 0.0


def test_fixed_display_keeps_uniform_water_uniform():
    # Dark, nearly uniform sea: per-image stretching turned this noise into full-contrast colour static.
    rng = np.random.default_rng(0)
    sea = [rng.normal(m, 5.0, (120, 120)) for m in (300.0, 450.0, 600.0)]  # B04, B03, B02 reflectance x 1e4
    arr = quicklook.display_array(sea, "s2", "rgb")
    assert arr.dtype == np.uint8 and arr.shape == (120, 120, 3)
    assert arr.std(axis=(0, 1)).max() < 4  # noise stays a few grey levels, not 0-255
    assert arr.mean() < 128  # water renders dark
    # same input value -> same output in every patch (no per-image dependence)
    a = quicklook.display_array([np.full((4, 4), 1000.0)] * 3, "s2", "rgb")
    b = quicklook.display_array([np.array([[1000.0, 0.0], [5000.0, 1000.0]])] * 3, "s2", "rgb")
    assert a[0, 0, 0] == b[0, 0, 0] == b[1, 1, 0]
    s1 = quicklook.display_array([np.full((2, 2), -25.0), np.full((2, 2), np.nan), np.full((2, 2), 20.0)],
                                 "s1", "composite")
    assert (s1[..., 0] == 0).all() and (s1[..., 1] == 0).all() and (s1[..., 2] == 255).all()


def test_cache_resume_and_norm_stats(tmp_path):
    layout = CacheLayout(tmp_path / "cache")
    ids = [f"p{i}" for i in range(4)]
    s1, s2, index = open_cache(layout, ids, [f"q{i}" for i in range(4)])
    assert s1.shape == s1_shape(4) and s1.dtype == np.float16
    assert s2.shape == s2_shape(4) and s2.dtype == np.uint16
    rng = np.random.default_rng(1)
    s1[:2] = rng.uniform(-25, 0, (2, 2, 120, 120)).astype(np.float16)
    s2[:2] = rng.integers(0, 4000, (2, 10, 120, 120)).astype(np.uint16)
    s1.flush(); s2.flush()
    # reopening keeps data (resumable) and validates the patch list
    s1b, _, _ = open_cache(layout, ids, [f"q{i}" for i in range(4)])
    assert np.array_equal(np.asarray(s1b[:2]), np.asarray(s1[:2]))
    with pytest.raises(ValueError):
        open_cache(layout, ids[::-1], [f"q{i}" for i in range(4)])

    st = compute_band_stats(s2, [0, 1], [f"b{i}" for i in range(10)], pixels_per_patch_band=500)
    ref = np.asarray(s2[:2], dtype=np.float64).transpose(1, 0, 2, 3).reshape(10, -1)
    assert np.allclose(st.mean, ref.mean(axis=1)) and np.allclose(st.std, ref.std(axis=1))
    assert (st.p2 < st.p98).all()
    x = np.asarray(s2[0])
    assert np.allclose(st.inverse(st.apply(x)), x, atol=1e-2)
    save_stats(layout.norm_stats_path, {"s2": st})
    assert np.allclose(load_stats(layout.norm_stats_path)["s2"].mean, st.mean)
    assert STATUS_DONE == "done"
