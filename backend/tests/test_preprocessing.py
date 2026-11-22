import numpy as np
import pytest

from app.core.errors import MissingBandError
from app.data.paths import S2_BANDS_USED
from app.preprocessing.sentinel1 import load_s1, read_s1_pol
from app.preprocessing.sentinel2 import bilinear_resize, load_s2, read_s2_band
from conftest import P_NESTED_S1, P_NOB03, P_NORMAL, P_NORMAL_S1


def test_s2_stack_shape_dtype(synthetic_root):
    x = load_s2(synthetic_root, P_NORMAL)
    assert x.shape == (10, 120, 120)
    assert x.dtype == np.uint16
    assert len(S2_BANDS_USED) == 10


@pytest.mark.parametrize("band", ["B02", "B05", "B01"])
def test_single_band_upsampled_to_120(synthetic_root, band):
    a = read_s2_band(synthetic_root, P_NORMAL, band)
    assert a.shape == (120, 120) and a.dtype == np.uint16


def test_bilinear_constant_and_range():
    c = bilinear_resize(np.full((60, 60), 7.0), 120, 120)
    assert c.shape == (120, 120) and np.allclose(c, 7.0)
    ramp = np.tile(np.arange(4, dtype=np.float32), (4, 1))
    up = bilinear_resize(ramp, 8, 8)
    assert up.min() >= 0 and up.max() <= 3 and np.all(np.diff(up[0]) >= 0)


def test_missing_b03_raises(synthetic_root):
    with pytest.raises(MissingBandError) as e:
        load_s2(synthetic_root, P_NOB03)
    assert e.value.band == "B03" and e.value.code == "MISSING_BAND"


def test_s1_clipping(synthetic_root):
    x = load_s1(synthetic_root, P_NORMAL_S1)
    assert x.shape == (2, 120, 120) and x.dtype == np.float32
    assert x[0].min() >= -25.0 and x[0].max() <= 0.0
    assert x[1].min() >= -32.5 and x[1].max() <= 0.0
    raw = read_s1_pol(synthetic_root, P_NORMAL_S1, "VV", clip=False)
    assert raw.max() > 0.0 and raw.min() < -25.0  # fixture really exceeds the clip range


def test_s1_ignores_nested_duplicate(synthetic_root):
    x = read_s1_pol(synthetic_root, P_NESTED_S1, "VV", clip=False)
    assert not np.allclose(x, -1.0)  # decoy in the nested folder has constant -1
