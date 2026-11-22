import pytest

from app.core.errors import AppError
from app.data import paths
from conftest import P_NESTED_S1, P_NOB03, P_NORMAL, P_NORMAL_S1


def test_s2_band_path(synthetic_root):
    p = paths.s2_band_path(synthetic_root, P_NORMAL, "B8A")
    assert p == synthetic_root / "sentinel-2" / P_NORMAL / f"{P_NORMAL}_B8A.tif"
    assert p.is_file()


def test_s1_path_is_direct_not_nested(synthetic_root):
    p = paths.s1_pol_path(synthetic_root, P_NESTED_S1, "VV")
    assert p.parent == synthetic_root / "sentinel-1" / P_NESTED_S1  # direct, never the nested duplicate
    assert p.is_file()
    assert paths.has_nested_s1_duplicate(synthetic_root, P_NESTED_S1)
    assert not paths.has_nested_s1_duplicate(synthetic_root, P_NORMAL_S1)


def test_existing_bands_and_missing_b03(synthetic_root):
    assert len(paths.existing_s2_bands(synthetic_root, P_NORMAL)) == 12
    bands = paths.existing_s2_bands(synthetic_root, P_NOB03)
    assert "B03" not in bands and len(bands) == 11


def test_unknown_band_rejected(synthetic_root):
    with pytest.raises(AppError):
        paths.s2_band_path(synthetic_root, P_NORMAL, "B10")
    with pytest.raises(AppError):
        paths.s1_pol_path(synthetic_root, P_NORMAL_S1, "HH")


@pytest.mark.parametrize("bad", ["../etc", "a/b", "a\\b", "", "..", "x..y", "/abs"])
def test_patch_id_traversal_rejected(bad):
    with pytest.raises(AppError) as e:
        paths.validate_patch_id(bad)
    assert e.value.status == 422
