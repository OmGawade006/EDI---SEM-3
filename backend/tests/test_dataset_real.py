"""Reads 2 REAL patches from the read-only dataset (slow Drive reads). Skipped if the root is missing."""

import numpy as np
import pytest

from app.core.config import Settings
from app.data.metadata import load_meta
from app.data.labels import read_label_json
from app.data.paths import s2_labels_path
from app.preprocessing.sentinel1 import load_s1
from app.preprocessing.sentinel2 import load_s2

_settings = Settings()
pytestmark = [
    pytest.mark.dataset,
    pytest.mark.skipif(not _settings.dataset_root_exists, reason="EDI_DATASET_ROOT not available"),
]


@pytest.fixture(scope="module")
def two_rows():
    meta = load_meta(_settings.dataset_root)
    return [meta.iloc[0].to_dict(), meta.iloc[len(meta) // 2].to_dict()]


def test_real_s2_and_s1_shapes(two_rows):
    for r in two_rows:
        s2 = load_s2(_settings.dataset_root, r["patch_id"])
        assert s2.shape == (10, 120, 120) and s2.dtype == np.uint16 and s2.max() > 0
        s1 = load_s1(_settings.dataset_root, r["patch_id_s1"])
        assert s1.shape == (2, 120, 120) and s1.dtype == np.float32
        assert s1[0].min() >= -25 and s1[1].min() >= -32.5 and s1.max() <= 0


def test_real_labels_map_cleanly(two_rows):
    for r in two_rows:
        rec = read_label_json(s2_labels_path(_settings.dataset_root, r["patch_id"]))
        assert rec.labels_raw and rec.unknown_labels == []  # every raw name resolves to a CORINE-43 name
