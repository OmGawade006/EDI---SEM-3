"""Shared fixtures: a tiny synthetic BEN-GE-8K-like dataset written with tifffile in tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from app.core.config import Settings
from app.data.paths import S2_BANDS_ALL, S2_NATIVE_SIZE

P_NORMAL = "S2B_MSIL2A_20170930T095019_13_48"
P_NORMAL_S1 = "S1B_IW_GRDH_1SDV_20170929T045327_34TCR_13_48"
P_NESTED = "S2A_MSIL2A_20170613T101031_33_67"  # its S1 folder (known id) gets a nested duplicate dir
P_NESTED_S1 = "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49"
P_NOB03 = "S2A_MSIL2A_20170613T101031_12_84"  # known missing-B03 patch id
P_NOB03_S1 = "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_12_84"

PATCHES = [
    # (s2 id, s1 id, ts_s2, lon, lat, split, labels)
    (P_NORMAL, P_NORMAL_S1, "2017-09-30 09:50:19", 19.0, 45.0, "train",
     ["Discontinuous urban fabric", "Coniferous forest", "Mixed forest", "Inland marshes", "Coastal lagoons"]),
    (P_NESTED, P_NESTED_S1, "2017-01-15 10:10:31", 20.0, 46.0, "train", ["Vineyards", "Burnt areas"]),
    (P_NOB03, P_NOB03_S1, "2017-06-13 10:10:31", 21.0, 47.0, "test", ["Sea and ocean"]),
]


def _write_tif(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, arr)


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "ben-ge-8k"
    rng = np.random.default_rng(0)
    rows = []
    for pid, pid1, ts, lon, lat, split, labels in PATCHES:
        rows.append({
            "patch_id": pid, "patch_id_s1": pid1, "timestamp_s2": ts, "timestamp_s1": ts,
            "season_s2": 0.5, "season_s1": 0.5, "lon": lon, "lat": lat, "climatezone": 26,
        })
        d2 = root / "sentinel-2" / pid
        for b in S2_BANDS_ALL:
            if pid == P_NOB03 and b == "B03":
                continue
            n = S2_NATIVE_SIZE[b]
            # ramp + noise so values differ per band and stay uint16
            base = (np.arange(n * n, dtype=np.float32).reshape(n, n) / (n * n)) * 3000 + 100 * S2_BANDS_ALL.index(b)
            _write_tif(d2 / f"{pid}_{b}.tif", (base + rng.integers(0, 50, (n, n))).astype(np.uint16))
        (d2 / f"{pid}_labels_metadata.json").write_text(json.dumps({"labels": labels}), encoding="utf-8")
        d1 = root / "sentinel-1" / pid1
        for pol in ("VV", "VH"):
            arr = rng.uniform(-45, 8, (120, 120)).astype(np.float32)
            _write_tif(d1 / f"{pid1}_{pol}.tif", arr)
        (d1 / f"{pid1}_labels_metadata.json").write_text(json.dumps({"labels": labels}), encoding="utf-8")
        if pid1 == P_NESTED_S1:  # nested duplicate folder with decoy files that must never be read
            nested = d1 / pid1
            _write_tif(nested / f"{pid1}_VV.tif", np.full((120, 120), -1.0, dtype=np.float32))
            _write_tif(nested / f"{pid1}_VH.tif", np.full((120, 120), -1.0, dtype=np.float32))
    pd.DataFrame(rows).to_csv(root / "ben-ge-8k_meta.csv", index=False)
    (root / "splits").mkdir()
    for name in ("train", "val", "test"):
        ids = [p[0] for p in PATCHES if p[5] == name]
        (root / "splits" / f"ben-ge-8k_{name}.csv").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    return root


@pytest.fixture
def settings(tmp_path: Path, synthetic_root: Path) -> Settings:
    return Settings(_env_file=None, dataset_root=synthetic_root, artifacts_dir=tmp_path / "artifacts")


@pytest.fixture(autouse=True)
def _no_model_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never start the background model load unless they opt in (see tests/test_warmup.py)."""
    monkeypatch.setenv("EDI_WARMUP_MODELS", "0")
