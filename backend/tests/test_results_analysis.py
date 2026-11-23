"""Unit tests for the pure helpers of scripts/investigate_results_analysis.py (no data needed)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import investigate_results_analysis as ra  # noqa: E402


def test_paired_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.random(200)
    b = a + 0.1
    idx = rng.integers(0, 200, size=(200, 200))
    r = ra.paired(a, b, idx)
    assert abs(r["delta"] - 0.1) < 1e-9
    assert r["ci_low"] > 0 and r["p_value"] < 0.05


def test_paired_nan_and_null():
    a = np.array([0.0, 1.0, np.nan, 0.5])
    b = a.copy()
    idx = np.random.default_rng(1).integers(0, 4, size=(100, 4))
    r = ra.paired(a, b, idx)
    assert r["delta"] == 0.0 and r["n_defined"] == 3 and r["p_value"] == 1.0
