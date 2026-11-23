"""Unit tests for scripts/measure_latency.py (statistics, argument parsing, report rendering). No models are loaded."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import measure_latency as ml  # noqa: E402


def test_summarize_linear_percentiles():
    s = ml.summarize(list(range(1, 11)))
    assert s["n"] == 10
    assert s["median"] == pytest.approx(5.5)
    assert s["p90"] == pytest.approx(9.1)
    assert s["min"] == 1 and s["max"] == 10


def test_summarize_empty_and_none_values():
    assert ml.summarize([])["median"] is None
    s = ml.summarize([None, 2.0, None, 4.0])
    assert s["n"] == 2 and s["median"] == pytest.approx(3.0)


def test_parse_args_defaults_and_validation():
    args = ml.parse_args([])
    assert args.n == 30 and args.warmup == 3
    assert args.thread_list == [4, 2]
    assert args.mod_list == ["s1", "s2"]
    assert args.out_name == "latency_v1"
    smoke = ml.parse_args(["--n", "3", "--threads", "2", "--modalities", "s2"])
    assert smoke.n == 3 and smoke.thread_list == [2] and smoke.mod_list == ["s2"]
    with pytest.raises(SystemExit):
        ml.parse_args(["--n", "0"])
    with pytest.raises(SystemExit):
        ml.parse_args(["--modalities", "s3"])


def test_build_payload_labels_smoke_and_full():
    args_smoke = ml.parse_args(["--n", "3"])
    args_full = ml.parse_args(["--n", "30"])
    stages = {k: ml.summarize([1.0, 2.0]) for k in ml.STAGE_KEYS}
    cfg = {"threads": 4, "modality": "s1", "target_modality": "s2", "top_k": 10, "warmup": 3, "timed": 3,
           "stages": stages}
    setup = {"encoder": "croma_concat_frozen_ft", "index_version": "v", "run_id": "r",
             "gallery": {"s1": 1, "s2": 1}, "warmup": 3, "timed": 3, "threads": [4], "modalities": ["s1"], "command": ""}
    p_smoke = ml.build_payload(args_smoke, [cfg], {"x": 1.0}, setup, {"torch": "t", "numpy": "n"})
    p_full = ml.build_payload(args_full, [cfg], {"x": 1.0}, setup, {"torch": "t", "numpy": "n"})
    assert p_smoke["run_kind"] == "smoke" and p_full["run_kind"] == "full"
    md = ml.render_md(p_smoke)
    assert "SMOKE" in md and "| 4 | s1 -> s2 | e2e_ms |" in md
    assert "SMOKE" not in ml.render_md(p_full)
