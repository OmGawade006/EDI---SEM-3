"""load_feature_set against on-disk artifacts, plus a CLI smoke run of train -> evaluate -> build_index."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.errors import AppError
from app.retrieval.engine import RetrievalEngine
from app.training.data import features_dir, load_feature_set
from test_train_helpers import fresh_settings, make_catalog, make_feature_set

BACKEND = Path(__file__).resolve().parents[1]


def write_artifacts(settings, fs, with_split=True):
    c = settings.cache_dir
    c.mkdir(parents=True)
    status = ["done"] * fs.n
    status[0] = "s1_only_missing_B03"
    status[7] = "pending"  # an unprocessed row: must not be usable
    pd.DataFrame({"row": np.arange(fs.n), "patch_id": fs.patch_ids, "patch_id_s1": ["S1_" + p for p in fs.patch_ids],
                  "status": status}).to_parquet(c / "index.parquet", index=False)
    f = features_dir(settings, fs.encoder)
    f.mkdir(parents=True)
    s1, s2 = fs.s1.copy(), fs.s2.copy()
    s1[7] = 0
    s2[7] = 0
    s2[0] = 0
    np.save(f / "s1.npy", s1)
    np.save(f / "s2.npy", s2)
    cat = make_catalog(fs)
    df = pd.DataFrame(list(cat.iter_rows())).drop(columns=["split", "season"])
    if not with_split:
        df["split_grouped"] = None
    settings.catalog_dir.mkdir(parents=True)
    df.to_parquet(settings.catalog_path, index=False)
    if with_split:
        settings.grouped_split_dir.mkdir(parents=True)
        for s in ("train", "val", "test"):
            ids = [p for p, sp in zip(fs.patch_ids, fs.split) if sp == s]
            (settings.grouped_split_dir / f"{s}.csv").write_text("".join(i + "\n" for i in ids), encoding="utf-8")


def test_load_feature_set_masks_and_alignment(tmp_path):
    fs = make_feature_set(n=60)
    settings = fresh_settings(tmp_path)
    write_artifacts(settings, fs)
    out = load_feature_set(settings, "synth")
    assert out.n == 60 and out.dim == fs.dim and out.patch_ids == fs.patch_ids
    assert out.has_s1[0] and not out.has_s2[0]          # missing-B03: S1 only
    assert not out.has_s1[7] and not out.has_s2[7]      # pending row
    assert np.array_equal(out.split, fs.split) and np.array_equal(out.has_labels, fs.has_labels)
    assert np.allclose(out.y19, fs.y19) and np.allclose(out.lat, fs.lat)
    assert "missing_band_B03" in out.flags[0]
    assert 7 not in set(out.rows("train", both=True))


def test_missing_artifacts_and_split_raise(tmp_path):
    fs = make_feature_set(n=60)
    settings = fresh_settings(tmp_path)
    with pytest.raises(AppError) as e:
        load_feature_set(settings, "synth")
    assert e.value.code == "FEATURES_NOT_BUILT"
    write_artifacts(settings, fs, with_split=False)
    with pytest.raises(AppError) as e:
        load_feature_set(settings, "synth", split_field="split_grouped")
    assert e.value.code == "SPLIT_NOT_BUILT"


def test_cli_pipeline_end_to_end(tmp_path):
    """train_heads.py -> evaluate.py -> build_index.py as subprocesses on tiny synthetic artifacts."""
    fs = make_feature_set(n=120)
    settings = fresh_settings(tmp_path)
    write_artifacts(settings, fs)
    env = {**os.environ, "EDI_ARTIFACTS_DIR": str(settings.artifacts_dir), "EDI_DATASET_ROOT": ""}
    py = sys.executable

    def run(*args):
        r = subprocess.run([py, *args], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        return json.loads(r.stdout.strip().splitlines()[-1])

    t = run("scripts/train_heads.py", "--encoder", "synth", "--seed", "0", "--epochs", "4", "--batch-size", "32",
            "--run-id", "cli_run")
    assert t["run_id"] == "cli_run" and t["epochs_run"] >= 1
    e = run("scripts/evaluate.py", "--run-id", "cli_run", "--n-boot", "20", "--no-latency")
    ed = settings.artifacts_dir / "eval" / "cli_run"
    report = json.loads((ed / "report.json").read_text())
    assert report["run_id"] == "cli_run" and report["headline_config"] == "C"
    assert (ed / "report.md").is_file() and (ed / "confidence.json").is_file() and (ed / "verifier.json").is_file()
    run("scripts/evaluate.py", "--frozen", "synth", "--n-boot", "0")
    assert json.loads((settings.artifacts_dir / "eval" / "frozen_synth" / "report.json").read_text())["headline_config"] == "A"
    b = run("scripts/build_index.py", "--run-id", "cli_run", "--backend", "numpy")
    assert b["n"]["s1"] == 119 and b["n"]["s2"] == 118  # row 7 pending (both), row 0 missing-B03 (S2)
    eng = RetrievalEngine.load(settings)  # catalog loads from the parquet written above
    assert eng is not None and eng.weight_tuned and eng.confidence is not None
    out = eng.search(fs.patch_ids[10], "s1", "s2", 5)
    assert len(out["results"]) == 5
