"""Alignment heads: loss components, false-negative masking, training behaviour, checkpoint round trip."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from app.training.heads import AlignmentModel, HeadConfig, alignment_loss, info_nce, same_location_mask
from app.training.runs import embed_all, load_run, run_path
from app.training.trainer import TrainConfig, train_heads
from test_train_helpers import fresh_settings, make_feature_set


def test_projection_head_output_is_unit_norm():
    m = AlignmentModel(HeadConfig(in_dim=16))
    z = m.encode("s1", torch.randn(7, 16))
    assert z.shape == (7, 256)
    assert torch.allclose(z.norm(dim=1), torch.ones(7), atol=1e-5)
    assert m.temperature == pytest.approx(0.07, rel=1e-4)


def test_same_location_mask_threshold():
    lat = torch.tensor([45.0, 45.0 + 0.5 / 111.19, 45.0 + 5 / 111.19])
    lon = torch.tensor([10.0, 10.0, 10.0])
    mask = same_location_mask(lat, lon, 1.3)
    assert mask.diag().all()
    assert mask[0, 1] and mask[1, 0]          # ~0.5 km apart
    assert not mask[0, 2] and not mask[1, 2]  # ~5 km apart


def test_false_negative_mask_removes_same_location_negatives():
    torch.manual_seed(0)
    z1 = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    z2 = torch.nn.functional.normalize(z1 + 0.05 * torch.randn(4, 8), dim=1)
    scale = torch.tensor(10.0)
    # items 0 and 1 are at the same location -> they are not negatives of each other
    fn = torch.zeros(4, 4, dtype=torch.bool)
    fn[0, 1] = fn[1, 0] = True
    fn |= torch.eye(4, dtype=torch.bool)
    plain = info_nce(z1, z2, scale, None)
    masked = info_nce(z1, z2, scale, fn)
    assert masked < plain
    # identity mask (diagonal only) must equal no mask: positives are never masked
    assert info_nce(z1, z2, scale, torch.eye(4, dtype=torch.bool)).item() == pytest.approx(plain.item())


def test_null_labels_excluded_from_bce_only():
    torch.manual_seed(0)
    m = AlignmentModel(HeadConfig(in_dim=8)).eval()
    x1, x2 = torch.randn(6, 8), torch.randn(6, 8)
    lat, lon = torch.arange(6.0), torch.arange(6.0)
    y = (torch.rand(6, 19) > 0.8).float()
    none = torch.zeros(6, dtype=torch.bool)
    a = alignment_loss(m, x1, x2, lat, lon, y, none)
    b = alignment_loss(m, x1, x2, lat, lon, 1 - y, none)  # labels of masked rows are irrelevant
    assert a["bce"].item() == 0.0 and a["loss"].item() == pytest.approx(a["nce"].item())
    assert a["loss"].item() == pytest.approx(b["loss"].item())
    some = none.clone()
    some[:3] = True
    c = alignment_loss(m, x1, x2, lat, lon, y, some)
    d = alignment_loss(m, x1, x2, lat, lon, y.clone().index_put_((torch.arange(3, 6),), 1 - y[3:]), some)
    assert c["loss"].item() == pytest.approx(d["loss"].item())  # rows 3..5 are masked out
    assert c["loss"].item() == pytest.approx(c["nce"].item() + 0.5 * c["bce"].item())


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    fs = make_feature_set()
    settings = fresh_settings(tmp_path_factory.mktemp("run"))
    out = run_path(settings, "synth_run")
    cfg = TrainConfig(encoder="synth", seed=0, epochs=25, lr=2e-3, batch_size=32, patience=25)
    metrics = train_heads(fs, cfg, out, extra_config={"run_id": "synth_run"})
    return fs, settings, out, metrics


def test_training_reduces_loss_and_beats_chance(trained):
    fs, _, out, metrics = trained
    assert metrics["last_train_loss"] < 0.7 * metrics["first_train_loss"]
    n_val = len(fs.rows("val", both=True))
    chance = 10 / n_val
    assert metrics["best_val_recall@10"] > chance + 0.15
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(log) == metrics["epochs_run"] and "val_recall@10" in log[0]


def test_run_artifacts_and_checkpoint_roundtrip(trained):
    fs, settings, out, metrics = trained
    for f in ("heads.pt", "config.json", "metrics_val.json", "log.jsonl"):
        assert (out / f).is_file()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["seed"] == 0 and cfg["split_name"] == "grouped_v1" and cfg["encoder"] == "synth"
    model, cfg2 = load_run(settings, "synth_run")
    emb, probs = embed_all(model, fs)
    assert emb["s1"].shape == (fs.n, 256) and probs["s2"].shape == (fs.n, 19)
    assert np.allclose(np.linalg.norm(emb["s1"], axis=1), 1.0, atol=1e-4)
    assert ((probs["s1"] >= 0) & (probs["s1"] <= 1)).all()


def test_training_is_deterministic_per_seed(tmp_path):
    fs = make_feature_set(n=120)
    cfg = TrainConfig(encoder="synth", seed=3, epochs=3, batch_size=32, patience=5)
    a = train_heads(fs, cfg, tmp_path / "a")
    b = train_heads(fs, cfg, tmp_path / "b")
    assert a["last_train_loss"] == pytest.approx(b["last_train_loss"], rel=1e-6)


def test_early_stopping_triggers(tmp_path):
    fs = make_feature_set(n=120)
    cfg = TrainConfig(encoder="synth", epochs=200, lr=1e-2, batch_size=32, patience=2)
    m = train_heads(fs, cfg, tmp_path / "es")
    assert m["stopped_early"] and m["epochs_run"] < 200
    assert m["best_epoch"] <= m["epochs_run"] - 2
