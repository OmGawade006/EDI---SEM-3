"""Training loop for the alignment heads (SPEC section 7.3). CPU-friendly: works on cached features only."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from app.evaluation import metrics as M
from app.training.data import FeatureSet
from app.training.heads import AlignmentModel, HeadConfig, alignment_loss
from app.training.runs import save_checkpoint


@dataclass
class TrainConfig:
    encoder: str = "croma_base"
    seed: int = 0
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    patience: int = 10
    bce_weight: float = 0.5
    dropout: float = 0.1
    hidden_dim: int = 512
    out_dim: int = 256
    init_temperature: float = 0.07
    false_negative_mask: bool = True
    split_name: str = "grouped_v1"
    val_k: int = 10


def val_pair_recall(model: AlignmentModel, fs: FeatureSet, rows: np.ndarray, k: int = 10) -> dict[str, float]:
    """Cross-modal exact-pair Recall@k on ``rows`` (all have both modalities) in both directions."""
    z1 = model.embed_numpy("s1", fs.s1[rows])
    z2 = model.embed_numpy("s2", fs.s2[rows])
    sim = z1 @ z2.T
    diag = np.diag(sim)
    r_s1_s2 = 1.0 + (sim > diag[:, None]).sum(axis=1)   # query S1 -> gallery S2
    r_s2_s1 = 1.0 + (sim > diag[None, :]).sum(axis=0)   # query S2 -> gallery S1
    a, b = float(M.pair_recall_at_k(r_s1_s2, k).mean()), float(M.pair_recall_at_k(r_s2_s1, k).mean())
    return {"s1_to_s2": a, "s2_to_s1": b, "mean": 0.5 * (a + b)}


def train_heads(
    fs: FeatureSet,
    cfg: TrainConfig,
    out_dir: Path,
    log_fn: Callable[[str], None] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train heads on the ``train`` rows with both modalities; early-stop on val cross-modal Recall@``val_k``.

    Writes ``heads.pt`` (best epoch), ``config.json``, ``metrics_val.json``, ``log.jsonl`` into ``out_dir``
    and returns the metrics dict."""
    say = log_fn or (lambda s: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = fs.rows("train", both=True)
    va = fs.rows("val", both=True)
    if len(tr) < 2:
        raise ValueError(f"need >= 2 train rows with both modalities, got {len(tr)}")
    if len(va) < 2:
        raise ValueError(f"need >= 2 val rows with both modalities, got {len(va)}")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = AlignmentModel(HeadConfig(
        in_dim=fs.dim, hidden_dim=cfg.hidden_dim, out_dim=cfg.out_dim, dropout=cfg.dropout,
        init_temperature=cfg.init_temperature,
    ))
    for m in ("s1", "s2"):
        x = fs.feats(m)[tr]
        model.head(m).set_input_stats(x.mean(axis=0), x.std(axis=0))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    X1 = torch.as_tensor(fs.s1[tr])
    X2 = torch.as_tensor(fs.s2[tr])
    LAT = torch.as_tensor(fs.lat[tr])
    LON = torch.as_tensor(fs.lon[tr])
    Y = torch.as_tensor(fs.y19[tr])
    YM = torch.as_tensor(fs.has_labels[tr])

    best = {"val": -1.0, "epoch": 0, "detail": {}}
    bad = 0
    stopped_early = False
    log_path = out_dir / "log.jsonl"
    log_path.write_text("", encoding="utf-8")
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    epochs_run = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(tr)))
        sums = {"loss": 0.0, "nce": 0.0, "bce": 0.0}
        n_batches = 0
        for s in range(0, len(tr), cfg.batch_size):
            b = perm[s: s + cfg.batch_size]
            if len(b) < 2:
                continue
            out = alignment_loss(
                model, X1[b], X2[b], LAT[b], LON[b], Y[b], YM[b], cfg.bce_weight, cfg.false_negative_mask
            )
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            for k in sums:
                sums[k] += float(out[k].detach())
            n_batches += 1
        sched.step()
        epochs_run = epoch
        vr = val_pair_recall(model, fs, va, cfg.val_k)
        row = {
            "epoch": epoch, **{f"train_{k}": v / max(1, n_batches) for k, v in sums.items()},
            f"val_recall@{cfg.val_k}": vr["mean"], f"val_recall@{cfg.val_k}_s1_to_s2": vr["s1_to_s2"],
            f"val_recall@{cfg.val_k}_s2_to_s1": vr["s2_to_s1"], "temperature": model.temperature,
            "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        history.append(row)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        say(f"epoch {epoch:3d} loss {row['train_loss']:.4f} val R@{cfg.val_k} {vr['mean']:.4f} T {model.temperature:.3f}")
        if vr["mean"] > best["val"] + 1e-9:
            best = {"val": vr["mean"], "epoch": epoch, "detail": vr}
            save_checkpoint(out_dir / "heads.pt", model, epoch, {"val_recall": vr["mean"]})
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                stopped_early = True
                break

    metrics = {
        "criterion": f"val cross-modal Recall@{cfg.val_k} (mean of S1->S2 and S2->S1, exact pair)",
        "best_epoch": best["epoch"], f"best_val_recall@{cfg.val_k}": best["val"],
        "best_val_detail": best["detail"], "epochs_run": epochs_run, "stopped_early": stopped_early,
        "first_train_loss": history[0]["train_loss"], "last_train_loss": history[-1]["train_loss"],
        "n_train": int(len(tr)), "n_val": int(len(va)), "train_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "metrics_val.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    config = {
        **asdict(cfg), "feature_dim": fs.dim, "head_config": model.cfg.to_dict(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "torch_version": torch.__version__,
        "n_train": int(len(tr)), "n_val": int(len(va)), **(extra_config or {}),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return metrics
