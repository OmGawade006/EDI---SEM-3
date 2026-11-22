"""Train the alignment heads on cached frozen-encoder features (CPU, minutes).

Usage (from backend/):
    python scripts/train_heads.py --encoder croma_base --seed 0
    python scripts/train_heads.py --encoder croma_base --seeds 0 1 2

Reads artifacts/features/<encoder>/{s1,s2}.npy + artifacts/cache/index.parquet + the catalog (grouped_v1 split).
Writes artifacts/runs/<run_id>/{heads.pt, config.json, metrics_val.json, log.jsonl}.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import _common  # noqa: F401  (makes ``app`` importable)
import torch

from app.training.data import features_dir, load_feature_set, runs_dir
from app.training.trainer import TrainConfig, train_heads


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="croma_base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="train one run per seed (overrides --seed)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience (epochs) on val R@10")
    ap.add_argument("--bce-weight", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-false-negative-mask", action="store_true", help="ablation: disable same-location masking")
    ap.add_argument("--run-id", default=None, help="only valid with a single seed; default <encoder>_heads_s<seed>_<utc>")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    settings, log = _common.init("train_heads")
    torch.set_num_threads(max(1, args.threads))
    seeds = args.seeds if args.seeds else [args.seed]
    if args.run_id and len(seeds) > 1:
        raise SystemExit("--run-id can only be used with a single seed")

    fs = load_feature_set(settings, args.encoder)
    log.info("features: N=%d dim=%d train(both)=%d val(both)=%d", fs.n, fs.dim,
             len(fs.rows("train", both=True)), len(fs.rows("val", both=True)))
    meta_path = features_dir(settings, args.encoder) / "meta.json"
    feat_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for seed in seeds:
        cfg = TrainConfig(
            encoder=args.encoder, seed=seed, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, patience=args.patience, bce_weight=args.bce_weight, dropout=args.dropout,
            false_negative_mask=not args.no_false_negative_mask,
        )
        run_id = args.run_id or f"{args.encoder}_heads_s{seed}_{stamp}"
        out = runs_dir(settings) / run_id
        log.info("run %s -> %s", run_id, out)
        metrics = train_heads(fs, cfg, out, log_fn=log.info, extra_config={"run_id": run_id, "features_meta": feat_meta})
        log.info("run %s done: best epoch %d, val R@10 %.4f", run_id, metrics["best_epoch"], metrics["best_val_recall@10"])
        print(json.dumps({"run_id": run_id, **metrics}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
