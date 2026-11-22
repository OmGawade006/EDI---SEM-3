"""Export a training checkpoint (ckpt_last.pt / ckpt_best.pt) to the official CROMA layout, locally.

Needed because the first Kaggle run selected its "best" epoch on raw GAP recall (chance-level noise) and
exported epoch 1; this exports the epoch stored in ckpt_last.pt instead. Rebuilds the model exactly as
reben_finetune.py does (pretrained CROMA_base + configure_trainable from the checkpoint's cfg), copies the
trained parameters, merges LoRA if any, and writes the official-layout state + a JSON sidecar.

Usage: python export_checkpoint.py <ckpt.pt> <CROMA_base.pt> <out.pt> [--sidecar-from <original sidecar.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reben_finetune as rf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("pretrained"); ap.add_argument("out")
    ap.add_argument("--sidecar-from", default=None, help="copy norm_stats/preprocessing/selection info from this sidecar")
    a = ap.parse_args()
    torch = rf._torch()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = rf.build_model_classes()["FTModel"](rf.ARCHS[cfg["arch"]])
    prov = rf.load_pretrained(model, a.pretrained)
    rf.configure_trainable(model, cfg["unfreeze_blocks"], cfg["lora_r"], cfg.get("lora_alpha", 2.0 * max(cfg["lora_r"], 1)))
    named = dict(model.named_parameters())
    missing = [k for k in ck["model"] if k not in named]
    if missing:
        raise SystemExit(f"checkpoint keys not in model: {missing[:5]} (+{len(missing) - 5 if len(missing) > 5 else 0})")
    for k, v in ck["model"].items():
        named[k].data.copy_(v)
    rf.merge_lora(model)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rf.atomic_save(rf.official_state(model), out)
    state = ck.get("state", {})
    meta = {"file": out.name, "bytes": out.stat().st_size, "sha256": rf._sha256(out), "source_checkpoint": str(a.ckpt),
            "epoch": state.get("epoch"), "step": state.get("step"), "n_trained_tensors": len(ck["model"]),
            "pretrained": prov, "cfg": cfg}
    if a.sidecar_from:
        src = json.loads(Path(a.sidecar_from).read_text(encoding="utf-8"))
        for key in ("norm_stats", "preprocessing", "selection", "leakage_guard", "n_train_used", "n_val_used", "arch"):
            if key in src:
                meta[key] = src[key]
        meta["note"] = "exported locally from ckpt_last (final epoch); the Kaggle sidecar's best_epoch selection was on chance-level GAP recall"
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("file", "bytes", "epoch", "step", "n_trained_tensors")}, indent=2))


if __name__ == "__main__":
    main()
