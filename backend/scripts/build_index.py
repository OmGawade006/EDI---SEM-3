"""Build the retrieval index from features (+ trained heads).

Usage (from backend/):
    python scripts/build_index.py --frozen croma_base            # frozen-embedding baseline index
    python scripts/build_index.py --run-id <run_id>              # aligned heads; picks up eval artifacts if present

Writes artifacts/index/<version>/ (+ manifest.json) and marks it active (artifacts/index/active.json) unless
--no-activate. When artifacts/eval/<eval-id>/{confidence,verifier}.json exist (written by evaluate.py) they are
copied into the index so the engine uses the VAL-tuned verification weight and the VAL-fitted confidence model.
Gallery = ALL patches with usable features (not only test).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import _common  # noqa: F401

from app.retrieval.builder import build_index_dir
from app.training.data import eval_dir, load_feature_set
from app.training.runs import embed_all, frozen_embeddings, load_run, run_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id")
    g.add_argument("--frozen", metavar="ENCODER")
    ap.add_argument("--version", default=None)
    ap.add_argument("--eval-id", default=None, help="eval dir to take confidence/verifier from (default: run id / frozen_<encoder>)")
    ap.add_argument("--backend", choices=["auto", "faiss", "numpy"], default="auto")
    ap.add_argument("--no-activate", action="store_true")
    args = ap.parse_args()

    settings, log = _common.init("build_index")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    if args.frozen:
        fs = load_feature_set(settings, args.frozen)
        emb, probs, run_id, embedding, heads_path = frozen_embeddings(fs), None, None, "frozen", None
        eval_id = args.eval_id or f"frozen_{args.frozen}"
    else:
        model, cfg = load_run(settings, args.run_id)
        fs = load_feature_set(settings, cfg["encoder"])
        emb, probs = embed_all(model, fs)
        run_id, embedding, heads_path = args.run_id, "heads", run_path(settings, args.run_id) / "heads.pt"
        eval_id = args.eval_id or args.run_id
    ed = eval_dir(settings) / eval_id
    conf_path = ed / "confidence.json"
    weight = None
    vpath = ed / "verifier.json"
    if probs is not None and vpath.is_file():
        weight = float(json.loads(vpath.read_text(encoding="utf-8"))["weight"])
    version = args.version or f"{(run_id or 'frozen_' + fs.encoder)}_{stamp}"
    out = build_index_dir(
        settings, fs, emb, probs, version=version, run_id=run_id, embedding=embedding, backend=args.backend,
        verification_weight=weight, confidence_path=conf_path, heads_path=heads_path, eval_id=eval_id,
        activate=not args.no_activate,
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    log.info("built index %s: n=%s backend=%s label_head=%s weight=%s confidence=%s", version, manifest["n"],
             manifest["backend"], manifest["label_head"], weight, conf_path.is_file())
    print(json.dumps({"version": version, "path": str(out), **{k: manifest[k] for k in ("n", "backend", "dim")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
