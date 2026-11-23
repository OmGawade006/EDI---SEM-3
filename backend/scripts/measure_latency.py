"""Latency of the live query path (task 12): single-query encoder forward for S1 and S2, plus end-to-end query latency.

What is timed, per query, for the live model the API uses (LiveModel = frozen CROMA-base + fine-tuned CROMA-base +
alignment head + label head, loaded as in app.explainability.service / app.upload.service):

  to_u_ms        standardise the raw cache array (batch 1)
  encoder_ms     frozen + fine-tuned CROMA forward (LiveModel.concat_features): the ENCODER forward
  heads_ms       alignment head + label head probabilities
  encode_total_ms  to_u + encoder + heads   == what UploadService.encode times for an uploaded image
  search_wall_ms engine.search_vector(...) for that embedding (cross-modal: S1 query -> S2 gallery and back),
                 the same call POST /retrieval/search/upload makes
  search_trace_ms sum of the executed stage ms in the engine's own trace for that call, excluding its 'encode' stage
                 (existing search timing; cross-check of search_wall_ms)
  e2e_ms         encode_total_ms + search_wall_ms: end-to-end upload-style query latency
  patch_search_ms engine.search(patch_id, ...) for a dataset-patch query (POST /retrieval/search). This path does NOT run
                 an encoder (it reads the cached index embedding), so it is search-only.

Stages are timed inside one forward per query, so each query is encoded once. Not timed: the read of the query's raw
array from the memory-mapped cache (before the timer) and the one-off DuplicateIndex build the upload path runs on first
use. Warm-up runs are executed and discarded. Torch threads are set per configuration.

Usage (from backend/):
    python scripts/measure_latency.py --n 3          # smoke
    python scripts/measure_latency.py --n 30         # full run (run alone on the CPU)
Writes artifacts/reports/<out-name>.json and .md (default latency_v1). A run with n < 30 is labelled "smoke".
"""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _common  # noqa: F401  (puts backend/ on sys.path)
import numpy as np

from _common import init, write_json  # noqa: E402

DEFAULT_THREADS = "4,2"
DEFAULT_MODALITIES = "s1,s2"
TOP_K = 10
FULL_RUN_MIN_N = 30
STAGE_KEYS = ("to_u_ms", "encoder_ms", "heads_ms", "encode_total_ms", "search_wall_ms", "search_trace_ms",
              "e2e_ms", "patch_search_ms")


# ---------------------------------------------------------------- statistics
def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summarize(values: list[Any]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "median": None, "p90": None, "mean": None, "min": None, "max": None}
    return {"n": len(vals), "median": round(percentile(vals, 50), 3), "p90": round(percentile(vals, 90), 3),
            "mean": round(float(np.mean(vals)), 3), "min": round(min(vals), 3), "max": round(max(vals), 3)}


# ---------------------------------------------------------------- environment
class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def total_ram_gb() -> float | None:
    try:
        if os.name != "nt":
            return None
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return None
        return round(st.ullTotalPhys / 1024 ** 3, 2)
    except Exception:  # noqa: BLE001 - informational only
        return None


def hardware_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": total_ram_gb(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------- measurement
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=30, help="timed queries per configuration (default 30)")
    ap.add_argument("--warmup", type=int, default=3, help="discarded warm-up queries per configuration (default 3)")
    ap.add_argument("--threads", default=DEFAULT_THREADS, help="comma-separated torch thread counts (default 4,2)")
    ap.add_argument("--modalities", default=DEFAULT_MODALITIES, help="query modalities (default s1,s2)")
    ap.add_argument("--out-name", default="latency_v1", help="file stem under artifacts/reports (default latency_v1)")
    args = ap.parse_args(argv)
    if args.n < 1 or args.warmup < 0:
        ap.error("--n must be >= 1 and --warmup >= 0")
    args.thread_list = [int(x) for x in args.threads.split(",") if x.strip()]
    args.mod_list = [m.strip() for m in args.modalities.split(",") if m.strip()]
    if not args.thread_list or any(m not in ("s1", "s2") for m in args.mod_list):
        ap.error("--threads needs integers; --modalities must be s1 and/or s2")
    return args


def _query_rows(store: Any, engine: Any, modality: str, total: int) -> np.ndarray:
    """Evenly spaced cache rows that are usable for ``modality`` AND present in the active index (so the same patch
    can be used for the dataset-patch search too). Returns ``total`` row numbers (repeats only if too few)."""
    cand = [int(r) for r in np.flatnonzero(store.usable[modality]) if store.patch_ids[int(r)] in engine.pos[modality]]
    if not cand:
        raise SystemExit(f"no cache patch with usable {modality} data is in the active index")
    idx = np.linspace(0, len(cand) - 1, total).round().astype(int)
    return np.asarray(cand)[idx]


def measure_config(model: Any, store: Any, engine: Any, modality: str, threads: int, warmup: int, n: int) -> dict[str, Any]:
    import torch

    from app.api.schemas import SearchFilters, SearchOptions

    torch.set_num_threads(threads)
    target = "s2" if modality == "s1" else "s1"
    filters, options = SearchFilters().model_dump(), SearchOptions().model_dump()
    total = warmup + n
    rows = _query_rows(store, engine, modality, total)
    series: dict[str, list[float]] = {k: [] for k in STAGE_KEYS}
    for i, row in enumerate(rows):
        pid = store.patch_ids[int(row)]
        raw = store.raw(pid, modality)                      # cache read: outside the timers
        with torch.no_grad():
            t0 = time.perf_counter()
            u = model.to_u(modality, raw)
            t1 = time.perf_counter()
            zc = model.concat_features(modality, u)         # frozen + fine-tuned CROMA forward (the encoder)
            t2 = time.perf_counter()
            z = model.heads.encode(modality, zc)[0].numpy().astype(np.float32)
            probs = model.heads.label_probs_numpy(z[None, :])[0]
            t3 = time.perf_counter()
        s0 = time.perf_counter()
        res = engine.search_vector(z, modality, target, top_k=TOP_K, filters=filters, options=options,
                                   query_label_probs=probs, query_lat_lon=None,
                                   encode_ms=(t3 - t0) * 1000.0,
                                   encode_note="live model forward (frozen + fine-tuned CROMA, alignment head)")
        s1 = time.perf_counter()
        p0 = time.perf_counter()
        engine.search(pid, modality, target, top_k=TOP_K, filters=filters, options=options)
        p1 = time.perf_counter()
        if i < warmup:
            continue
        enc_total = (t3 - t0) * 1000.0
        search_wall = (s1 - s0) * 1000.0
        series["to_u_ms"].append((t1 - t0) * 1000.0)
        series["encoder_ms"].append((t2 - t1) * 1000.0)
        series["heads_ms"].append((t3 - t2) * 1000.0)
        series["encode_total_ms"].append(enc_total)
        series["search_wall_ms"].append(search_wall)
        # the engine's own trace, minus its 'encode' stage (which holds the encoder time passed in encode_ms)
        series["search_trace_ms"].append(sum(st["ms"] for st in res["trace"]["stages"]
                                             if st.get("ms") is not None and st.get("name") != "encode"))
        series["e2e_ms"].append(enc_total + search_wall)
        series["patch_search_ms"].append((p1 - p0) * 1000.0)
    return {
        "threads": threads, "modality": modality, "target_modality": target, "top_k": TOP_K,
        "warmup": warmup, "timed": n,
        "stages": {k: summarize(v) for k, v in series.items()},
    }


def build_payload(args: argparse.Namespace, configs: list[dict[str, Any]], load: dict[str, Any],
                  setup: dict[str, Any], software: dict[str, Any]) -> dict[str, Any]:
    run_kind = "full" if args.n >= FULL_RUN_MIN_N else "smoke"
    return {
        "task": "latency_v1",
        "run_kind": run_kind,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "software": software,
        "setup": setup,
        "load_s": load,
        "configs": configs,
        "notes": [
            "Batch size 1, float32, CPU, no GPU. Each query is encoded by BOTH CROMA-base encoders (frozen and fine-tuned).",
            "encoder_ms covers LiveModel.concat_features only; encode_total_ms adds the alignment and label heads; this is "
            "the same work UploadService.encode times for an uploaded image.",
            "e2e_ms = encode_total_ms + search_wall_ms (upload-style query). patch_search_ms is a dataset-patch query: "
            "no encoder runs at request time (cached index embedding), so it is search only.",
            "Excluded from timers: cache read of the raw query array and the one-off duplicate-signature index build.",
            "Load time covers PatchStore + RetrievalEngine + LiveModel.load (frozen CROMA, fine-tuned CROMA, heads); "
            "it was measured once, with torch threads set to the first configuration value.",
            "Percentiles use numpy linear interpolation over the timed queries only (warm-up discarded).",
        ],
    }


def render_md(p: dict[str, Any]) -> str:
    hw, st = p["hardware"], p["setup"]
    kind = "FULL" if p["run_kind"] == "full" else "SMOKE"
    lines = [
        f"# Latency v1 ({kind} run, n = {st['timed']} timed per configuration)",
        "",
        f"Generated {p['generated_at']} by `backend/scripts/measure_latency.py`. Measured values only.",
        "",
        "## Hardware and software",
        "",
        f"- Processor: {hw['processor']} ({hw['logical_cpus']} logical CPUs), machine {hw['machine']}",
        f"- Total RAM: {hw['total_ram_gb']} GB; platform: {hw['platform']}",
        f"- Python {hw['python']}, torch {p['software']['torch']}, numpy {p['software']['numpy']}",
        "",
        "## Setup",
        "",
        f"- Encoder: {st['encoder']} (frozen CROMA-base + fine-tuned CROMA-base + alignment head, batch 1)",
        f"- Index: {st['index_version']} (run {st['run_id']}); gallery S1 {st['gallery']['s1']}, S2 {st['gallery']['s2']}",
        f"- Warm-up {st['warmup']} (discarded), timed {st['timed']} per configuration, top_k {TOP_K}, cross-modal search",
        "",
        "## Model load (one-off)",
        "",
        "| Component | Seconds |",
        "|---|---|",
    ]
    for k, v in p["load_s"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Per-query latency (ms)", "",
              "| Threads | Query | Stage | n | Median | P90 | Mean |", "|---|---|---|---|---|---|---|"]
    for c in p["configs"]:
        for k in STAGE_KEYS:
            s = c["stages"][k]
            lines.append(f"| {c['threads']} | {c['modality']} -> {c['target_modality']} | {k} | {s['n']} | "
                         f"{s['median']} | {s['p90']} | {s['mean']} |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in p["notes"]] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings, log = init("edi.latency")
    import torch

    from app.explainability.model import ExplainerPaths, LiveModel, PatchStore
    from app.retrieval.engine import RetrievalEngine

    paths = ExplainerPaths.resolve(settings)
    reason = paths.unavailable_reason()
    if reason is not None:
        sys.exit("Live model is not available: " + reason)

    t = time.perf_counter()
    store = PatchStore(settings.cache_dir)
    store_s = time.perf_counter() - t
    t = time.perf_counter()
    engine = RetrievalEngine.load(settings)
    engine_s = time.perf_counter() - t
    if engine is None:
        sys.exit("No usable retrieval index is active.")
    t = time.perf_counter()
    model = LiveModel.load(paths, threads=args.thread_list[0])
    model_s = time.perf_counter() - t
    load = {"patch_store": round(store_s, 3), "retrieval_engine": round(engine_s, 3),
            "live_model_frozen_ft_heads": round(model_s, 3)}
    log.info("loaded in %.1fs (%s)", store_s + engine_s + model_s, load)

    configs: list[dict[str, Any]] = []
    for threads in args.thread_list:
        for mod in args.mod_list:
            cfg = measure_config(model, store, engine, mod, threads, args.warmup, args.n)
            log.info("threads %d %s: encode median %.0f ms, e2e median %.0f ms", threads, mod,
                     cfg["stages"]["encode_total_ms"]["median"] or -1, cfg["stages"]["e2e_ms"]["median"] or -1)
            configs.append(cfg)
    torch.set_num_threads(args.thread_list[0])

    setup = {
        "encoder": engine.manifest.get("encoder"), "index_version": engine.version,
        "run_id": engine.manifest.get("run_id"), "gallery": {m: len(engine.ids[m]) for m in ("s1", "s2")},
        "warmup": args.warmup, "timed": args.n, "threads": args.thread_list, "modalities": args.mod_list,
        "command": " ".join(sys.argv),
    }
    software = {"torch": torch.__version__, "numpy": np.__version__}
    payload = build_payload(args, configs, load, setup, software)

    out_dir = Path(settings.reports_dir)
    write_json(out_dir / f"{args.out_name}.json", payload)
    (out_dir / f"{args.out_name}.md").write_text(render_md(payload), encoding="utf-8")
    log.info("wrote %s", out_dir / f"{args.out_name}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
