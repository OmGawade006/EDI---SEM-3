#!/usr/bin/env python
"""Fine-tune CROMA-base for S1<->S2 retrieval on BigEarthNet v2.0 (reBEN). Single file, Kaggle script kernel.

Pipeline (all stages are restartable)
    prepare   metadata.parquet -> selection (leakage-excluded, seeded subset) -> selection.parquet
    extract   stream BigEarthNet-S1/S2.tar.zst from Zenodo (HTTP Range resume, zstd + tar streaming, nothing
              but the selected patches is decoded) into compact numpy shards on local scratch
    stats     per-channel normalisation statistics from the TRAIN subset (CROMA's mean +- 2 std convention)
    train     S1/S2 CROMA encoders, last N blocks unfrozen (or LoRA), projection heads, symmetric InfoNCE with
              same-location false-negative masking + 0.5 x multi-label BCE (19 classes), AMP, cosine LR,
              checkpoint every epoch (and every --ckpt-every-steps), resumable, metrics.jsonl
    export    croma_base_reben_ft.pt in the OFFICIAL CROMA layout (keys s1_encoder, s1_GAP_FFN, s2_encoder,
              s2_GAP_FFN) so ``app.models.croma.load_croma(weights_path=...)`` loads it, plus a .json sidecar
              with the normalisation statistics the encoder must be used with.

Verified facts about the data (probed from the real Zenodo record 10891137, see README.md)
    * files: BigEarthNet-S1.tar.zst (54,439,153,171 B), BigEarthNet-S2.tar.zst (63,251,710,377 B),
      metadata.parquet (3.6 MB), metadata_for_patches_with_snow_cloud_or_shadow.parquet, Reference_Maps.tar.zst
    * tar layout: BigEarthNet-S2/<scene>/<patch_id>/<patch_id>_<BAND>.tif (uint16; B02,B03,B04,B08 120x120;
      B05,B06,B07,B8A,B11,B12 60x60; B01,B09 20x20; no B10) and BigEarthNet-S1/<scene>/<s1_name>/<s1_name>_{VV,VH}.tif
      (float32 120x120, dB). The server supports HTTP Range (206).
    * metadata.parquet columns: patch_id, labels (list of 19-class names), split (train/validation/test), country,
      s1_name, s2v1_name (the BigEarthNet v1 patch name -> used for the BEN-GE-8K leakage guard),
      contains_seasonal_snow, contains_cloud_or_shadow.

CROMA model code (the unimodal part: two ViT encoders + GAP FFNs) is a minimal copy of the official
https://github.com/antofuller/CROMA ``use_croma.py`` (MIT License, Copyright (c) 2023 Anthony Fuller;
Fuller, Millard, Green, NeurIPS 2023). Parameter names/shapes are identical, so official checkpoints load
unchanged. Pretrained weights: Hugging Face ``antofuller/CROMA`` / ``CROMA_base.pt`` (MIT).

Examples
    Kaggle:   python reben_finetune.py                      (defaults: 120k train + 10k val pairs, 8 epochs)
    Local:    python reben_finetune.py --dry-run            (synthetic tiny tar.zst, tiny random model, CPU)
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.client
import io
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

PROCESS_T0 = time.time()  # wall-clock start of the whole run; the time budget covers download + training (Kaggle kills at 12 h)
import zlib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------------------------- constants
ZENODO_RECORD = "10891137"
ZENODO_BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files"
FILES = {
    "s1": "BigEarthNet-S1.tar.zst",
    "s2": "BigEarthNet-S2.tar.zst",
    "meta": "metadata.parquet",
}
KNOWN_SIZES = {"s1": 54_439_153_171, "s2": 63_251_710_377, "meta": 3_616_349}  # bytes, Zenodo record
META_MD5 = "55687065e77b6d0b0f1ff604a6e7b49c"

CLASS_NAMES: tuple[str, ...] = (  # the 19 reBEN labels, verified against metadata.parquet
    "Agro-forestry areas", "Arable land", "Beaches, dunes, sands", "Broad-leaved forest", "Coastal wetlands",
    "Complex cultivation patterns", "Coniferous forest", "Industrial or commercial units", "Inland waters",
    "Inland wetlands",
    "Land principally occupied by agriculture, with significant areas of natural vegetation", "Marine waters",
    "Mixed forest", "Moors, heathland and sclerophyllous vegetation",
    "Natural grassland and sparsely vegetated areas", "Pastures", "Permanent crops",
    "Transitional woodland, shrub", "Urban fabric",
)
S1_BANDS = ("VV", "VH")
CROMA_S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
# native-resolution storage groups (bilinear upsampling to 120 happens on the GPU)
S2_GROUPS: dict[str, tuple[tuple[str, ...], int]] = {
    "s2_10": (("B02", "B03", "B04", "B08"), 120),
    "s2_20": (("B05", "B06", "B07", "B8A", "B11", "B12"), 60),
    "s2_60": (("B01", "B09"), 20),
}
_CAT_ORDER = [b for g in ("s2_10", "s2_20", "s2_60") for b in S2_GROUPS[g][0]]
S2_TO_CROMA_PERM = [_CAT_ORDER.index(b) for b in CROMA_S2_BANDS]
IMG = 120
BYTES_PER_PAIR = 2 * IMG * IMG * 2 + sum(len(b) * s * s * 2 for b, s in S2_GROUPS.values())  # s1 f16 + s2 u16 native


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def ensure_deps() -> None:
    """Kaggle images lack zstandard/tifffile at times; internet is on in the kernel, so install what is missing."""
    missing = []
    for mod, pipname in (("zstandard", "zstandard"), ("tifffile", "tifffile"), ("pandas", "pandas"), ("pyarrow", "pyarrow")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pipname)
    if missing:
        log(f"installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


# ================================================================================ A. resumable HTTP stream
class ResumableHTTP(io.RawIOBase):
    """Raw binary stream over an HTTP(S) URL that survives dropped connections.

    On any network error (or a premature EOF when the total size is known) it reconnects with
    ``Range: bytes=<pos>-`` and continues the SAME compressed byte sequence, so the zstd decoder and the tar
    reader sitting on top never notice. ``pos`` counts compressed bytes consumed."""

    def __init__(self, url: str, retries: int = 15, timeout: float = 90.0, backoff_max: float = 60.0,
                 backoff_base: float = 0.5) -> None:
        super().__init__()
        self.url, self.retries, self.timeout = url, retries, timeout
        self.backoff_max, self.backoff_base = backoff_max, backoff_base
        self.pos = 0
        self.total: int | None = None
        self.reconnects = 0
        self._resp: Any = None

    def readable(self) -> bool:
        return True

    def _connect(self) -> None:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-", "User-Agent": "edi-reben-finetune/1.0"})
        resp = urllib.request.urlopen(req, timeout=self.timeout)
        if self.pos > 0 and resp.status != 206:
            resp.close()
            raise OSError(f"server ignored Range (status {resp.status}) at offset {self.pos}")
        cr = resp.headers.get("Content-Range")
        if cr and "/" in cr and cr.rsplit("/", 1)[1].isdigit():
            self.total = int(cr.rsplit("/", 1)[1])
        elif self.total is None and self.pos == 0 and resp.headers.get("Content-Length", "").isdigit():
            self.total = int(resp.headers["Content-Length"])
        self._resp = resp

    def _drop(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:  # noqa: BLE001
                pass
            self._resp = None

    def readinto(self, b) -> int:  # type: ignore[override]
        attempt = 0
        while True:
            try:
                if self._resp is None:
                    self._connect()
                n = self._resp.readinto(b)
                if n == 0 and len(b) > 0:
                    if self.total is not None and self.pos < self.total:
                        raise ConnectionError(f"premature EOF at {self.pos}/{self.total}")
                    return 0
                self.pos += n
                return n
            except (OSError, http.client.HTTPException) as exc:
                self._drop()
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404, 416):
                    raise
                attempt += 1
                if attempt > self.retries:
                    raise
                self.reconnects += 1
                wait = min(self.backoff_max, self.backoff_base * 2 ** attempt)
                log(f"[http] {type(exc).__name__}: {exc} at byte {self.pos}; reconnect {attempt}/{self.retries} in {wait:.1f}s")
                time.sleep(wait)

    def close(self) -> None:
        self._drop()
        super().close()


class LocalFile(io.RawIOBase):
    """Local file with the same ``pos`` / ``total`` interface (used by --dry-run and tests)."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._f = open(path, "rb", buffering=0)
        self.total = path.stat().st_size
        self.pos = 0
        self.reconnects = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:  # type: ignore[override]
        n = self._f.readinto(b)
        self.pos += n or 0
        return n or 0

    def close(self) -> None:
        self._f.close()
        super().close()


def open_source(src: str | Path) -> ResumableHTTP | LocalFile:
    s = str(src)
    if s.startswith(("http://", "https://")):
        return ResumableHTTP(s)
    return LocalFile(Path(s))


def download_file(url: str, dest: Path, expect_md5: str | None = None) -> Path:
    """Download a small file with resume (``.part`` + Range). Verifies md5 when given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expect_md5 is None or _md5(dest) == expect_md5):
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    src = ResumableHTTP(url)
    src.pos = part.stat().st_size if part.exists() else 0
    with open(part, "ab") as fh:
        buf = bytearray(1 << 20)
        while True:
            n = src.readinto(buf)
            if n == 0:
                break
            fh.write(memoryview(buf)[:n])
    src.close()
    os.replace(part, dest)
    if expect_md5 is not None and _md5(dest) != expect_md5:
        log(f"WARNING: md5 of {dest.name} differs from the Zenodo record (new version of the dataset?)")
    return dest


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ===================================================================================== B. selection
def patch_ij(name: str) -> tuple[int, int]:
    p = name.split("_")
    return int(p[-2]), int(p[-1])


def patch_tile(patch_id: str) -> str:
    """reBEN S2 patch id '..._N9999_R022_T33UUP_26_57' -> '33UUP'."""
    return patch_id.split("_")[-3].lstrip("T")


def select_patches(meta, exclude_ids: set[str], n_train: int, n_val: int, seed: int):
    """Seeded subset of reBEN train / validation (official split), excluding ``exclude_ids`` and unlabeled patches.

    Returns (selection DataFrame, stats dict). Columns: patch_id, s1_name, split ('train'|'val'), tile, i, j, y19 (list[int])."""
    import pandas as pd

    df = meta.copy()
    stats: dict[str, Any] = {"n_metadata": int(len(df))}
    for flag in ("contains_seasonal_snow", "contains_cloud_or_shadow"):
        if flag in df:
            df = df[~df[flag].astype(bool)]
    df = df[df["labels"].map(lambda x: len(x) > 0)]
    stats["n_clean_labeled"] = int(len(df))
    hit = df["patch_id"].isin(exclude_ids)
    stats["n_excluded_leakage_in_pool"] = int(hit.sum())
    df = df[~hit]
    parts = []
    for src_split, name, n in (("train", "train", n_train), ("validation", "val", n_val)):
        pool = df[df["split"] == src_split].sort_values("patch_id").reset_index(drop=True)
        rng = np.random.default_rng(seed + (0 if name == "train" else 1))
        take = rng.permutation(len(pool))[: min(n, len(pool))]
        sub = pool.iloc[np.sort(take)].copy()
        sub["split"] = name
        stats[f"n_pool_{name}"] = int(len(pool))
        stats[f"n_selected_{name}"] = int(len(sub))
        parts.append(sub)
    sel = pd.concat(parts, ignore_index=True)
    cls_index = {c: k for k, c in enumerate(CLASS_NAMES)}
    unknown = {l for ls in sel["labels"] for l in ls if l not in cls_index}
    if unknown:
        raise ValueError(f"unknown label names in metadata: {sorted(unknown)}")
    sel["y19"] = sel["labels"].map(lambda ls: [cls_index[l] for l in ls])
    sel["tile"] = sel["patch_id"].map(patch_tile)
    ij = np.array([patch_ij(p) for p in sel["patch_id"]]).reshape(len(sel), 2)
    sel["i"], sel["j"] = ij[:, 0], ij[:, 1]
    sel = sel[["patch_id", "s1_name", "split", "tile", "i", "j", "y19"]].reset_index(drop=True)
    return sel, stats


def selection_sha(sel) -> str:
    return hashlib.sha256("\n".join(sel["split"] + ":" + sel["patch_id"]).encode()).hexdigest()


def load_exclusion(path: Path | None) -> tuple[set[str], str | None]:
    if path is None:
        return set(), None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = set(data["exclude_patch_ids"])
    return ids, hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


# ========================================================================================= C. shards
class ShardStore:
    """Memory-mapped arrays on scratch, row-aligned with the selection table.

    s1 (N,2,120,120) float16 | s2_10 (N,4,120,120) | s2_20 (N,6,60,60) | s2_60 (N,2,20,20) uint16.
    ``ok_s1`` / ``ok_s2`` mark rows that are completely written; they are persisted atomically."""

    ARRAYS = {
        "s1": ((2, IMG, IMG), np.float16),
        "s2_10": ((4, 120, 120), np.uint16),
        "s2_20": ((6, 60, 60), np.uint16),
        "s2_60": ((2, 20, 20), np.uint16),
    }

    def __init__(self, root: Path, n: int, create: bool = True) -> None:
        self.root, self.n = Path(root), n
        self.root.mkdir(parents=True, exist_ok=True)
        self.arr: dict[str, np.ndarray] = {}
        mode_new = "w+"
        for name, (shape, dt) in self.ARRAYS.items():
            f = self.root / f"{name}.npy"
            if f.is_file() and np.load(f, mmap_mode="r").shape[0] == n:
                self.arr[name] = np.load(f, mmap_mode="r+")
            elif create:
                self.arr[name] = np.lib.format.open_memmap(f, mode=mode_new, dtype=dt, shape=(n, *shape))
            else:
                raise FileNotFoundError(f)
        self.ok = {k: self._load_flags(k) for k in ("s1", "s2")}
        self._lock = threading.Lock()

    def _flag_path(self, k: str) -> Path:
        return self.root / f"ok_{k}.npy"

    def _load_flags(self, k: str) -> np.ndarray:
        p = self._flag_path(k)
        if p.is_file():
            a = np.load(p)
            if a.shape == (self.n,):
                return a.astype(bool)
        return np.zeros(self.n, dtype=bool)

    def save_flags(self, k: str) -> None:
        for name in self.arr:
            if (k == "s1") == (name == "s1"):
                self.arr[name].flush()
        tmp = self._flag_path(k).with_suffix(".tmp.npy")
        np.save(tmp, self.ok[k])
        os.replace(tmp, self._flag_path(k))

    def valid(self) -> np.ndarray:
        return self.ok["s1"] & self.ok["s2"]

    def close(self) -> None:
        for a in self.arr.values():
            a.flush()
        self.arr.clear()


_EXPECTED_SHAPES = {"s1": (IMG, IMG)}


def _band_shape(band: str) -> int:
    for _, (bands, size) in S2_GROUPS.items():
        if band in bands:
            return size
    raise KeyError(band)


def _write_patch(kind: str, store: ShardStore, row: int, bands: dict[str, np.ndarray]) -> bool:
    """Write one complete patch. Returns False (and writes nothing) if a band has an unexpected shape/dtype."""
    if kind == "s1":
        if any(bands[b].shape != (IMG, IMG) for b in S1_BANDS):
            return False
        store.arr["s1"][row] = np.stack([np.nan_to_num(bands[b].astype(np.float32), nan=-50.0) for b in S1_BANDS]).astype(np.float16)
        return True
    for g, (bl, size) in S2_GROUPS.items():
        if any(bands[b].shape != (size, size) for b in bl):
            return False
    for g, (bl, size) in S2_GROUPS.items():
        store.arr[g][row] = np.stack([bands[b] for b in bl]).astype(np.uint16)
    return True


def extract_pass(kind: str, source: str | Path, store: ShardStore, name_to_row: dict[str, int],
                 state: dict[str, Any], flag_every_s: float = 60.0) -> None:
    """One streaming pass over a tar.zst archive; fills ``store`` rows for the patches in ``name_to_row``.

    ``state`` (updated live for the progress printer): bytes, total, found, need, bad, reconnects, done.
    Patches already marked ok are skipped (resume). Stops early when every wanted patch is written."""
    import tifffile
    import zstandard

    want_bands = set(S1_BANDS) if kind == "s1" else set(CROMA_S2_BANDS)
    need_rows = {r for r in name_to_row.values() if not store.ok[kind][r]}
    state.update(need=len(need_rows), found=0, bad=0, done=False)
    if not need_rows:
        state["done"] = True
        return
    raw = open_source(source)
    state["total"] = raw.total
    br = io.BufferedReader(raw, buffer_size=1 << 23)
    sr = zstandard.ZstdDecompressor().stream_reader(br, read_size=1 << 21)
    tf = tarfile.open(fileobj=sr, mode="r|", bufsize=1 << 20)
    pending: dict[str, dict[str, np.ndarray]] = {}
    last_flush = time.time()
    try:
        for m in tf:
            state["bytes"], state["reconnects"] = raw.pos, raw.reconnects
            if not m.isfile() or not m.name.endswith(".tif"):
                continue
            base = m.name.rsplit("/", 1)[-1][:-4]
            patch, _, band = base.rpartition("_")
            row = name_to_row.get(patch)
            if row is None or row not in need_rows or band not in want_bands:
                continue
            data = tf.extractfile(m).read()  # type: ignore[union-attr]
            pending.setdefault(patch, {})[band] = tifffile.imread(io.BytesIO(data))
            if len(pending[patch]) == len(want_bands):
                bands = pending.pop(patch)
                if _write_patch(kind, store, row, bands):
                    store.ok[kind][row] = True
                    state["found"] += 1
                else:
                    state["bad"] += 1
                need_rows.discard(row)
                if not need_rows:
                    break
            if time.time() - last_flush > flag_every_s:
                store.save_flags(kind)
                last_flush = time.time()
    finally:
        state["bytes"], state["reconnects"] = raw.pos, raw.reconnects
        store.save_flags(kind)
        tf.close()
        raw.close()
    state["incomplete"] = len(pending)
    state["missing"] = len(need_rows)
    state["done"] = True


def extract_all(sources: Mapping[str, str | Path], store: ShardStore, sel, max_restarts: int, log_every: float,
                parallel: bool = True) -> dict[str, dict[str, Any]]:
    """Run the S1 and S2 passes (concurrently by default), restarting a pass after a hard stream error."""
    name_rows = {
        "s1": {n: r for r, n in enumerate(sel["s1_name"])},
        "s2": {n: r for r, n in enumerate(sel["patch_id"])},
    }
    states: dict[str, dict[str, Any]] = {k: {"bytes": 0, "total": KNOWN_SIZES[k], "found": 0, "need": 0, "bad": 0,
                                             "reconnects": 0, "done": False} for k in ("s1", "s2")}
    stop = threading.Event()

    def runner(kind: str) -> None:
        for attempt in range(max_restarts + 1):
            try:
                extract_pass(kind, sources[kind], store, name_rows[kind], states[kind])
                return
            except Exception as exc:  # noqa: BLE001  (zstd / tar / network after retries)
                log(f"[extract {kind}] pass failed ({type(exc).__name__}: {exc}); restart {attempt + 1}/{max_restarts}")
                states[kind]["error"] = f"{type(exc).__name__}: {exc}"
                if attempt == max_restarts:
                    raise

    def printer() -> None:
        t0 = time.time()
        while not stop.wait(log_every):
            dt = time.time() - t0
            for k, s in states.items():
                mbs = s["bytes"] / 1e6 / max(dt, 1e-9)
                frac = s["bytes"] / max(1, s["total"] or 1)
                eta = (dt / frac - dt) / 60 if frac > 0.001 and not s["done"] else 0
                log(f"[extract {k}] {s['bytes'] / 1e9:7.2f}/{(s['total'] or 0) / 1e9:.2f} GB  {mbs:6.1f} MB/s (avg)  "
                    f"patches {s['found']}/{s['need']}  bad {s['bad']}  reconnects {s['reconnects']}  "
                    f"elapsed {dt / 60:.1f} min  ETA<= {eta:.0f} min{'  DONE' if s['done'] else ''}")

    th = threading.Thread(target=printer, daemon=True)
    th.start()
    try:
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(runner, k) for k in ("s1", "s2")]
                for f in futs:
                    f.result()
        else:
            for k in ("s1", "s2"):
                runner(k)
    finally:
        stop.set()
    for k, s in states.items():
        log(f"[extract {k}] finished: written {s['found']}, bad {s['bad']}, still missing {s.get('missing', 0)}, "
            f"bytes read {s['bytes'] / 1e9:.2f} GB, reconnects {s['reconnects']}")
    return states


# ============================================================================= D. CROMA (official, minimal)
@dataclass(frozen=True)
class Arch:
    name: str
    dim: int
    s1_depth: int
    s2_depth: int
    heads: int = 16
    patch: int = 8


ARCHS = {
    "base": Arch("base", 768, 6, 12),   # CROMA-base: s1 encoder depth 6, s2 encoder depth 12, dim 768, 16 heads
    "tiny": Arch("tiny", 64, 2, 4),     # dry-run only (random init)
}


def _torch():
    import torch  # local import keeps `--help` and the data stages free of the torch import cost

    return torch


@functools.lru_cache(maxsize=1)
def build_model_classes():
    """Define the torch modules lazily (so importing this file never imports torch); cached so that every caller
    sees the same class objects (isinstance checks in merge_lora rely on it)."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    def get_2dalibi(num_heads: int, num_patches: int):
        # official: inspired by https://github.com/ofirpress/attention_with_linear_biases
        points = list(itertools.product(range(int(math.sqrt(num_patches))), range(int(math.sqrt(num_patches)))))

        def get_slopes(n):
            def power_of_2(n):
                start = 2 ** (-2 ** -(math.log2(n) - 3))
                ratio = start
                return [start * ratio ** i for i in range(n)]

            if math.log2(n).is_integer():
                return power_of_2(n)
            closest = 2 ** math.floor(math.log2(n))
            return power_of_2(closest) + get_slopes(2 * closest)[0::2][: n - closest]

        slopes = torch.Tensor(get_slopes(num_heads)).unsqueeze(1)
        idxs = []
        for p1 in points:
            for p2 in points:
                dist = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
                idxs.append(dist * slopes * -1)
        return torch.cat(idxs, dim=1).view(1, num_heads, num_patches, num_patches)

    class FFN(nn.Module):
        def __init__(self, dim, mult=4):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, int(dim * mult)), nn.GELU(), nn.Dropout(0.0), nn.Linear(int(dim * mult), dim))
            self.input_norm = nn.LayerNorm(dim)

        def forward(self, x):
            return self.net(self.input_norm(x))

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=8):
            super().__init__()
            assert dim % num_heads == 0
            self.num_heads = num_heads
            self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
            self.to_out = nn.Linear(dim, dim)
            self.input_norm = nn.LayerNorm(dim)

        def forward(self, x, bias):
            x = self.input_norm(x)
            b, n, d = x.shape
            q, k, v = self.to_qkv(x).chunk(3, dim=-1)
            q, k, v = (t.reshape(b, n, self.num_heads, d // self.num_heads).permute(0, 2, 1, 3) for t in (q, k, v))
            # == official softmax(q k^T * dim_head^-0.5 + bias) v  (fused kernel)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
            return self.to_out(out.permute(0, 2, 1, 3).reshape(b, n, d))

    class BaseTransformer(nn.Module):
        def __init__(self, dim, depth, num_heads):
            super().__init__()
            self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, num_heads), FFN(dim)]) for _ in range(depth)])
            self.norm_out = nn.LayerNorm(dim)

        def run_blocks(self, x, bias, start, stop):
            for attn, ffn in list(self.layers)[start:stop]:
                x = attn(x, bias) + x
                x = ffn(x) + x
            return x

        def forward(self, x, relative_position_bias):
            return self.norm_out(self.run_blocks(x, relative_position_bias, 0, len(self.layers)))

    class ViT(nn.Module):
        def __init__(self, dim, depth, in_channels, num_heads=16, patch_size=8):
            super().__init__()
            self.dim, self.depth, self.patch_size = dim, depth, patch_size
            self.linear_input = nn.Linear(patch_size * patch_size * in_channels, dim)
            self.transformer = BaseTransformer(dim, depth, num_heads)

        def tokens(self, imgs):
            b, c, hh, ww = imgs.shape
            p = self.patch_size
            h, w = hh // p, ww // p
            x = imgs.reshape(b, c, h, p, w, p).permute(0, 2, 4, 1, 3, 5).reshape(b, h * w, c * p * p)  # einops 'b c (h i) (w j) -> b (h w) (c i j)'
            return self.linear_input(x)

        def forward(self, imgs, attn_bias, n_frozen: int = 0):
            """``n_frozen`` leading blocks run under no_grad (saves activation memory; identical numbers)."""
            x = self.tokens(imgs) if n_frozen == 0 else None
            if n_frozen > 0:
                with torch.no_grad():
                    x = self.transformer.run_blocks(self.tokens(imgs), attn_bias, 0, n_frozen)
            x = self.transformer.run_blocks(x, attn_bias, n_frozen, self.depth)
            return self.transformer.norm_out(x)

    class LoRALinear(nn.Module):
        """y = W x + (alpha / r) * B A x; W frozen. ``merged()`` returns a plain nn.Linear with W + (alpha/r) B A."""

        def __init__(self, base: nn.Linear, r: int, alpha: float):
            super().__init__()
            self.base, self.r, self.scale = base, r, alpha / r
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            for p in self.base.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            return self.base(x) + (x @ self.lora_A.t().to(x.dtype) @ self.lora_B.t().to(x.dtype)) * self.scale

        def merged(self) -> nn.Linear:
            lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
            with torch.no_grad():
                lin.weight.copy_(self.base.weight + (self.lora_B @ self.lora_A) * self.scale)
                if self.base.bias is not None:
                    lin.bias.copy_(self.base.bias)
            return lin

    class Proj(nn.Module):
        def __init__(self, d_in, hidden=512, d_out=256, dropout=0.1):
            super().__init__()
            self.norm = nn.LayerNorm(d_in)
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))

        def forward(self, x):
            return F.normalize(self.net(self.norm(x)), dim=-1)

    class FTModel(nn.Module):
        """CROMA unimodal encoders (official parameter names) + projection heads + label head + temperature."""

        def __init__(self, arch: Arch, n_classes: int = 19, init_temperature: float = 0.07):
            super().__init__()
            self.arch = arch
            d = arch.dim
            n_tok = (IMG // arch.patch) ** 2
            self.register_buffer("attn_bias", get_2dalibi(arch.heads, n_tok), persistent=False)
            self.s1_encoder = ViT(d, arch.s1_depth, 2, arch.heads, arch.patch)
            self.s2_encoder = ViT(d, arch.s2_depth, 12, arch.heads, arch.patch)
            self.GAP_FFN_s1 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.GAP_FFN_s2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.proj_s1, self.proj_s2 = Proj(d), Proj(d)
            self.label_head = nn.Linear(256, n_classes)
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))
            self.n_frozen = {"s1": 0, "s2": 0}

        def gap(self, s1, s2):
            b1, b2 = self.attn_bias.to(s1.device), self.attn_bias.to(s2.device)
            g1 = self.GAP_FFN_s1(self.s1_encoder(s1, b1, self.n_frozen["s1"]).mean(dim=1))
            g2 = self.GAP_FFN_s2(self.s2_encoder(s2, b2, self.n_frozen["s2"]).mean(dim=1))
            return g1, g2

        def forward(self, s1, s2):
            g1, g2 = self.gap(s1, s2)
            z1, z2 = self.proj_s1(g1), self.proj_s2(g2)
            return {"g1": g1, "g2": g2, "z1": z1, "z2": z2, "l1": self.label_head(z1), "l2": self.label_head(z2)}

        @property
        def logit_scale(self):
            return self.log_scale.exp().clamp(max=100.0)

    return {"FTModel": FTModel, "ViT": ViT, "LoRALinear": LoRALinear, "get_2dalibi": get_2dalibi}


def official_state(model) -> dict[str, dict[str, Any]]:
    """Official CROMA checkpoint layout (as used by ``load_official_state`` in the backend's croma.py)."""
    cpu = lambda sd: {k: v.detach().cpu().clone() for k, v in sd.items()}  # noqa: E731
    return {
        "s1_encoder": cpu(model.s1_encoder.state_dict()), "s1_GAP_FFN": cpu(model.GAP_FFN_s1.state_dict()),
        "s2_encoder": cpu(model.s2_encoder.state_dict()), "s2_GAP_FFN": cpu(model.GAP_FFN_s2.state_dict()),
    }


def load_pretrained(model, weights_path: str | None) -> str:
    """Load CROMA_base.pt (official layout) into the encoders. Returns a provenance string."""
    torch = _torch()
    if weights_path is None:
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download("antofuller/CROMA", "CROMA_base.pt")
    ck = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.s1_encoder.load_state_dict(ck["s1_encoder"])
    model.GAP_FFN_s1.load_state_dict(ck["s1_GAP_FFN"])
    model.s2_encoder.load_state_dict(ck["s2_encoder"])
    model.GAP_FFN_s2.load_state_dict(ck["s2_GAP_FFN"])
    return f"{Path(weights_path).name} sha256={_sha256(Path(weights_path))[:16]}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def configure_trainable(model, unfreeze_blocks: int, lora_r: int, lora_alpha: float) -> dict[str, int]:
    """Freeze everything in the encoders, then either unfreeze the last ``unfreeze_blocks`` blocks of each encoder
    (+ final norm), or add LoRA(r) to every attention/FFN linear. GAP FFNs, heads, temperature always train."""
    torch = _torch()
    cls = build_model_classes()
    nn = torch.nn
    for enc in (model.s1_encoder, model.s2_encoder):
        for p in enc.parameters():
            p.requires_grad_(False)
    if lora_r > 0:
        for enc in (model.s1_encoder, model.s2_encoder):
            for attn, ffn in enc.transformer.layers:
                attn.to_qkv = cls["LoRALinear"](attn.to_qkv, lora_r, lora_alpha)
                attn.to_out = cls["LoRALinear"](attn.to_out, lora_r, lora_alpha)
                ffn.net[0] = cls["LoRALinear"](ffn.net[0], lora_r, lora_alpha)
                ffn.net[3] = cls["LoRALinear"](ffn.net[3], lora_r, lora_alpha)
        model.n_frozen = {"s1": 0, "s2": 0}
    else:
        for key, enc in (("s1", model.s1_encoder), ("s2", model.s2_encoder)):
            k = min(unfreeze_blocks, enc.depth)
            for blk in list(enc.transformer.layers)[enc.depth - k:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in enc.transformer.norm_out.parameters():
                p.requires_grad_(True)
            model.n_frozen[key] = enc.depth - k
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return {"trainable": int(n_train), "total": int(n_all)}


def merge_lora(model) -> None:
    """Replace every LoRALinear by its merged plain nn.Linear (so state-dict keys equal the official ones)."""
    torch = _torch()
    cls = build_model_classes()["LoRALinear"]
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, cls):
                setattr(module, name, child.merged())


# =================================================================================== E. data -> tensors
class BatchDataset:
    """Map-style dataset whose item ``k`` is a whole collated batch (rows sorted for memmap locality)."""

    def __init__(self, root: Path, n: int, batches: list[np.ndarray], meta: dict[str, np.ndarray]) -> None:
        self.root, self.n, self.batches, self.meta = Path(root), n, batches, meta
        self._arr: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, k: int):
        torch = _torch()
        if self._arr is None:
            self._arr = {nme: np.load(self.root / f"{nme}.npy", mmap_mode="r") for nme in ShardStore.ARRAYS}
        idx = np.sort(self.batches[k])
        out = {"s1": torch.from_numpy(np.ascontiguousarray(self._arr["s1"][idx]))}
        for g in S2_GROUPS:
            out[g] = torch.from_numpy(np.ascontiguousarray(self._arr[g][idx]).view(np.int16))  # reinterpret; undone on GPU
        out["tile"] = torch.from_numpy(self.meta["tile"][idx])
        out["i"] = torch.from_numpy(self.meta["i"][idx])
        out["j"] = torch.from_numpy(self.meta["j"][idx])
        out["y"] = torch.from_numpy(self.meta["y"][idx].astype(np.float32))
        return out


def make_loader(ds: BatchDataset, workers: int, pin: bool):
    torch = _torch()
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, pin_memory=pin,
                                       prefetch_factor=2 if workers > 0 else None)


# Same physical clipping the backend applies to S1 before caching (app/preprocessing/sentinel1.py CLIP_RANGE_DB):
# the fine-tuned encoder must see at inference exactly what it saw in training. NaN/inf -> lower bound.
S1_CLIP_DB = {"VV": (-25.0, 0.0), "VH": (-32.5, 0.0)}


def clip_s1(x):
    """(B,2,H,W) float S1 (VV, VH) in dB -> NaN/inf mapped to the lower bound, clipped to the backend ranges."""
    torch = _torch()
    chans = []
    for c, pol in enumerate(S1_BANDS):
        lo, hi = S1_CLIP_DB[pol]
        chans.append(torch.nan_to_num(x[:, c].float(), nan=lo, posinf=hi, neginf=lo).clamp_(lo, hi))
    return torch.stack(chans, dim=1)


def to_croma_inputs(batch: dict, stats: dict[str, dict[str, np.ndarray]], device, aug: bool, gen=None):
    """uint16/float16 native-resolution shards -> normalised (B,2,120,120) S1 and (B,12,120,120) S2 on ``device``.

    S2: 20 m / 60 m bands bilinearly upsampled (half-pixel centres) to 120x120, channels reordered to the
    CROMA order B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12. Normalisation = CROMA README convention:
    clip((x - (mean-2std)) / (4 std), 0, 1) with fixed per-channel statistics. ``aug``: one random dihedral
    transform per batch applied identically to both modalities (keeps the pair co-registered)."""
    torch = _torch()
    F = torch.nn.functional
    parts = []
    for g, (_, size) in S2_GROUPS.items():
        x = (batch[g].to(device, non_blocking=True).to(torch.int32) & 0xFFFF).float()
        if size != IMG:
            x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
        parts.append(x)
    s2 = torch.cat(parts, dim=1)[:, S2_TO_CROMA_PERM]
    s1 = clip_s1(batch["s1"].to(device, non_blocking=True))

    def norm(x, st):
        lo = torch.as_tensor(st["mean"] - 2 * st["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        hi = torch.as_tensor(st["mean"] + 2 * st["std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
        return ((x - lo) / (hi - lo)).clamp_(0.0, 1.0)

    s1, s2 = norm(s1, stats["s1"]), norm(s2, stats["s2"])
    if aug:
        r = np.random.default_rng() if gen is None else gen
        k = int(r.integers(0, 4))
        flip = bool(r.integers(0, 2))
        if k:
            s1, s2 = torch.rot90(s1, k, (2, 3)), torch.rot90(s2, k, (2, 3))
        if flip:
            s1, s2 = torch.flip(s1, (3,)), torch.flip(s2, (3,))
    return s1.contiguous(), s2.contiguous()


def compute_norm_stats(root: Path, n: int, rows: np.ndarray, device, max_rows: int = 2000, seed: int = 0,
                       px_per_patch: int = 512) -> dict[str, Any]:
    """Per-channel mean/std (exact, float64 sums over upsampled 120x120 images) and p2/p98 (pixel subsample) over
    up to ``max_rows`` TRAIN rows. Same JSON schema as the backend's ``norm_stats.json``."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.permutation(rows)[:max_rows])
    ds = BatchDataset(root, n, [pick[s: s + 64] for s in range(0, len(pick), 64)],
                      {"tile": np.zeros(n, np.int32), "i": np.zeros(n, np.int32), "j": np.zeros(n, np.int32), "y": np.zeros((n, 19), np.uint8)})
    F = torch.nn.functional
    acc: dict[str, dict[str, Any]] = {m: {"s": None, "ss": None, "n": 0, "samples": []} for m in ("s1", "s2")}
    for k in range(len(ds)):
        b = ds[k]
        parts = []
        for g, (_, size) in S2_GROUPS.items():
            x = (b[g].to(torch.int32) & 0xFFFF).float()
            if size != IMG:
                x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
            parts.append(x)
        raw = {"s2": torch.cat(parts, dim=1)[:, S2_TO_CROMA_PERM], "s1": clip_s1(b["s1"])}
        for m, x in raw.items():
            xd = x.double().permute(1, 0, 2, 3).reshape(x.shape[1], -1)
            a = acc[m]
            a["s"] = xd.sum(1) if a["s"] is None else a["s"] + xd.sum(1)
            a["ss"] = (xd ** 2).sum(1) if a["ss"] is None else a["ss"] + (xd ** 2).sum(1)
            a["n"] += xd.shape[1]
            idx = torch.as_tensor(rng.integers(0, xd.shape[1], size=min(px_per_patch * x.shape[0], xd.shape[1])))
            a["samples"].append(xd[:, idx].float().numpy())
    out: dict[str, Any] = {"modalities": {}, "source": "reBEN train subset", "n_rows": int(len(pick))}
    for m, bands in (("s1", S1_BANDS), ("s2", CROMA_S2_BANDS)):
        a = acc[m]
        mean = (a["s"] / a["n"]).numpy()
        std = np.sqrt(np.maximum((a["ss"] / a["n"]).numpy() - mean ** 2, 0.0))
        pool = np.concatenate(a["samples"], axis=1)
        p2, p98 = np.percentile(pool, [2, 98], axis=1)
        out["modalities"][m] = {"bands": list(bands), "mean": mean.tolist(), "std": std.tolist(), "p2": p2.tolist(),
                                "p98": p98.tolist(), "n_patches": int(len(pick)), "n_pixels_sampled": int(pool.shape[1])}
    return out


def stats_arrays(stats_json: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    return {m: {"mean": np.asarray(v["mean"], dtype=np.float64), "std": np.maximum(np.asarray(v["std"], dtype=np.float64), 1e-6)}
            for m, v in stats_json["modalities"].items()}


# ================================================================================== F. losses & metrics
def same_location_mask(tile, i, j):
    """(B,B) bool: True where two patches are the same footprint (any date) or edge-adjacent (<= 1.2 km) in the same tile
    -> not negatives for InfoNCE. Uses the reBEN grid (1200 m patches), no lat/lon needed."""
    same_tile = tile[:, None] == tile[None, :]
    manhattan = (i[:, None] - i[None, :]).abs() + (j[:, None] - j[None, :]).abs()
    return same_tile & (manhattan <= 1)


def info_nce(z1, z2, logit_scale, false_neg=None):
    """Symmetric InfoNCE over matched rows; off-diagonal ``false_neg`` entries are removed from the denominators."""
    torch = _torch()
    F = torch.nn.functional
    logits = logit_scale * z1 @ z2.t()
    if false_neg is not None:
        eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(false_neg & ~eye, -1e4)
    tgt = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def pair_recall(a, b, ks: Sequence[int] = (1, 10), chunk: int = 2048) -> dict[str, float]:
    """Exact-pair recall of row i of ``a`` retrieving row i of ``b`` (cosine on L2-normalised rows)."""
    torch = _torch()
    a, b = torch.nn.functional.normalize(a.float(), dim=-1), torch.nn.functional.normalize(b.float(), dim=-1)
    ranks = []
    for s in range(0, a.shape[0], chunk):
        sim = a[s: s + chunk] @ b.t()
        diag = sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])]
        ranks.append((sim > diag[:, None]).sum(1) + 1)
    r = torch.cat(ranks).float()
    out = {f"recall@{k}": float((r <= k).float().mean()) for k in ks}
    out["mrr"] = float((1.0 / r).mean())
    return out


# ================================================================================== G. train / eval
def atomic_save(obj: Any, path: Path) -> None:
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def trainable_state(model) -> dict[str, Any]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def make_batches(rows: np.ndarray, batch_size: int, seed: int, epoch: int, drop_last: bool) -> list[np.ndarray]:
    perm = np.random.default_rng(seed * 1000 + epoch).permutation(rows)
    out = [perm[s: s + batch_size] for s in range(0, len(perm), batch_size)]
    return [b for b in out if len(b) == batch_size] if drop_last else out


@dataclass
class Ctx:
    args: argparse.Namespace
    device: Any
    model: Any
    stats: dict[str, dict[str, np.ndarray]]
    store_dir: Path
    n: int
    meta: dict[str, np.ndarray]
    train_rows: np.ndarray
    val_rows: np.ndarray
    work: Path
    use_amp: bool


def evaluate(ctx: Ctx, with_heads: bool) -> dict[str, float]:
    """Val pass: exact-pair recall of the raw 768-d CROMA GAP embeddings (what the exported encoder gives; the
    backend trains its own heads on these) and of the 256-d projection heads; val loss; label micro-F1."""
    torch = _torch()
    m, a = ctx.model, ctx.args
    m.eval()
    ds = BatchDataset(ctx.store_dir, ctx.n, [ctx.val_rows[s: s + a.batch_size] for s in range(0, len(ctx.val_rows), a.batch_size)], ctx.meta)
    dl = make_loader(ds, a.workers, ctx.device.type == "cuda")
    g1, g2, z1, z2, tp, fp, fn = [], [], [], [], 0.0, 0.0, 0.0
    loss_sum, n_b = 0.0, 0
    with torch.no_grad():
        for b in dl:
            s1, s2 = to_croma_inputs(b, ctx.stats, ctx.device, aug=False)
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=ctx.use_amp):
                o = m(s1, s2)
            g1.append(o["g1"].float().cpu()); g2.append(o["g2"].float().cpu())
            z1.append(o["z1"].float().cpu()); z2.append(o["z2"].float().cpu())
            if with_heads and o["z1"].shape[0] > 1:
                dev = ctx.device
                mask = same_location_mask(b["tile"].to(dev), b["i"].to(dev), b["j"].to(dev))
                y = b["y"].to(dev)
                nce = info_nce(o["z1"].float(), o["z2"].float(), m.logit_scale.float(), mask)
                bce = 0.5 * (torch.nn.functional.binary_cross_entropy_with_logits(o["l1"].float(), y)
                             + torch.nn.functional.binary_cross_entropy_with_logits(o["l2"].float(), y))
                loss_sum += float(nce + a.bce_weight * bce)
                n_b += 1
                pred = (torch.sigmoid(o["l2"].float()) > 0.5).float()
                tp += float((pred * y).sum()); fp += float((pred * (1 - y)).sum()); fn += float(((1 - pred) * y).sum())
    G1, G2 = torch.cat(g1), torch.cat(g2)
    r12, r21 = pair_recall(G1, G2), pair_recall(G2, G1)
    res = {
        "gap_s1_to_s2_recall@1": r12["recall@1"], "gap_s1_to_s2_recall@10": r12["recall@10"], "gap_s1_to_s2_mrr": r12["mrr"],
        "gap_s2_to_s1_recall@1": r21["recall@1"], "gap_s2_to_s1_recall@10": r21["recall@10"], "gap_s2_to_s1_mrr": r21["mrr"],
        "gap_mean_recall@10": 0.5 * (r12["recall@10"] + r21["recall@10"]),
        "gap_mean_recall@1": 0.5 * (r12["recall@1"] + r21["recall@1"]),
        "n_val": int(G1.shape[0]),
    }
    if with_heads:
        Z1, Z2 = torch.cat(z1), torch.cat(z2)
        h12, h21 = pair_recall(Z1, Z2), pair_recall(Z2, Z1)
        res.update({
            "head_mean_recall@10": 0.5 * (h12["recall@10"] + h21["recall@10"]),
            "head_mean_recall@1": 0.5 * (h12["recall@1"] + h21["recall@1"]),
            "val_loss": loss_sum / max(1, n_b),
            "val_label_micro_f1": 2 * tp / max(1.0, 2 * tp + fp + fn),
        })
    m.train()
    return res


def write_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def fmt_hms(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def train(ctx: Ctx) -> dict[str, Any]:
    torch = _torch()
    a, m, dev = ctx.args, ctx.model, ctx.device
    work = ctx.work
    ckpt_dir = work / "ckpt"
    metrics_path = work / "metrics.jsonl"
    gen_cfg = {"arch": a.arch, "unfreeze_blocks": a.unfreeze_blocks, "lora_r": a.lora_r, "batch_size": a.batch_size,
               "epochs": a.epochs, "lr": a.lr, "head_lr": a.head_lr, "seed": a.seed, "selection_sha": a.selection_sha}

    bb, hd, nowd_bb, nowd_hd = [], [], [], []
    for n_, p in m.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n_.startswith(("proj_", "label_head", "log_scale", "GAP_FFN"))
        no_decay = p.ndim < 2 or n_ == "log_scale"
        (nowd_hd if is_head and no_decay else hd if is_head else nowd_bb if no_decay else bb).append(p)
    groups = [
        {"params": bb, "lr": a.lr, "weight_decay": a.weight_decay, "base_lr": a.lr},
        {"params": nowd_bb, "lr": a.lr, "weight_decay": 0.0, "base_lr": a.lr},
        {"params": hd, "lr": a.head_lr, "weight_decay": 0.01, "base_lr": a.head_lr},
        {"params": nowd_hd, "lr": a.head_lr, "weight_decay": 0.0, "base_lr": a.head_lr},
    ]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.use_amp)

    steps_per_epoch = len(make_batches(ctx.train_rows, a.batch_size, a.seed, 0, True))
    if steps_per_epoch == 0:
        raise ValueError(f"no full batch: {len(ctx.train_rows)} train rows < batch size {a.batch_size}")
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, min(a.warmup_steps, total_steps // 10))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    state = {"epoch": 0, "batch": 0, "step": 0, "best": -1.0, "best_epoch": -1, "elapsed": 0.0}
    last_path, best_path = ckpt_dir / "ckpt_last.pt", ckpt_dir / "ckpt_best.pt"
    resumed = False
    if a.resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["cfg"] != gen_cfg:
            diff = {k: (ck["cfg"].get(k), gen_cfg.get(k)) for k in gen_cfg if ck["cfg"].get(k) != gen_cfg.get(k)}
            raise SystemExit(f"--resume: checkpoint config differs from the current run: {diff}")
        named = dict(m.named_parameters())
        for k, v in ck["model"].items():
            named[k].data.copy_(v)
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state.update(ck["state"])
        resumed = True
        log(f"resumed from {last_path}: epoch {state['epoch']}, batch {state['batch']}, step {state['step']}, "
            f"best {state['best']:.4f} (epoch {state['best_epoch']})")
    elif a.resume:
        log("--resume given but no checkpoint found; starting fresh")
    if not resumed:
        metrics_path.write_text("", encoding="utf-8")

    def save_ckpt(epoch: int, batch: int) -> None:
        state.update(epoch=epoch, batch=batch)
        atomic_save({"cfg": gen_cfg, "model": trainable_state(m), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                     "state": dict(state)}, last_path)

    if not resumed:
        base = evaluate(ctx, with_heads=False)
        write_jsonl(metrics_path, {"type": "val", "epoch": 0, "note": "pretrained encoders before fine-tuning (heads untrained: not reported)", **base})
        log(f"epoch 0 (pretrained, before fine-tuning) val GAP recall@10 mean {base['gap_mean_recall@10']:.4f}  recall@1 {base['gap_mean_recall@1']:.4f}  (n_val {base['n_val']})")
        state["baseline"] = base

    t_run = time.time() - state["elapsed"]
    m.train()
    est_printed = False
    gen = np.random.default_rng(a.seed + 7)
    stopped_for_time = False
    for epoch in range(state["epoch"], a.epochs):
        batches = make_batches(ctx.train_rows, a.batch_size, a.seed, epoch, True)
        start_b = state["batch"] if epoch == state["epoch"] else 0
        ds = BatchDataset(ctx.store_dir, ctx.n, batches[start_b:], ctx.meta)
        dl = make_loader(ds, a.workers, dev.type == "cuda")
        sums = {"loss": 0.0, "nce": 0.0, "bce": 0.0}
        cnt, t_log, seen = 0, time.time(), 0
        for off, b in enumerate(dl):
            bi = start_b + off
            step = state["step"]
            mult = lr_mult(step)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
            s1, s2 = to_croma_inputs(b, ctx.stats, dev, aug=a.augment, gen=gen)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=ctx.use_amp):
                o = m(s1, s2)
            z1, z2 = o["z1"].float(), o["z2"].float()
            y = b["y"].to(dev)
            mask = same_location_mask(b["tile"].to(dev), b["i"].to(dev), b["j"].to(dev))
            nce = info_nce(z1, z2, m.logit_scale.float(), mask)
            F = torch.nn.functional
            bce = 0.5 * (F.binary_cross_entropy_with_logits(o["l1"].float(), y) + F.binary_cross_entropy_with_logits(o["l2"].float(), y))
            loss = nce + a.bce_weight * bce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], a.grad_clip)
            scaler.step(opt)
            scaler.update()
            state["step"] = step + 1
            for k, v in (("loss", loss), ("nce", nce), ("bce", bce)):
                sums[k] += float(v.detach())
            cnt += 1
            seen += s1.shape[0]
            if not est_printed and cnt == min(10, len(batches) - start_b):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                sps = seen / max(1e-9, time.time() - t_log)
                est = (total_steps - state["step"]) * a.batch_size / max(sps, 1e-9)
                log(f"throughput over first {cnt} steps: {sps:.1f} samples/s  -> remaining training estimate ~{fmt_hms(est)} "
                    f"({total_steps} steps x batch {a.batch_size}; excludes eval/ckpt overhead)")
                est_printed = True
            if state["step"] % a.log_steps == 0:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t_log
                row = {"type": "train", "epoch": epoch + 1, "step": state["step"], "batch": bi + 1, "loss": sums["loss"] / cnt,
                       "nce": sums["nce"] / cnt, "bce": sums["bce"] / cnt, "lr_backbone": opt.param_groups[0]["lr"],
                       "temperature": float(1.0 / m.logit_scale.item()), "samples_per_s": seen / max(dt, 1e-9),
                       "elapsed_s": time.time() - t_run}
                write_jsonl(metrics_path, row)
                log(f"ep {epoch + 1}/{a.epochs} step {state['step']}/{total_steps} loss {row['loss']:.4f} "
                    f"(nce {row['nce']:.4f} bce {row['bce']:.4f}) T {row['temperature']:.3f} {row['samples_per_s']:.0f} samples/s")
                sums = {k: 0.0 for k in sums}; cnt, seen, t_log = 0, 0, time.time()
            if a.ckpt_every_steps and state["step"] % a.ckpt_every_steps == 0 and bi + 1 < len(batches):
                state["elapsed"] = time.time() - t_run
                save_ckpt(epoch, bi + 1)
            if a.time_budget_hours and (time.time() - PROCESS_T0) > a.time_budget_hours * 3600:
                state["elapsed"] = time.time() - t_run
                save_ckpt(epoch, bi + 1)
                log(f"time budget {a.time_budget_hours} h reached: checkpoint saved at epoch {epoch + 1} batch {bi + 1}; "
                    "re-run with --resume to continue")
                stopped_for_time = True
                break
            if a.max_steps and state["step"] >= a.max_steps:
                break
        if stopped_for_time:
            break
        if cnt:  # flush partial logging window at epoch end
            write_jsonl(metrics_path, {"type": "train", "epoch": epoch + 1, "step": state["step"], "loss": sums["loss"] / cnt,
                                       "nce": sums["nce"] / cnt, "bce": sums["bce"] / cnt, "partial_window": True})
        ev = evaluate(ctx, with_heads=True)
        state["elapsed"] = time.time() - t_run
        write_jsonl(metrics_path, {"type": "val", "epoch": epoch + 1, "step": state["step"], **ev, "elapsed_s": state["elapsed"]})
        log(f"== epoch {epoch + 1}/{a.epochs} val GAP recall@10 {ev['gap_mean_recall@10']:.4f} (@1 {ev['gap_mean_recall@1']:.4f})  "
            f"heads recall@10 {ev['head_mean_recall@10']:.4f}  val loss {ev['val_loss']:.4f}  label F1 {ev['val_label_micro_f1']:.4f}  "
            f"elapsed {fmt_hms(state['elapsed'])}")
        # Select by the heads' exact-pair recall: raw GAP embeddings are not cross-modally aligned (stay at chance),
        # so selecting on gap_mean_recall@10 picks epochs by noise (observed on the first Kaggle run: epoch 1 of 8).
        if ev["head_mean_recall@10"] > state["best"]:
            state.update(best=ev["head_mean_recall@10"], best_epoch=epoch + 1)
            atomic_save({"cfg": gen_cfg, "model": trainable_state(m), "epoch": epoch + 1, "val": ev}, best_path)
        state["batch"] = 0
        save_ckpt(epoch + 1, 0)
        if a.max_steps and state["step"] >= a.max_steps:
            break
    return {"state": dict(state), "stopped_for_time": stopped_for_time, "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch, "resumed": resumed, "best_path": best_path, "last_path": last_path}


def export(ctx: Ctx, result: Mapping[str, Any], extra_meta: dict[str, Any]) -> Path | None:
    """Load the best epoch's trainable weights, merge LoRA, write the official-layout checkpoint + sidecar JSON."""
    torch = _torch()
    best = Path(result["best_path"])
    if not best.is_file():
        log("export: no best checkpoint yet (training did not finish an epoch)")
        return None
    ck = torch.load(best, map_location="cpu", weights_only=False)
    named = dict(ctx.model.named_parameters())
    for k, v in ck["model"].items():
        named[k].data.copy_(v)
    merge_lora(ctx.model)
    name = ctx.args.export_name or ("croma_base_reben_ft.pt" if ctx.args.arch == "base" else f"croma_{ctx.args.arch}_reben_ft.pt")
    out = ctx.work / name
    atomic_save(official_state(ctx.model), out)
    size = out.stat().st_size
    meta = {
        "file": name, "bytes": size, "sha256": _sha256(out), "best_epoch": ck["epoch"], "best_val": ck["val"],
        "arch": ctx.args.arch, "norm_stats": {"modalities": {m: {"bands": list(b), "mean": ctx.stats[m]["mean"].tolist(), "std": ctx.stats[m]["std"].tolist()}
                                                          for m, b in (("s1", S1_BANDS), ("s2", CROMA_S2_BANDS))}},
        "preprocessing": "S1 (VV,VH) dB; S2 12 bands (CROMA order) raw uint16 reflectance*10000, 20m/60m bilinear-upsampled to 120; "
                         "x_norm = clip((x-(mean-2*std))/(4*std),0,1) using norm_stats above (NOT the BEN-GE-8K stats)",
        "torch_version": torch.__version__, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: v for k, v in vars(ctx.args).items() if isinstance(v, (int, float, str, bool, type(None)))},
        **extra_meta,
    }
    (ctx.work / (name + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"exported {out} ({size / 1e6:.0f} MB){'  WARNING: >= 1 GB' if size >= 1e9 else ''}")
    return out


# =========================================================================== H. synthetic data (dry-run)
def make_synthetic_reben(root: Path, n_train: int = 40, n_val: int = 16, n_test: int = 8, seed: int = 0) -> dict[str, Any]:
    """Write a tiny reBEN-like dataset: BigEarthNet-S1/S2.tar.zst (same member layout), metadata.parquet (same columns),
    and an exclusion JSON that excludes a few train patches. S1/S2 of a patch share a latent field + labels so the
    contrastive loss has real signal to learn. Returns info incl. excluded ids and one deliberately broken patch."""
    import pandas as pd
    import tifffile
    import zstandard

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    n = n_train + n_val + n_test
    tiles = ["33UUP", "34TCR"]
    rows = []
    for k in range(n):
        tile = tiles[k % 2]
        i, j = k, int(rng.integers(0, 90))  # same-tile patches are >= 2 grid cells apart (no accidental adjacency)
        date = "20170613T101031" if tile == "33UUP" else "20180525T94029"
        scene2 = f"S2A_MSIL2A_{date}_N9999_R022_T{tile}"
        pid = f"{scene2}_{i}_{j}"
        labels = sorted(rng.choice(len(CLASS_NAMES), size=int(rng.integers(1, 4)), replace=False).tolist())
        split = "train" if k < n_train else "validation" if k < n_train + n_val else "test"
        rows.append({"patch_id": pid, "labels": [CLASS_NAMES[c] for c in labels], "split": split, "country": "Austria",
                     "s1_name": f"S1A_IW_GRDH_1SDV_20170612T165809_{tile}_{i}_{j}", "s2v1_name": f"S2A_MSIL2A_{date}_{i}_{j}",
                     "contains_seasonal_snow": False, "contains_cloud_or_shadow": False, "_scene2": scene2, "_labels_idx": labels})
    meta = pd.DataFrame(rows)
    broken = meta.loc[n_train - 1, "patch_id"]            # last train patch: S1 files missing from the tar
    excluded = meta.loc[[0, 1, 2], "patch_id"].tolist()   # leakage guard test: first three train patches

    def field(lab: list[int], size: int, salt: int) -> np.ndarray:
        r = np.random.default_rng(1000 * salt + sum(7 ** (c % 5) * (c + 1) for c in lab))
        low = r.normal(size=(8, 8)).astype(np.float32)
        return np.kron(low, np.ones((size // 8 + 1, size // 8 + 1), np.float32))[:size, :size]

    def tif(arr: np.ndarray) -> bytes:
        bio = io.BytesIO()
        tifffile.imwrite(bio, arr)
        return bio.getvalue()

    def write_tar(path: Path, members: Iterable[tuple[str, bytes]]) -> None:
        with open(path, "wb") as fh, zstandard.ZstdCompressor(level=3).stream_writer(fh) as zw:
            with tarfile.open(fileobj=zw, mode="w|") as tf:
                for name, data in members:
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))

    def s2_members():
        for r in rows:
            for b in CROMA_S2_BANDS:
                size = _band_shape(b)
                f = field(r["_labels_idx"], 120, 1)
                f = f[:: 120 // size, :: 120 // size][:size, :size] if size < 120 else f
                noise = np.random.default_rng(zlib.crc32(f"{r['patch_id']}{b}".encode())).normal(size=(size, size)) * 80
                arr = np.clip(1200 + 700 * f * (1 + 0.1 * CROMA_S2_BANDS.index(b)) + noise, 0, 10000).astype(np.uint16)
                yield f"BigEarthNet-S2/{r['_scene2']}/{r['patch_id']}/{r['patch_id']}_{b}.tif", tif(arr)

    def s1_members():
        for r in rows:
            if r["patch_id"] == broken:
                continue
            scene1 = r["s1_name"].rsplit("_", 3)[0]
            for b in S1_BANDS:
                f = field(r["_labels_idx"], 120, 1)
                noise = np.random.default_rng(zlib.crc32(f"{r['s1_name']}{b}".encode())).normal(size=(120, 120)) * 1.0
                arr = (-18 + 3 * f * (1.0 if b == "VV" else 0.7) + noise).astype(np.float32)
                yield f"BigEarthNet-S1/{scene1}/{r['s1_name']}/{r['s1_name']}_{b}.tif", tif(arr)

    write_tar(root / FILES["s2"], s2_members())
    write_tar(root / FILES["s1"], s1_members())
    out = meta.drop(columns=["_scene2", "_labels_idx"])
    out.to_parquet(root / FILES["meta"], index=False)
    (root / "exclusion.json").write_text(json.dumps({"version": 1, "exclude_patch_ids": sorted(excluded), "stats": {"synthetic": True}}), encoding="utf-8")
    return {"root": str(root), "n": n, "excluded": excluded, "broken_patch": broken, "n_train": n_train, "n_val": n_val}


# =========================================================================================== I. main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="synthetic tiny tar.zst + tiny random-init model on CPU; no network")
    ap.add_argument("--subset-train", type=int, default=120_000, help="train pairs to extract (reBEN train split)")
    ap.add_argument("--subset-val", type=int, default=10_000, help="val pairs to extract (reBEN validation split)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--unfreeze-blocks", type=int, default=4, help="last N transformer blocks per encoder trainable (ignored if --lora-r > 0)")
    ap.add_argument("--lora-r", type=int, default=0, help="LoRA rank on every attention/FFN linear (0 = block unfreezing instead)")
    ap.add_argument("--lora-alpha", type=float, default=None, help="default 2*r")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--resume", action="store_true", help="continue from <work-dir>/ckpt/ckpt_last.pt if present")
    ap.add_argument("--resume-from", default=None, help="directory of a previous run's OUTPUT (e.g. /kaggle/input/<kernel>/): copies ckpt/, "
                    "norm_stats_reben.json and metrics.jsonl into --work-dir first, then behaves like --resume")
    ap.add_argument("--arch", choices=sorted(ARCHS), default=None, help="default base (tiny in --dry-run)")
    ap.add_argument("--croma-weights", default=None, help="local CROMA_base.pt (default: download from Hugging Face)")
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder lr")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--bce-weight", type=float, default=0.5)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=None, help="dataloader workers (default 3; 0 in dry-run)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exclusion", default=None, help="benge_exclusion.json (default: first /kaggle/input/*/benge_exclusion.json)")
    ap.add_argument("--allow-no-exclusion", action="store_true", help="UNSAFE: train without the BEN-GE-8K leakage guard")
    ap.add_argument("--source-dir", default=None, help="directory holding the 3 reBEN files instead of Zenodo (tests / local mirror)")
    ap.add_argument("--work-dir", default=None, help="outputs/checkpoints (default /kaggle/working or ./work)")
    ap.add_argument("--scratch-dir", default=None, help="shards (default /kaggle/temp, else /tmp)")
    ap.add_argument("--stages", default="prepare,extract,train,export")
    ap.add_argument("--norm-stats", default=None, help="use these stats (backend norm_stats.json schema) instead of computing from reBEN")
    ap.add_argument("--no-auto-shrink", action="store_true", help="fail instead of shrinking --subset-train when scratch is too small")
    ap.add_argument("--max-restarts", type=int, default=3, help="restarts of an archive pass after a hard stream error")
    ap.add_argument("--serial-extract", action="store_true", help="read the S1 and S2 archives one after the other")
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between extraction progress lines")
    ap.add_argument("--log-steps", type=int, default=50)
    ap.add_argument("--ckpt-every-steps", type=int, default=1500, help="mid-epoch checkpoint interval (0 = epoch end only)")
    ap.add_argument("--time-budget-hours", type=float, default=0.0, help="stop cleanly (with checkpoint) after this many hours of training")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimiser steps")
    ap.add_argument("--export-name", default=None)
    return ap


def resolve_paths(a: argparse.Namespace) -> tuple[Path, Path]:
    on_kaggle = Path("/kaggle/working").is_dir()
    if a.dry_run:
        base = Path(a.work_dir).parent if a.work_dir else Path("_dryrun")
        work = Path(a.work_dir) if a.work_dir else base / "work"
        scratch = Path(a.scratch_dir) if a.scratch_dir else base / "scratch"
    else:
        work = Path(a.work_dir) if a.work_dir else Path("/kaggle/working" if on_kaggle else "work")
        default_scratch = "/kaggle/temp" if Path("/kaggle/temp").is_dir() else "/tmp"
        scratch = Path(a.scratch_dir) if a.scratch_dir else Path(default_scratch) / "reben_shards"
    return work, scratch


def find_exclusion(a: argparse.Namespace, synthetic_default: Path | None) -> Path | None:
    if a.exclusion:
        return Path(a.exclusion)
    if synthetic_default is not None:
        return synthetic_default
    inp = Path("/kaggle/input")
    if inp.is_dir():
        # Kaggle's mount depth varies (/kaggle/input/<slug>/ or /kaggle/input/datasets/<owner>/<slug>/), so search recursively.
        for cand in sorted(inp.rglob("benge_exclusion.json")):
            return cand
        print("exclusion not found; /kaggle/input contains:", [str(p) for p in sorted(inp.rglob("*"))[:50]], file=sys.stderr)
    return None


def shrink_for_disk(a: argparse.Namespace, scratch: Path) -> None:
    free = shutil.disk_usage(scratch if scratch.exists() else scratch.parent if scratch.parent.exists() else Path(".")).free
    need = (a.subset_train + a.subset_val) * BYTES_PER_PAIR
    log(f"scratch: need ~{need / 1e9:.1f} GB for {a.subset_train}+{a.subset_val} pairs ({BYTES_PER_PAIR / 1e3:.0f} kB/pair), free {free / 1e9:.1f} GB")
    budget = free - 2e9
    if need <= budget:
        return
    if a.no_auto_shrink:
        raise SystemExit("not enough scratch space; lower --subset-train or free space")
    new_train = max(1000, int((budget - a.subset_val * BYTES_PER_PAIR) / BYTES_PER_PAIR))
    log(f"WARNING: shrinking --subset-train {a.subset_train} -> {new_train} to fit scratch")
    a.subset_train = new_train


def run(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Entry point (also used by the tests). Returns a result dict with paths and metrics."""
    a = build_parser().parse_args(argv)
    stages = set(a.stages.split(","))
    t0 = time.time()
    ensure_deps()
    import pandas as pd

    work, scratch = resolve_paths(a)
    work.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"work": str(work), "scratch": str(scratch)}

    synth_info = None
    source_dir = Path(a.source_dir) if a.source_dir else None
    if a.dry_run:
        a.arch = a.arch or "tiny"
        a.workers = 0 if a.workers is None else a.workers
        if "--subset-train" not in " ".join(argv or sys.argv) and a.subset_train == 120_000:
            a.subset_train, a.subset_val = 32, 16
        if "--batch-size" not in " ".join(argv or sys.argv):
            a.batch_size = 8
        if "--epochs" not in " ".join(argv or sys.argv):
            a.epochs = 1
        a.log_steps = min(a.log_steps, 2)
        a.ckpt_every_steps = a.ckpt_every_steps if "--ckpt-every-steps" in " ".join(argv or sys.argv) else 2
        a.amp = False
        if source_dir is None:
            source_dir = scratch.parent / "synthetic_reben"
            if not (source_dir / FILES["meta"]).is_file():
                log(f"dry-run: writing synthetic reBEN-like data to {source_dir}")
                synth_info = make_synthetic_reben(source_dir, n_train=a.subset_train + 8, n_val=a.subset_val + 4)
            else:
                synth_info = {"root": str(source_dir)}
            result["synthetic"] = synth_info
    a.arch = a.arch or "base"
    a.workers = 3 if a.workers is None else a.workers
    if a.lora_alpha is None:
        a.lora_alpha = 2.0 * a.lora_r
    result["args"] = {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, type(None)))}

    def src(kind: str) -> str:
        return str(source_dir / FILES[kind]) if source_dir is not None else f"{ZENODO_BASE}/{FILES[kind]}?download=1"

    # ---- prepare
    sel_path = scratch / "selection.parquet"
    shard_dir = scratch / "shards"
    excl_path = find_exclusion(a, (source_dir / "exclusion.json") if a.dry_run and source_dir else None)
    if "prepare" in stages or not sel_path.is_file():
        if excl_path is None and not a.allow_no_exclusion:
            raise SystemExit("no BEN-GE-8K exclusion list found: run benge_exclusion.py, upload benge_exclusion.json as a Kaggle "
                             "dataset and attach it (or pass --exclusion). Use --allow-no-exclusion only for experiments that "
                             "will NOT be evaluated on BEN-GE-8K.")
        exclude_ids, excl_sha = load_exclusion(excl_path)
        log(f"exclusion list: {excl_path} ({len(exclude_ids)} reBEN patch ids)" if excl_path else "WARNING: running WITHOUT leakage exclusion")
        if source_dir is not None:
            meta_file = source_dir / FILES["meta"]
        else:
            meta_file = download_file(src("meta"), scratch / FILES["meta"], META_MD5)
        meta = pd.read_parquet(meta_file)
        shrink_for_disk(a, scratch)
        sel, sstats = select_patches(meta, exclude_ids, a.subset_train, a.subset_val, a.seed)
        assert not (set(sel["patch_id"]) & exclude_ids), "leakage guard violated"
        sel.to_parquet(sel_path, index=False)
        sstats.update(exclusion_file=str(excl_path) if excl_path else None, exclusion_sha256=excl_sha, n_exclusion_ids=len(exclude_ids),
                      selection_sha256=selection_sha(sel))
        (scratch / "selection_stats.json").write_text(json.dumps(sstats, indent=2), encoding="utf-8")
        shutil.copy(scratch / "selection_stats.json", work / "selection_stats.json")
        log(f"selection: {sstats}")
        result["selection_stats"] = sstats
    sel = pd.read_parquet(sel_path)
    sstats = json.loads((scratch / "selection_stats.json").read_text(encoding="utf-8"))
    a.selection_sha = selection_sha(sel)
    n = len(sel)

    # ---- extract
    if "extract" in stages:
        store = ShardStore(shard_dir, n)
        todo = int((~store.ok["s1"]).sum() + (~store.ok["s2"]).sum())
        log(f"extract: {n} selected patches, {todo} (patch, modality) items still to fetch")
        states = extract_all({"s1": src("s1"), "s2": src("s2")}, store, sel, a.max_restarts, a.log_every, parallel=not a.serial_extract)
        valid = store.valid()
        result["extract"] = {k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, str, bool))} for k, v in states.items()}
        result["n_valid_pairs"] = int(valid.sum())
        log(f"extract done in {fmt_hms(time.time() - t0)}: {int(valid.sum())}/{n} complete S1+S2 pairs")
        store.close()
        del store

    if not ({"train", "export"} & stages):
        return result

    # ---- stats + model + train
    torch = _torch()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    flags_ok = np.load(shard_dir / "ok_s1.npy") & np.load(shard_dir / "ok_s2.npy")
    split_arr = sel["split"].to_numpy()
    train_rows = np.flatnonzero(flags_ok & (split_arr == "train"))
    val_rows = np.flatnonzero(flags_ok & (split_arr == "val"))
    log(f"usable pairs: train {len(train_rows)}  val {len(val_rows)}  device {dev}"
        + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    if len(train_rows) < a.batch_size or len(val_rows) < 2:
        raise SystemExit("too few usable pairs; re-run the extract stage")
    tiles = {t: k for k, t in enumerate(sorted(sel["tile"].unique()))}
    y = np.zeros((n, 19), np.uint8)
    for r, ls in enumerate(sel["y19"]):
        y[r, list(ls)] = 1
    meta_arr = {"tile": sel["tile"].map(tiles).to_numpy(np.int32), "i": sel["i"].to_numpy(np.int32), "j": sel["j"].to_numpy(np.int32), "y": y}

    if a.resume_from:
        prev = Path(a.resume_from)
        a.resume = True
        for rel in ("ckpt/ckpt_last.pt", "ckpt/ckpt_best.pt", "norm_stats_reben.json", "metrics.jsonl"):
            if (prev / rel).is_file() and not (work / rel).is_file():
                (work / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(prev / rel, work / rel)
                log(f"resume-from: copied {rel}")
    stats_path = work / "norm_stats_reben.json"
    if a.norm_stats:
        stats_json = json.loads(Path(a.norm_stats).read_text(encoding="utf-8"))
        stats_json.setdefault("source", f"user-supplied {a.norm_stats}")
    elif stats_path.is_file():
        stats_json = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        log("computing normalisation statistics from the train subset")
        stats_json = compute_norm_stats(shard_dir, n, train_rows, torch.device("cpu"), seed=a.seed)
    stats_path.write_text(json.dumps(stats_json, indent=2), encoding="utf-8")
    stats = stats_arrays(stats_json)

    cls = build_model_classes()
    model = cls["FTModel"](ARCHS[a.arch])
    prov = "random init (dry-run / no pretrained weights)"
    if not a.dry_run:
        prov = load_pretrained(model, a.croma_weights)
    elif a.croma_weights:
        prov = load_pretrained(model, a.croma_weights)
    counts = configure_trainable(model, a.unfreeze_blocks, a.lora_r, a.lora_alpha)
    model.to(dev)
    log(f"model {a.arch}: {counts['trainable'] / 1e6:.1f}M trainable / {counts['total'] / 1e6:.1f}M params; "
        f"{'LoRA r=' + str(a.lora_r) if a.lora_r else 'last ' + str(a.unfreeze_blocks) + ' blocks/encoder unfrozen'}; pretrained: {prov}")
    ctx = Ctx(a, dev, model, stats, shard_dir, n, meta_arr, train_rows, val_rows, work, use_amp=(a.amp and dev.type == "cuda"))
    res: dict[str, Any] = {"best_path": work / "ckpt" / "ckpt_best.pt", "last_path": work / "ckpt" / "ckpt_last.pt"}
    if "train" in stages:
        res = train(ctx)
        result["train"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in res.items()}
        result["metrics_path"] = str(work / "metrics.jsonl")
    if "export" in stages:  # export the best completed epoch even when the time budget stopped training
        extra = {"pretrained": prov, "selection": sstats, "n_train_used": int(len(train_rows)), "n_val_used": int(len(val_rows)),
                 "trainable_params": counts, "leakage_guard": {"exclusion_file": sstats.get("exclusion_file"),
                                                                "exclusion_sha256": sstats.get("exclusion_sha256")},
                 "dry_run": bool(a.dry_run)}
        out = export(ctx, res, extra)
        result["export"] = str(out) if out else None
    result["seconds_total"] = round(time.time() - t0, 1)
    log(f"done in {fmt_hms(result['seconds_total'])}")
    return result


# A Kaggle *script* kernel is started without command-line arguments. Put options here (e.g. ["--subset-train", "60000"]).
# They are used only on Kaggle and only when no --options were given on the command line.
KAGGLE_ARGS: list[str] = []

if __name__ == "__main__":
    _cli = sys.argv[1:]
    if Path("/kaggle/working").is_dir() and not any(x.startswith("--") for x in _cli):
        _cli = KAGGLE_ARGS
    r = run(_cli)
    print(json.dumps({k: v for k, v in r.items() if k in ("export", "metrics_path", "n_valid_pairs", "seconds_total")}, indent=2))
