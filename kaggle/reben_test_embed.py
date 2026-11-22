#!/usr/bin/env python
"""Second benchmark: embed a deterministic subset of the reBEN (BigEarthNet v2.0) OFFICIAL TEST split with two CROMA-base
encoders. Single file, Kaggle script kernel (GPU + internet). Evaluation happens locally (backend/scripts/evaluate_reben.py).

What it does
    1. select   metadata.parquet split == 'test' (default 20,000 patches, seed 42), minus every patch in benge_exclusion_all.json
                (name matches of ALL BEN-GE-8K patches + everything within 1.3 km of ANY BEN-GE-8K patch, i.e. train+val+test,
                because the alignment heads were trained on BEN-GE train and tuned on val) and minus patches without BEN-19 labels.
    2. extract  stream BigEarthNet-S1/S2.tar.zst (HTTP Range resume, zstd+tar streaming), same S1 clipping / band order /
                bilinear upsampling as reben_finetune.py; resumable; time budget measured from process start.
    3. encode   (1) frozen CROMA_base.pt (Hugging Face antofuller/CROMA), normalised with the BEN-GE-8K TRAIN stats (constants below);
                (2) the epoch-8 fine-tuned model rebuilt from the previous kernel's ckpt/ckpt_last.pt (kernel_sources) exactly like
                export_checkpoint.py, normalised with that kernel's norm_stats_reben.json. The rebuilt model is verified against the
                locally exported model (file sha256, else a parameter checksum).
    4. write    /kaggle/working: embeddings_{frozen,ft}_{s1,s2}.npy (float16, N x 768, row-aligned), meta.parquet, run_info.json.

Functions COPIED from kaggle/reben_finetune.py (unchanged unless noted; this file must stay self-contained):
    constants (ZENODO_*, FILES, KNOWN_SIZES, META_MD5, CLASS_NAMES, S1_BANDS, CROMA_S2_BANDS, S2_GROUPS, S2_TO_CROMA_PERM, IMG),
    log, ResumableHTTP, LocalFile, open_source, download_file, _md5, patch_ij, patch_tile, load_exclusion (unused here),
    ShardStore, _band_shape, _write_patch, extract_pass (CHANGED: optional ``deadline`` stops streaming), extract_all (CHANGED: ``deadline``),
    Arch, ARCHS, _torch, build_model_classes (get_2dalibi, FFN, Attention, BaseTransformer, ViT, LoRALinear, Proj, FTModel),
    official_state, load_pretrained, _sha256, configure_trainable, merge_lora, BatchDataset, make_loader, S1_CLIP_DB, clip_s1,
    to_croma_inputs, stats_arrays, atomic_save, trainable_state, fmt_hms, make_synthetic_reben (CHANGED: ``broken_idx``).
Functions adapted from kaggle/benge_exclusion.py: utm_epsg, reben_centres (lat/lon of a patch centre from tile + (i, j)).
Everything after the line "NEW (not copied)" is new.

Examples
    Kaggle:   python reben_test_embed.py                       (defaults: 20k patches; options via KAGGLE_ARGS at the bottom)
    Local:    python reben_test_embed.py --dry-run             (synthetic tiny tar.zst + tiny random models, CPU, < 1 min)

CROMA model code: minimal copy of the official https://github.com/antofuller/CROMA ``use_croma.py`` (MIT License,
Copyright (c) 2023 Anthony Fuller; Fuller, Millard, Green, NeurIPS 2023), as in reben_finetune.py.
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
                 state: dict[str, Any], flag_every_s: float = 60.0,
                 deadline: float | None = None) -> None:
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
            if deadline is not None and time.time() > deadline:
                state["timeout"] = True  # time budget: stop streaming, keep what is written
                break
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
                parallel: bool = True, deadline: float | None = None) -> dict[str, dict[str, Any]]:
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
            if deadline is not None and time.time() > deadline:
                states[kind]['timeout'] = True
                return
            try:
                extract_pass(kind, sources[kind], store, name_rows[kind], states[kind], deadline=deadline)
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

def stats_arrays(stats_json: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    return {m: {"mean": np.asarray(v["mean"], dtype=np.float64), "std": np.maximum(np.asarray(v["std"], dtype=np.float64), 1e-6)}
            for m, v in stats_json["modalities"].items()}

def atomic_save(obj: Any, path: Path) -> None:
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def trainable_state(model) -> dict[str, Any]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

def fmt_hms(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"

# =========================================================================== H. synthetic data (dry-run)
def make_synthetic_reben(root: Path, n_train: int = 40, n_val: int = 16, n_test: int = 8, seed: int = 0,
                        broken_idx: int | None = None) -> dict[str, Any]:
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
    broken = meta.loc[n_train - 1 if broken_idx is None else broken_idx, "patch_id"]            # last train patch: S1 files missing from the tar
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

# ============================================================================== NEW (not copied) ===

# ================================================================== NEW (not copied): constants for this kernel
# BEN-GE-8K TRAIN-split per-channel statistics (backend/artifacts/cache/norm_stats.json, split grouped_v1, train only).
# The frozen CROMA_base features that the local alignment heads were trained on used exactly these.
BENGE_NORM_STATS = {
    "modalities": {
        "s1": {
            "bands": [
                "VV",
                "VH"
            ],
            "mean": [
                -12.334529484012393,
                -19.214313933257557
            ],
            "std": [
                4.6268069894729,
                5.185930621679471
            ]
        },
        "s2": {
            "bands": [
                "B01",
                "B02",
                "B03",
                "B04",
                "B05",
                "B06",
                "B07",
                "B08",
                "B8A",
                "B09",
                "B11",
                "B12"
            ],
            "mean": [
                738.5379229383681,
                827.149922233073,
                994.6960150282118,
                1023.988658485243,
                1369.9526416449653,
                2058.388423860677,
                2282.7521247395835,
                2427.4153443359373,
                2446.389197417535,
                2429.4067673502605,
                1691.7153193359375,
                1151.0918080620659
            ],
            "std": [
                1562.2907567858279,
                1590.0855492332648,
                1481.9744584027271,
                1568.4672186485795,
                1552.7940827587713,
                1557.9406657631914,
                1576.3159738601928,
                1682.321311176464,
                1571.2165072426435,
                1519.50271661352,
                1106.2668566050834,
                874.4584908347273
            ]
        }
    }
}

CROMA_BASE_SHA256 = "0238d814b53108f3574bf1ea240e38a0a6edd46173816d9a6962070561893b63"   # antofuller/CROMA CROMA_base.pt
# Locally exported epoch-8 model (models/croma_reben_ft/croma_base_reben_ft_ep8.pt, exported with export_checkpoint.py
# from ckpt_last.pt of the fine-tuning kernel): file sha256 from its .json sidecar, and a serialisation-independent
# parameter checksum (see param_checksum) computed from that file.
FT_EXPORT_SHA256 = "6e58a8f319fd5cfafa5ac74049b0f35381ea660225211819fa28eee811d74b1d"
FT_PARAM_CHECKSUM = "5d388b1db99dc33b8832618721cbf4b48bef8b04e492b10ae2d3c5a93f245361"
FT_EXPECTED_EPOCH = 8
FT_EXPECTED_STEP = 10000
EXCLUSION_NAME = "benge_exclusion_all.json"
EMB_DIM_BASE = 768


def ensure_deps_embed(need_hf: bool) -> None:
    """Install what the Kaggle image may lack (internet is on in the kernel)."""
    missing = []
    mods = [("zstandard", "zstandard"), ("tifffile", "tifffile"), ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("pyproj", "pyproj")]
    if need_hf:
        mods.append(("huggingface_hub", "huggingface_hub"))
    for mod, pipname in mods:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pipname)
    if missing:
        log(f"installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


# ============================================================================= selection (test split)
def utm_epsg(tile: str) -> int:
    """benge_exclusion.py: EPSG of the tile's UTM zone ('34TCR' -> 32634; latitude band letter >= 'N' is north)."""
    zone = int(tile[:2])
    return (32600 if tile[2].upper() >= "N" else 32700) + zone


def reben_centres(patch_ids: Sequence[str], origins: Mapping[str, Sequence[float]]):
    """benge_exclusion.py logic: (lon, lat) of reBEN patch centres from tile + (i, j):
    easting = x0 + (i+.5)*1200, northing = y0 - (j+.5)*1200 in the tile's UTM zone. NaN for tiles without an origin."""
    from pyproj import Transformer

    ids = list(patch_ids)
    n = len(ids)
    lon, lat = np.full(n, np.nan), np.full(n, np.nan)
    tiles = np.array([patch_tile(p) for p in ids])
    ij = np.array([patch_ij(p) for p in ids]).reshape(n, 2)
    for tile in np.unique(tiles):
        if str(tile) not in origins:
            continue
        sel = tiles == tile
        x0, y0 = origins[str(tile)]
        e = x0 + (ij[sel, 0] + 0.5) * 1200.0
        nn = y0 - (ij[sel, 1] + 0.5) * 1200.0
        tr = Transformer.from_crs(f"EPSG:{utm_epsg(str(tile))}", "EPSG:4326", always_xy=True)
        lo, la = tr.transform(e, nn)
        lon[sel], lat[sel] = lo, la
    return lon, lat


def load_exclusion_all(path: Path, require_full_guard: bool = True) -> tuple[set[str], str, dict[str, Any]]:
    """Exclusion list for the TEST benchmark. It must guard BEN-GE-8K train+val+test (the heads were trained on train and
    tuned on val): guard_splits contains 'all' or train, val and test. Returns (ids, sha256 of the sorted ids, json dict)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    guard = set(data.get("guard_splits", []))
    full = "all" in guard or {"train", "val", "test"} <= guard
    if require_full_guard and not full:
        raise SystemExit(f"{path}: guard_splits={sorted(guard)} does not cover train+val+test of BEN-GE-8K. This list protects a "
                         f"TRAINING run only; build benge_exclusion_all.json (benge_exclusion.py --guard all) or pass "
                         f"--allow-partial-exclusion (the benchmark is then contaminated by head-training locations).")
    ids = set(data["exclude_patch_ids"])
    return ids, hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(), data


def select_test_patches(meta, exclude_ids: set[str], n: int, seed: int):
    """Deterministic subset of the official reBEN TEST split (split == 'test'), minus every excluded patch and every
    patch without BEN-19 labels. Sorted by patch_id, seeded permutation, then re-sorted by patch_id.
    Returns (DataFrame, stats). Columns: patch_id, s1_name, labels_19 (list[str]), country, snow/cloud flags, tile, i, j."""
    import pandas as pd

    stats: dict[str, Any] = {"n_metadata": int(len(meta))}
    df = meta[meta["split"] == "test"]
    stats["n_test_split"] = int(len(df))
    labeled = df["labels"].map(lambda x: len(x) > 0)
    stats["n_test_unlabeled_dropped"] = int((~labeled).sum())
    df = df[labeled]
    hit = df["patch_id"].isin(exclude_ids)
    stats["n_test_excluded_leakage_guard"] = int(hit.sum())
    df = df[~hit]
    stats["n_pool"] = int(len(df))
    dup_s1 = df["s1_name"].duplicated(keep=False)
    stats["n_pool_shared_s1_name_dropped"] = int(dup_s1.sum())  # one S1 patch for several S2 patches cannot fill several rows
    df = df[~dup_s1].sort_values("patch_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    take = np.sort(rng.permutation(len(df))[: min(n, len(df))])
    sel = df.iloc[take].copy()
    cls_index = {c: k for k, c in enumerate(CLASS_NAMES)}
    unknown = {l for ls in sel["labels"] for l in ls if l not in cls_index}
    if unknown:
        raise ValueError(f"unknown label names in metadata: {sorted(unknown)}")
    sel["labels_19"] = sel["labels"].map(lambda ls: [str(l) for l in ls])
    sel["tile"] = sel["patch_id"].map(patch_tile)
    ij = np.array([patch_ij(p) for p in sel["patch_id"]]).reshape(len(sel), 2)
    sel["i"], sel["j"] = ij[:, 0], ij[:, 1]
    cols = ["patch_id", "s1_name", "labels_19", "country", "contains_cloud_or_shadow", "contains_seasonal_snow", "tile", "i", "j"]
    sel = sel[cols].reset_index(drop=True)
    stats["n_selected"] = int(len(sel))
    stats["class_counts"] = {c: int(sum(c in ls for ls in sel["labels_19"])) for c in CLASS_NAMES}
    stats["labels_per_patch_mean"] = float(np.mean([len(ls) for ls in sel["labels_19"]])) if len(sel) else None
    stats["n_cloud_or_shadow"] = int(sel["contains_cloud_or_shadow"].astype(bool).sum())
    stats["n_seasonal_snow"] = int(sel["contains_seasonal_snow"].astype(bool).sum())
    stats["countries"] = {str(k): int(v) for k, v in sel["country"].value_counts().items()}
    return sel, stats


def selection_sha_test(sel) -> str:
    return hashlib.sha256("\n".join(sel["patch_id"]).encode()).hexdigest()


# ===================================================================== model construction + verification
def param_checksum(state: Mapping[str, Mapping[str, Any]]) -> str:
    """sha256 over (group.key | dtype | shape | raw bytes) of an official-layout state, in sorted order. Independent of
    torch.save serialisation (zip metadata, torch version), so it identifies the numbers only."""
    h = hashlib.sha256()
    for g in sorted(state):
        for k in sorted(state[g]):
            t = state[g][k].detach().contiguous().cpu()
            h.update(f"{g}.{k}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def verify_rebuilt(state: Mapping[str, Any], expect_sha: str, expect_param: str, tmp_dir: Path,
                   file_name: str = "croma_base_reben_ft_ep8.pt") -> dict[str, Any]:
    """Primary check: serialise the rebuilt official state with torch.save and compare the FILE sha256 with the locally
    exported model's. torch.save output depends on the torch version, so when that differs the parameter checksum is the
    binding check (same tensors -> same checksum). Raises SystemExit if neither matches."""
    # torch.save embeds the file name in the zip (archive prefix), so save under the SAME name (and via atomic_save, i.e. ".tmp")
    # as the local export did; otherwise identical tensors give a different file sha256.
    tmp = Path(tmp_dir) / file_name
    atomic_save(dict(state), tmp)
    sha = _sha256(tmp)
    tmp.unlink()
    pc = param_checksum(state)
    out = {"rebuilt_file_sha256": sha, "expected_file_sha256": expect_sha, "file_sha256_match": sha == expect_sha,
           "rebuilt_param_checksum": pc, "expected_param_checksum": expect_param, "param_checksum_match": pc == expect_param}
    if out["file_sha256_match"]:
        out["verified_by"] = "file_sha256"
    elif out["param_checksum_match"]:
        out["verified_by"] = "param_checksum"
        out["note"] = ("torch.save serialisation differs from the local export (different torch version); the tensors are "
                       "identical: parameter checksum matches")
    else:
        raise SystemExit(f"rebuilt fine-tuned model does NOT match the locally exported epoch-8 model: {json.dumps(out)}")
    return out


def get_croma_weights(a: argparse.Namespace) -> str:
    if a.croma_weights:
        return a.croma_weights
    from huggingface_hub import hf_hub_download

    return hf_hub_download("antofuller/CROMA", "CROMA_base.pt")


def build_frozen(arch: str, weights: str) -> tuple[Any, str]:
    cls = build_model_classes()
    model = cls["FTModel"](ARCHS[arch])
    prov = load_pretrained(model, weights)
    model.eval()
    return model, prov


def rebuild_finetuned(ck_path: Path, arch_default: str, weights: str) -> tuple[Any, dict[str, Any], str]:
    """Exactly kaggle/export_checkpoint.py: pretrained CROMA + configure_trainable(cfg) + trained tensors + merge_lora."""
    torch = _torch()
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model_classes()["FTModel"](ARCHS[cfg["arch"]])
    prov = load_pretrained(model, weights)
    configure_trainable(model, cfg["unfreeze_blocks"], cfg["lora_r"], cfg.get("lora_alpha", 2.0 * max(cfg["lora_r"], 1)))
    named = dict(model.named_parameters())
    missing = [k for k in ck["model"] if k not in named]
    if missing:
        raise SystemExit(f"checkpoint keys not in model: {missing[:5]} (+{max(0, len(missing) - 5)})")
    for k, v in ck["model"].items():
        named[k].data.copy_(v)
    merge_lora(model)
    model.eval()
    return model, {"cfg": cfg, "state": ck.get("state", {}), "n_trained_tensors": len(ck["model"])}, prov


# ======================================================================================== encoding
def open_emb(work: Path, name: str, n: int, dim: int):
    f = work / name
    if f.is_file() and np.load(f, mmap_mode="r").shape == (n, dim):
        return np.load(f, mmap_mode="r+")
    return np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(n, dim))


def encode_all(model_frozen, model_ft, stats_frozen, stats_ft, shard_dir: Path, n: int, rows: np.ndarray, work: Path,
               done: np.ndarray, dim: int, batch_size: int, workers: int, device, amp: bool, deadline: float | None) -> dict[str, Any]:
    """Encode ``rows`` (not yet in ``done``) with both encoders -> embeddings_{frozen,ft}_{s1,s2}.npy (float16, N x dim).
    ``done`` is persisted to work/encode_done.npy (resume)."""
    torch = _torch()
    todo = rows[~done[rows]]
    out = {(e, m): open_emb(work, f"embeddings_{e}_{m}.npy", n, dim) for e in ("frozen", "ft") for m in ("s1", "s2")}
    stats = {"rows_requested": int(len(rows)), "rows_todo": int(len(todo)), "rows_encoded": 0, "stopped_for_time": False,
             "overflow_fp16": 0, "non_finite": 0}
    if len(todo) == 0:
        return stats
    batches = [todo[s: s + batch_size] for s in range(0, len(todo), batch_size)]
    dummy = {"tile": np.zeros(n, np.int32), "i": np.zeros(n, np.int32), "j": np.zeros(n, np.int32), "y": np.zeros((n, 19), np.uint8)}
    dl = make_loader(BatchDataset(shard_dir, n, batches, dummy), workers, device.type == "cuda")
    t0 = time.time()
    seen = 0
    last_save = time.time()

    def save_progress() -> None:
        for v in out.values():
            v.flush()
        tmp = work / "encode_done.tmp.npy"
        np.save(tmp, done)
        os.replace(tmp, work / "encode_done.npy")

    with torch.no_grad():
        for k, b in enumerate(dl):
            idx = np.sort(batches[k])
            for enc, model, st in (("frozen", model_frozen, stats_frozen), ("ft", model_ft, stats_ft)):
                s1, s2 = to_croma_inputs(b, st, device, aug=False)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    g1, g2 = model.gap(s1, s2)
                for mod, g in (("s1", g1), ("s2", g2)):
                    a = g.float().cpu().numpy()
                    stats["non_finite"] += int((~np.isfinite(a)).sum())
                    stats["overflow_fp16"] += int((np.abs(a) > 65000).sum())
                    out[(enc, mod)][idx] = a.astype(np.float16)
            done[idx] = True
            seen += len(idx)
            stats["rows_encoded"] = seen
            if k % 20 == 0:
                log(f"[encode] {seen}/{len(todo)} pairs  {seen / max(1e-9, time.time() - t0):.1f} pairs/s (both encoders)")
            if time.time() - last_save > 60:
                save_progress()
                last_save = time.time()
            if deadline is not None and time.time() > deadline:
                stats["stopped_for_time"] = True
                log("time budget reached during encoding: stopping (resume with --resume-from)")
                break
    save_progress()
    stats["seconds"] = round(time.time() - t0, 1)
    stats["pairs_per_s"] = round(seen / max(1e-9, time.time() - t0), 2)
    return stats


# =========================================================================== synthetic helpers (dry-run)
def make_dry_exclusion(source_dir: Path, n_exclude: int = 5) -> dict[str, Any]:
    """Exclusion JSON with the schema of benge_exclusion_all.json: a few TEST patches excluded + tile origins."""
    import pandas as pd

    meta = pd.read_parquet(source_dir / FILES["meta"])
    test_ids = sorted(meta.loc[meta["split"] == "test", "patch_id"])
    excluded = test_ids[:: max(1, len(test_ids) // n_exclude)][:n_exclude]
    data = {"version": 1, "radius_km": 1.3, "guard_splits": ["all"], "reben_record": ZENODO_RECORD, "reben_extra_included": False,
            "tile_origins": {"33UUP": [399960.0, 5700000.0], "34TCR": [399960.0, 4900020.0]},
            "exclude_patch_ids": sorted(excluded), "stats": {"synthetic": True}}
    (source_dir / EXCLUSION_NAME).write_text(json.dumps(data), encoding="utf-8")
    return data


def make_dry_models(work_scratch: Path, stats_json: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    """Tiny random 'pretrained' CROMA (official layout file) + a tiny 'epoch-8' checkpoint (trained tensors = pretrained +
    noise) + norm_stats_reben.json + the expected sha / parameter checksum of the exported model (what the local export
    would have recorded). Mirrors what the previous Kaggle kernel + export_checkpoint.py produce."""
    torch = _torch()
    cls = build_model_classes()
    root = work_scratch / "fake_inputs" / "edi-croma-reben-finetune"
    (root / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    base = cls["FTModel"](ARCHS["tiny"])
    weights = work_scratch / "fake_inputs" / "CROMA_tiny.pt"
    atomic_save(official_state(base), weights)
    cfg = {"arch": "tiny", "unfreeze_blocks": 1, "lora_r": 0, "lora_alpha": 0.0, "batch_size": 8, "epochs": 8, "lr": 5e-5,
           "head_lr": 1e-3, "seed": 42, "selection_sha": "dry"}
    model = cls["FTModel"](ARCHS["tiny"])
    load_pretrained(model, str(weights))
    configure_trainable(model, cfg["unfreeze_blocks"], cfg["lora_r"], cfg["lora_alpha"])
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    atomic_save({"cfg": cfg, "model": trainable_state(model), "opt": {}, "scaler": {}, "state": {"epoch": FT_EXPECTED_EPOCH, "step": 123}},
                root / "ckpt" / "ckpt_last.pt")
    (root / "norm_stats_reben.json").write_text(json.dumps(stats_json), encoding="utf-8")
    merge_lora(model)
    st = official_state(model)
    tmp = work_scratch / "fake_inputs" / "expected.pt"
    atomic_save(st, tmp)
    exp = {"sha": _sha256(tmp), "param": param_checksum(st), "weights": str(weights), "input_root": str(root.parent)}
    tmp.unlink()
    return exp


def stats_from_synthetic(shard_dir: Path, n: int, rows: np.ndarray) -> dict[str, Any]:
    """Per-channel mean/std of the (tiny) synthetic shards, standing in for norm_stats_reben.json in --dry-run."""
    torch = _torch()
    F = torch.nn.functional
    dummy = {"tile": np.zeros(n, np.int32), "i": np.zeros(n, np.int32), "j": np.zeros(n, np.int32), "y": np.zeros((n, 19), np.uint8)}
    ds = BatchDataset(shard_dir, n, [rows[s: s + 16] for s in range(0, len(rows), 16)], dummy)
    acc: dict[str, list] = {"s1": [], "s2": []}
    for k in range(len(ds)):
        b = ds[k]
        parts = []
        for g, (_, size) in S2_GROUPS.items():
            x = (b[g].to(torch.int32) & 0xFFFF).float()
            parts.append(F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False) if size != IMG else x)
        acc["s2"].append(torch.cat(parts, dim=1)[:, S2_TO_CROMA_PERM])
        acc["s1"].append(clip_s1(b["s1"]))
    out = {"modalities": {}, "source": "synthetic dry-run"}
    for m, bands in (("s1", S1_BANDS), ("s2", CROMA_S2_BANDS)):
        if not acc[m]:  # no complete rows (e.g. time budget 0): neutral statistics
            out["modalities"][m] = {"bands": list(bands), "mean": [0.0] * len(bands), "std": [1.0] * len(bands)}
            continue
        x = torch.cat(acc[m]).double().permute(1, 0, 2, 3).reshape(len(bands), -1)
        out["modalities"][m] = {"bands": list(bands), "mean": x.mean(1).tolist(), "std": x.std(1).tolist()}
    return out


# ===================================================================================== main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="synthetic tiny tar.zst + tiny random models on CPU; no network")
    ap.add_argument("--subset", type=int, default=20_000, help="test patches to embed (default 20000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=None, help="dataloader workers (default 3; 0 in dry-run)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                    help="fp16 autocast for the encoders (default off: fp32 like the local feature extraction)")
    ap.add_argument("--croma-weights", default=None, help="local CROMA_base.pt (default: download antofuller/CROMA from Hugging Face)")
    ap.add_argument("--exclusion", default=None, help=f"{EXCLUSION_NAME} (default: first match under /kaggle/input, recursive)")
    ap.add_argument("--allow-partial-exclusion", action="store_true",
                    help="UNSAFE: accept an exclusion list that does not guard BEN-GE-8K train+val+test, or fall back to benge_exclusion.json")
    ap.add_argument("--ckpt", default=None, help="ckpt_last.pt of the fine-tuning kernel (default: recursive search in /kaggle/input)")
    ap.add_argument("--ft-stats", default=None, help="norm_stats_reben.json (default: recursive search next to the checkpoint)")
    ap.add_argument("--source-dir", default=None, help="directory holding the 3 reBEN files instead of Zenodo (tests / local mirror)")
    ap.add_argument("--work-dir", default=None, help="outputs (default /kaggle/working or ./work)")
    ap.add_argument("--scratch-dir", default=None, help="shards (default /kaggle/temp, else /tmp)")
    ap.add_argument("--resume-from", default=None, help="directory of a previous run's OUTPUT: copies embeddings_*.npy and encode_done.npy "
                    "into --work-dir (selection is deterministic; must be unchanged)")
    ap.add_argument("--time-budget-hours", type=float, default=11.0, help="stop cleanly after this many hours since process start (Kaggle limit 12 h)")
    ap.add_argument("--encode-reserve-hours", type=float, default=1.0, help="extraction stops this long before the budget to leave time to encode")
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--serial-extract", action="store_true")
    ap.add_argument("--log-every", type=float, default=30.0)
    ap.add_argument("--verify-only", action="store_true",
                    help="only rebuild the fine-tuned model from --ckpt + --croma-weights and check it against the local export (no data)")
    ap.add_argument("--allow-unpositioned", action="store_true", help="continue if a selected patch's tile has no origin (lat/lon NaN)")
    return ap


def resolve_paths(a: argparse.Namespace) -> tuple[Path, Path]:
    on_kaggle = Path("/kaggle/working").is_dir()
    if a.dry_run:
        base = Path(a.work_dir).parent if a.work_dir else Path("_dryrun_embed")
        work = Path(a.work_dir) if a.work_dir else base / "work"
        scratch = Path(a.scratch_dir) if a.scratch_dir else base / "scratch"
    else:
        work = Path(a.work_dir) if a.work_dir else Path("/kaggle/working" if on_kaggle else "work")
        default_scratch = "/kaggle/temp" if Path("/kaggle/temp").is_dir() else "/tmp"
        scratch = Path(a.scratch_dir) if a.scratch_dir else Path(default_scratch) / "reben_test_shards"
    return work, scratch


def search_input(name: str) -> list[Path]:
    inp = Path("/kaggle/input")
    if not inp.is_dir():
        return []
    found = sorted(inp.rglob(name))
    if not found:
        print(f"{name} not found; /kaggle/input contains:", [str(p) for p in sorted(inp.rglob('*'))[:60]], file=sys.stderr)
    return found


def run(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = build_parser().parse_args(argv)
    t0 = time.time()
    ensure_deps_embed(need_hf=not a.dry_run and not a.croma_weights)
    import pandas as pd

    cli = " ".join(argv or sys.argv)
    work, scratch = resolve_paths(a)
    work.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"work": str(work), "scratch": str(scratch)}
    info: dict[str, Any] = {"script": "reben_test_embed.py", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(PROCESS_T0)),
                            "dry_run": bool(a.dry_run)}
    source_dir = Path(a.source_dir) if a.source_dir else None
    arch = "base"
    torch = _torch()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if a.dry_run:
        arch = "tiny"
        a.workers = 0 if a.workers is None else a.workers
        if "--subset" not in cli:
            a.subset = 40
        if "--batch-size" not in cli:
            a.batch_size = 8
        a.amp = False
        if source_dir is None:
            source_dir = scratch.parent / "synthetic_reben"
            if not (source_dir / FILES["meta"]).is_file():
                log(f"dry-run: writing synthetic reBEN-like data to {source_dir}")
                result["synthetic"] = make_synthetic_reben(source_dir, n_train=8, n_val=4, n_test=60, broken_idx=8 + 4 + 7)
    a.workers = 3 if a.workers is None else a.workers
    deadline_extract = PROCESS_T0 + (a.time_budget_hours - a.encode_reserve_hours) * 3600
    deadline_total = PROCESS_T0 + a.time_budget_hours * 3600
    info["args"] = {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, type(None)))}
    info["device"] = str(dev) + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
    info["torch_version"] = torch.__version__

    if a.verify_only:  # local sanity check of the model reconstruction against the locally exported epoch-8 model
        if not (a.ckpt and a.croma_weights):
            raise SystemExit("--verify-only needs --ckpt ckpt_last.pt and --croma-weights CROMA_base.pt")
        wsha = _sha256(Path(a.croma_weights))
        if wsha != CROMA_BASE_SHA256:
            raise SystemExit(f"CROMA_base.pt sha256 {wsha} != expected {CROMA_BASE_SHA256}")
        model_ft, ftinfo, _ = rebuild_finetuned(Path(a.ckpt), "base", a.croma_weights)
        ver = verify_rebuilt(official_state(model_ft), FT_EXPORT_SHA256, FT_PARAM_CHECKSUM, scratch)
        log("verify-only OK: " + json.dumps({**ver, "epoch": ftinfo["state"].get("epoch"), "step": ftinfo["state"].get("step")}))
        return {"n_encoded": 0, "work": str(work), "verify": ver}

    # ---- inputs: exclusion list, checkpoint, stats, weights
    if a.exclusion:
        excl_path = Path(a.exclusion)
    elif a.dry_run:
        make_dry_exclusion(source_dir)
        excl_path = source_dir / EXCLUSION_NAME
    else:
        hits = search_input(EXCLUSION_NAME)
        if hits:
            excl_path = hits[0]
        else:
            fallback = search_input("benge_exclusion.json")
            if fallback and a.allow_partial_exclusion:
                log("WARNING: using benge_exclusion.json (guards BEN-GE val/test only): the benchmark may overlap head-training locations")
                excl_path = fallback[0]
            else:
                raise SystemExit(f"{EXCLUSION_NAME} not found under /kaggle/input: upload it as a new version of the dataset "
                                 f"omgawade007/edi-benge-exclusion (benge_exclusion.json alone is NOT sufficient here).")
    exclude_ids, excl_sha, excl_json = load_exclusion_all(excl_path, require_full_guard=not a.allow_partial_exclusion)
    origins = excl_json.get("tile_origins") or {}
    if not origins:
        raise SystemExit(f"{excl_path} has no tile_origins; rebuild it with the current benge_exclusion.py")
    log(f"exclusion list {excl_path}: {len(exclude_ids)} ids, guard {excl_json.get('guard_splits')}, sha256 {excl_sha[:16]}")

    dry_expect: dict[str, Any] | None = None
    if a.dry_run:
        pass  # created after the synthetic shards exist (needs their statistics)
    else:
        ckpts = [Path(a.ckpt)] if a.ckpt else search_input("ckpt_last.pt")
        if not ckpts:
            raise SystemExit("ckpt_last.pt not found: attach the fine-tuning kernel (kernel_sources) or pass --ckpt")
        if len(ckpts) > 1:
            log(f"WARNING: several ckpt_last.pt found, using the first: {[str(c) for c in ckpts]}")
        ck_path = ckpts[0]
        if a.ft_stats:
            ft_stats_path = Path(a.ft_stats)
        else:
            cand = [p for p in search_input("norm_stats_reben.json")]
            near = [p for p in cand if p.parent == ck_path.parent.parent]
            if not (near or cand):
                raise SystemExit("norm_stats_reben.json not found (it is part of the fine-tuning kernel output)")
            ft_stats_path = (near or cand)[0]
        log(f"fine-tuned checkpoint {ck_path} ; stats {ft_stats_path}")

    # ---- prepare selection
    meta_file = (source_dir / FILES["meta"]) if source_dir is not None else download_file(
        f"{ZENODO_BASE}/{FILES['meta']}?download=1", scratch / FILES["meta"], META_MD5)
    meta = pd.read_parquet(meta_file)
    sel, sstats = select_test_patches(meta, exclude_ids, a.subset, a.seed)
    assert not (set(sel["patch_id"]) & exclude_ids), "leakage guard violated"
    lon, lat = reben_centres(sel["patch_id"], origins)
    sel["lon"], sel["lat"] = lon, lat
    n_unpos = int(np.isnan(lon).sum())
    sstats.update(exclusion_file=str(excl_path), exclusion_sha256=excl_sha, n_exclusion_ids=len(exclude_ids),
                  exclusion_guard_splits=excl_json.get("guard_splits"), selection_sha256=selection_sha_test(sel),
                  n_unpositioned=n_unpos, subset_requested=a.subset, seed=a.seed)
    if n_unpos and not a.allow_unpositioned:
        raise SystemExit(f"{n_unpos} selected patches have no tile origin (lat/lon needed for the same-location exclusion)")
    log("selection: " + json.dumps({k: v for k, v in sstats.items() if k != "class_counts"}))
    log("class counts (selected subset): " + json.dumps(sstats["class_counts"]))
    sel.to_parquet(scratch / "selection.parquet", index=False)
    n = len(sel)
    info["selection"] = sstats
    if n == 0:
        raise SystemExit("empty selection")

    # ---- resume state
    if a.resume_from:
        prev = Path(a.resume_from)
        for rel in [*(f"embeddings_{e}_{m}.npy" for e in ("frozen", "ft") for m in ("s1", "s2")), "encode_done.npy", "selection_sha.txt"]:
            if (prev / rel).is_file() and not (work / rel).is_file():
                shutil.copy(prev / rel, work / rel)
                log(f"resume-from: copied {rel}")
    sha_file = work / "selection_sha.txt"
    if sha_file.is_file() and sha_file.read_text().strip() != sstats["selection_sha256"]:
        raise SystemExit("work dir holds embeddings of a different selection (selection sha differs); use an empty --work-dir")
    sha_file.write_text(sstats["selection_sha256"])
    done_path = work / "encode_done.npy"
    done = np.load(done_path).astype(bool) if done_path.is_file() and np.load(done_path).shape == (n,) else np.zeros(n, dtype=bool)
    if done.any():
        log(f"resume: {int(done.sum())}/{n} rows already encoded")

    # ---- extract
    shard_dir = scratch / "shards"
    store = ShardStore(shard_dir, n)
    store.ok["s1"][done] = True   # encoded rows need no shards
    store.ok["s2"][done] = True
    t_ex = time.time()
    log(f"extract: {n} patches; {int((~store.ok['s1']).sum())} S1 + {int((~store.ok['s2']).sum())} S2 items to fetch")
    sel_ex = sel  # extract_all reads sel['s1_name'] and sel['patch_id']
    src = lambda kind: str(source_dir / FILES[kind]) if source_dir is not None else f"{ZENODO_BASE}/{FILES[kind]}?download=1"  # noqa: E731
    states = extract_all({"s1": src("s1"), "s2": src("s2")}, store, sel_ex, a.max_restarts, a.log_every,
                         parallel=not a.serial_extract, deadline=deadline_extract)
    ex_timeout = any(s.get("timeout") for s in states.values())
    valid = store.valid() | done
    info["extract"] = {k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, str, bool))} for k, v in states.items()}
    info["extract_seconds"] = round(time.time() - t_ex, 1)
    info["extract_stopped_for_time"] = ex_timeout
    log(f"extract done: {int(valid.sum())}/{n} complete S1+S2 pairs ({'TIME BUDGET HIT' if ex_timeout else 'complete'})")
    ok_s1, ok_s2 = store.ok["s1"].copy(), store.ok["s2"].copy()
    store.close()
    del store

    # ---- models
    torch.manual_seed(a.seed)
    if a.dry_run:
        rows_all = np.flatnonzero(valid)
        stats_dry = stats_from_synthetic(shard_dir, n, rows_all)
        dry_expect = make_dry_models(scratch, stats_dry)
        weights = dry_expect["weights"]
        ck_path = Path(dry_expect["input_root"]) / "edi-croma-reben-finetune" / "ckpt" / "ckpt_last.pt"
        ft_stats_path = ck_path.parent.parent / "norm_stats_reben.json"
        exp_sha, exp_param = dry_expect["sha"], dry_expect["param"]
        exp_cb = None
    else:
        weights = get_croma_weights(a)
        exp_sha, exp_param, exp_cb = FT_EXPORT_SHA256, FT_PARAM_CHECKSUM, CROMA_BASE_SHA256
    wsha = _sha256(Path(weights))
    info["croma_weights"] = {"file": str(weights), "sha256": wsha, "expected_sha256": exp_cb, "match": (exp_cb is None or wsha == exp_cb)}
    if exp_cb is not None and wsha != exp_cb:
        raise SystemExit(f"CROMA_base.pt sha256 {wsha} != expected {exp_cb}")
    model_frozen, prov = build_frozen(arch, weights)
    model_ft, ftinfo, prov_ft = rebuild_finetuned(ck_path, arch, weights)
    ep, step = ftinfo["state"].get("epoch"), ftinfo["state"].get("step")
    if not a.dry_run and (ep != FT_EXPECTED_EPOCH or step != FT_EXPECTED_STEP):
        raise SystemExit(f"checkpoint is epoch {ep} step {step}, expected epoch {FT_EXPECTED_EPOCH} step {FT_EXPECTED_STEP}")
    ver = verify_rebuilt(official_state(model_ft), exp_sha, exp_param, scratch, "expected.pt" if a.dry_run else "croma_base_reben_ft_ep8.pt")
    log(f"fine-tuned model verified by {ver['verified_by']} (epoch {ep}, step {step}); frozen weights {prov}")
    info["finetuned_model"] = {"epoch": ep, "step": step, "cfg": ftinfo["cfg"], "n_trained_tensors": ftinfo["n_trained_tensors"], **ver}
    stats_ft = stats_arrays(json.loads(ft_stats_path.read_text(encoding="utf-8")))
    stats_frozen = stats_arrays(BENGE_NORM_STATS)
    info["norm_stats"] = {"frozen": "BEN-GE-8K grouped_v1 train (constants in script)", "ft": str(ft_stats_path),
                          "ft_sha256": _sha256(ft_stats_path)}
    model_frozen.to(dev)
    model_ft.to(dev)
    dim = ARCHS[arch].dim
    if arch == "base":
        assert dim == EMB_DIM_BASE

    # ---- encode
    rows = np.flatnonzero(valid)
    enc = encode_all(model_frozen, model_ft, stats_frozen, stats_ft, shard_dir, n, rows, work, done, dim, a.batch_size, a.workers, dev,
                     a.amp, deadline_total)
    info["encode"] = enc
    if enc["non_finite"]:
        log(f"WARNING: {enc['non_finite']} non-finite embedding values")

    # ---- meta + run info
    mt = sel.copy()
    mt["valid_s1"], mt["valid_s2"] = ok_s1 | done, ok_s2 | done
    mt["encoded"] = done
    mt.to_parquet(work / "meta.parquet", index=False)
    info["n_selected"], info["n_encoded"] = int(n), int(done.sum())
    info["n_missing"] = int(n - done.sum())
    info["embeddings"] = {f"{e}_{m}": {"file": f"embeddings_{e}_{m}.npy", "shape": [n, dim], "dtype": "float16"}
                          for e in ("frozen", "ft") for m in ("s1", "s2")}
    info["seconds_total"] = round(time.time() - t0, 1)
    info["seconds_since_process_start"] = round(time.time() - PROCESS_T0, 1)
    (work / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    result.update(info=info, n_encoded=int(done.sum()))
    log(f"done: {int(done.sum())}/{n} pairs encoded in {fmt_hms(info['seconds_total'])}")
    return result


# A Kaggle *script* kernel is started without command-line arguments. Put options here (e.g. ["--subset", "10000"]).
KAGGLE_ARGS: list[str] = []

if __name__ == "__main__":
    _cli = sys.argv[1:]
    if Path("/kaggle/working").is_dir() and not any(x.startswith("--") for x in _cli):
        _cli = KAGGLE_ARGS
    r = run(_cli)
    print(json.dumps({"n_encoded": r["n_encoded"], "work": r["work"]}, indent=2))
