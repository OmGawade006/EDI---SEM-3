"""Heat-map rendering: perceptually uniform colour map (viridis anchors, no rainbow), overlays, top regions."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

OUT_SIZE = 256
GRID = 6
# viridis sampled at 0, 1/8, ... 1 (matplotlib's perceptually uniform map); linearly interpolated
_VIRIDIS = np.array([
    (68, 1, 84), (71, 44, 122), (59, 81, 139), (44, 113, 142), (33, 144, 141),
    (39, 173, 129), (92, 200, 99), (170, 220, 50), (253, 231, 37),
], dtype=np.float32)


def positive_unit(m: np.ndarray) -> np.ndarray:
    """Map -> [0, 1]: negative values (regions that lowered the score) are dropped, the rest divided by the max."""
    p = np.clip(np.nan_to_num(np.asarray(m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    mx = float(p.max()) if p.size else 0.0
    return p / mx if mx > 0 else np.zeros_like(p)


def colorize(v: np.ndarray) -> np.ndarray:
    """(H, W) in [0, 1] -> (H, W, 3) uint8 viridis."""
    t = np.clip(v, 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i = np.minimum(t.astype(np.int64), len(_VIRIDIS) - 2)
    f = (t - i)[..., None]
    return (_VIRIDIS[i] * (1 - f) + _VIRIDIS[i + 1] * f + 0.5).astype(np.uint8)


def _upscale(v: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray((np.clip(v, 0, 1) * 65535).astype(np.uint16))
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 65535.0


def heatmap_image(m: np.ndarray, size: int = OUT_SIZE) -> Image.Image:
    return Image.fromarray(colorize(_upscale(positive_unit(m), size)), "RGB")


def overlay_image(m: np.ndarray, base: Image.Image, size: int = OUT_SIZE, max_alpha: float = 0.8) -> Image.Image:
    """Heat map alpha-blended over ``base``; alpha grows with saliency so unimportant areas show the preview."""
    v = _upscale(positive_unit(m), size)
    heat = colorize(v).astype(np.float32)
    b = np.asarray(base.convert("RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
    a = (max_alpha * v ** 0.8)[..., None]
    return Image.fromarray((b * (1 - a) + heat * a + 0.5).astype(np.uint8), "RGB")


def top_regions(m: np.ndarray, grid: int = GRID, k: int = 5) -> list[dict]:
    """Top-``k`` cells of a ``grid`` x ``grid`` partition by share of the positive saliency mass."""
    p = np.clip(np.nan_to_num(np.asarray(m, dtype=np.float64)), 0.0, None)
    h, w = p.shape
    cells = np.zeros((grid, grid))
    for r in range(grid):
        for c in range(grid):
            cells[r, c] = p[r * h // grid: (r + 1) * h // grid, c * w // grid: (c + 1) * w // grid].sum()
    total = cells.sum()
    if total <= 0:
        return []
    order = np.argsort(-cells.reshape(-1), kind="stable")[:k]
    return [{"row": int(i // grid), "col": int(i % grid), "share": round(float(cells.reshape(-1)[i] / total), 4)}
            for i in order if cells.reshape(-1)[i] > 0]


def data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
