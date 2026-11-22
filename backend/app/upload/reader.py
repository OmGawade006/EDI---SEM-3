"""GeoTIFF upload reader (SPEC 7.10): TIFF bytes -> a 120x120 S1 (2 ch) or S2 (12 ch) array in cache units.

No GDAL: tifffile + the GeoTIFF tags it exposes (``ModelPixelScale``, ``ModelTiepoint``, CRS keys) + pyproj for the
centre coordinate. All input is processed in memory (``bytes``); nothing is written to disk.

Output arrays use exactly the dtype/units of the preprocessing cache so that the same normalisation applies:
S1 = float32 holding float16-rounded dB clipped to VV[-25,0] / VH[-32.5,0]; S2 = uint16 reflectance x 10000 in CROMA
band order (B01..B12 incl. B8A, no B10), 20 m / 60 m bands bilinearly upsampled to the 10 m grid exactly like
``app.preprocessing.sentinel2`` (same ``bilinear_resize`` + rint + clip).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import tifffile

from app.core.errors import AppError
from app.data.paths import PATCH_SIZE_PX, S2_NATIVE_SIZE
from app.preprocessing.sentinel1 import CLIP_RANGE_DB
from app.preprocessing.sentinel2 import S2_BANDS_CROMA, bilinear_resize

MAX_FILES = 13
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_SAMPLES = 60_000_000          # decompressed samples per file (guards against tiny-but-huge TIFFs)
TARGET_PIXEL_M = 10.0
S1_BANDS = ("VV", "VH")
# Standard Sentinel-2 L1C/L2A band order of a 13-band stack (B10 cirrus at index 10 is dropped for CROMA).
S2_BANDS_13 = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
S2_NOMINAL_PIXEL_M = {b: 10.0 * (120 // S2_NATIVE_SIZE[b]) for b in S2_BANDS_CROMA}   # 10 / 20 / 60 m
_BAND_RE = re.compile(r"_(VV|VH|B0[1-9]|B1[0-2]|B8A)$", re.IGNORECASE)
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
EXPECTED = ("expected a GeoTIFF with 2 bands (Sentinel-1 VV, VH), 12 or 13 bands (Sentinel-2), or one single-band "
            "file per band named like *_VV.tif / *_VH.tif or *_B01.tif ... *_B12.tif / *_B8A.tif")


def unsupported(message: str, **detail) -> AppError:
    return AppError("UNSUPPORTED_IMAGE", message, status=422, detail=detail or None)


@dataclass
class RasterFile:
    name: str
    data: np.ndarray                      # (B, H, W), native dtype
    pixel_size_m: float | None            # None = no usable GeoTIFF scale tag
    centre_xy: tuple[float, float] | None = None
    epsg: int | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class ParsedUpload:
    modality: str                         # "s1" | "s2"
    bands: list[str]
    array: np.ndarray                     # (C,120,120) float32 (s1) | uint16 (s2), cache units
    assumptions: list[str]
    checks: list[str]
    original_shape: tuple[int, int]
    pixel_size_m: float
    cropped: bool
    centre_lat_lon: tuple[float, float] | None


# ---------------------------------------------------------------- one TIFF
def _enum_int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def read_tiff(name: str, data: bytes) -> RasterFile:
    if not data[:4] in _TIFF_MAGIC:
        raise unsupported(f"{name}: not a TIFF file (only .tif/.tiff GeoTIFFs are accepted).", file=name)
    try:
        tf = tifffile.TiffFile(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - any parser error is a bad upload
        raise unsupported(f"{name}: could not be read as a TIFF ({exc}).", file=name) from exc
    with tf:
        try:
            series = tf.series[0]
            shape, axes, dtype = tuple(series.shape), series.axes, np.dtype(series.dtype)
            if int(np.prod(shape, dtype=np.int64)) > MAX_SAMPLES:
                raise unsupported(f"{name}: raster is too large to process ({'x'.join(map(str, shape))}).", file=name)
            arr = series.asarray()
            page = tf.pages[0]
            geo = dict(page.geotiff_tags) if getattr(page, "is_geotiff", False) else {}
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise unsupported(f"{name}: could not be decoded as a raster ({exc}).", file=name) from exc
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and axes.endswith("S"):
        arr = np.moveaxis(arr, -1, 0)           # (H, W, samples) -> (samples, H, W)
    elif arr.ndim != 3:
        raise unsupported(f"{name}: unsupported raster layout (axes {axes!r}, shape {shape}); {EXPECTED}.", file=name)
    nb = arr.shape[0]
    if dtype.itemsize == 1 or dtype.kind == "b":
        raise unsupported(
            f"{name}: this is an 8-bit {nb}-band image (e.g. an RGB quick-look), not Sentinel data; {EXPECTED}.",
            file=name, bands=nb, dtype=str(dtype))
    if dtype.kind not in "uif":
        raise unsupported(f"{name}: unsupported pixel type {dtype}; {EXPECTED}.", file=name)
    rf = RasterFile(name=name, data=arr, pixel_size_m=None)
    scale = geo.get("ModelPixelScale")
    unit_ok = geo.get("ProjLinearUnitsGeoKey") is None or _enum_int(geo.get("ProjLinearUnitsGeoKey")) == 9001
    proj = _enum_int(geo.get("ProjectedCSTypeGeoKey"))
    geog = _enum_int(geo.get("GeographicTypeGeoKey"))
    if scale is not None and float(scale[0]) > 0:
        if proj is not None and proj != 32767 and unit_ok:
            rf.pixel_size_m = abs(float(scale[0]))
        elif geog is not None and geog != 32767 and proj is None:
            rf.pixel_size_m = abs(float(scale[0])) * 111_320.0
            rf.notes.append(f"{name}: geographic CRS; pixel size converted from degrees at 111.32 km/degree")
    tie = geo.get("ModelTiepoint")
    code = proj if proj not in (None, 32767) else (geog if geog not in (None, 32767) else None)
    if scale is not None and tie is not None and len(tie) >= 6 and code is not None and (unit_ok or proj is None):
        h, w = arr.shape[1:]
        i0, j0, x0, y0 = float(tie[0]), float(tie[1]), float(tie[3]), float(tie[4])
        rf.centre_xy = (x0 + (w / 2.0 - i0) * float(scale[0]), y0 - (h / 2.0 - j0) * float(scale[1]))
        rf.epsg = code
    return rf


def centre_to_lat_lon(rf: RasterFile) -> tuple[float, float] | None:
    if rf.centre_xy is None or rf.epsg is None:
        return None
    try:
        from pyproj import Transformer

        lon, lat = Transformer.from_crs(f"EPSG:{rf.epsg}", "EPSG:4326", always_xy=True).transform(*rf.centre_xy)
    except Exception:  # noqa: BLE001 - location is optional
        return None
    if not (np.isfinite(lat) and np.isfinite(lon)) or abs(lat) > 90 or abs(lon) > 180:
        return None
    return float(lat), float(lon)


# ---------------------------------------------------------------- naming
def band_from_name(filename: str) -> str | None:
    """'..._VV.tif' -> 'VV'; '..._B8A.tiff' -> 'B8A'; None if the stem does not end with a known band."""
    stem = re.sub(r"\.tiff?$", "", filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1], flags=re.IGNORECASE)
    m = _BAND_RE.search(stem)
    return m.group(1).upper() if m else None


# ---------------------------------------------------------------- assembly
def _finite(a: np.ndarray) -> np.ndarray:
    return a[np.isfinite(a)]


def _to_10m(a: np.ndarray, pix: float) -> tuple[np.ndarray, str | None]:
    """(H,W) float32 at ``pix`` metres -> 10 m grid (bilinear, half-pixel centres, like sentinel2.py)."""
    f = pix / TARGET_PIXEL_M
    if abs(f - 1.0) < 1e-3:
        return a, None
    h, w = a.shape
    out = bilinear_resize(a, max(1, int(round(h * f))), max(1, int(round(w * f))))
    return out, f"{pix:g} m -> 10 m ({'upsampled' if f > 1 else 'downsampled'} bilinear, {h}x{w} -> {out.shape[0]}x{out.shape[1]})"


def _collect(files: Sequence[tuple[str, bytes]]) -> tuple[str, list[str], list[RasterFile], list[str]]:
    """Resolve the input files into (modality, band names in model order, one RasterFile-band each, assumptions).

    Returns per-band single-band RasterFiles (multi-band files are split) so later steps are uniform."""
    rasters = [read_tiff(n, d) for n, d in files]
    assumptions: list[str] = []
    if len(rasters) == 1 and rasters[0].data.shape[0] > 1:
        rf = rasters[0]
        nb = rf.data.shape[0]
        if nb == 2:
            modality, names, idx = "s1", list(S1_BANDS), [0, 1]
            assumptions.append("2-band file: band order VV, VH assumed (Sentinel-1)")
        elif nb == 12:
            modality, names, idx = "s2", list(S2_BANDS_CROMA), list(range(12))
            assumptions.append("12-band file: CROMA order B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12 assumed")
        elif nb == 13:
            modality, names = "s2", list(S2_BANDS_CROMA)
            idx = [i for i, b in enumerate(S2_BANDS_13) if b != "B10"]
            assumptions.append("13-band file: standard order B01..B07,B08,B8A,B09,B10,B11,B12 assumed; "
                               "B10 (index 10) dropped")
        else:
            raise unsupported(f"{rf.name}: a {nb}-band GeoTIFF is not supported; {EXPECTED}.", file=rf.name, bands=nb)
        singles = [RasterFile(rf.name, rf.data[i:i + 1], rf.pixel_size_m, rf.centre_xy, rf.epsg, rf.notes) for i in idx]
        return modality, names, singles, assumptions
    # one or more single-band files
    by_band: dict[str, RasterFile] = {}
    for (fname, _), rf in zip(files, rasters):
        if rf.data.shape[0] != 1:
            raise unsupported(
                f"{fname}: has {rf.data.shape[0]} bands. When uploading several files each must have exactly one "
                f"band; {EXPECTED}.", file=fname, bands=rf.data.shape[0])
        band = band_from_name(fname)
        if band is None:
            raise unsupported(
                f"{fname}: single-band file whose name does not end with a band (_VV, _VH, _B01 ... _B12, _B8A); "
                f"{EXPECTED}.", file=fname)
        if band in by_band:
            raise unsupported(f"Band {band} was uploaded twice ({by_band[band].name} and {fname}).", band=band)
        by_band[band] = rf
    is_s1 = [b in S1_BANDS for b in by_band]
    if any(is_s1) and not all(is_s1):
        raise unsupported("The files mix Sentinel-1 bands (VV/VH) and Sentinel-2 bands; upload one sensor at a time.")
    if all(is_s1):
        modality, names = "s1", list(S1_BANDS)
    else:
        modality, names = "s2", list(S2_BANDS_CROMA)
    missing = [b for b in names if b not in by_band]
    if missing:
        raise unsupported(
            f"Missing {'Sentinel-1' if modality == 's1' else 'Sentinel-2'} band file(s): {', '.join(missing)}. "
            f"Provide all of {', '.join(names)}.", missing=missing, modality=modality)
    extra = [b for b in by_band if b not in names]            # only B10 can land here
    if extra:
        assumptions.append(f"ignored band file(s): {', '.join(extra)} (not used by the model)")
    assumptions.append("bands assembled by file name suffix")
    return modality, names, [by_band[b] for b in names], assumptions


def parse_upload(files: Sequence[tuple[str, bytes]]) -> ParsedUpload:
    """Validate and preprocess uploaded files. Raises AppError UNSUPPORTED_IMAGE (422) with a readable message."""
    if not 1 <= len(files) <= MAX_FILES:
        raise AppError("INVALID_REQUEST", f"Upload between 1 and {MAX_FILES} files (got {len(files)}).", status=422)
    modality, names, singles, assumptions = _collect(files)
    checks: list[str] = [f"{len(files)} file(s) read as TIFF", f"detected {modality.upper()} ({len(names)} bands: {', '.join(names)})"]

    # ---- per-band raw values -> float32 (B,H,W), NaN counted
    raw: list[np.ndarray] = []
    for b, rf in zip(names, singles):
        a = rf.data[0].astype(np.float32)
        if _finite(a).size == 0:
            raise unsupported(f"Band {b} ({rf.name}) contains no valid (finite) pixels.", band=b)
        raw.append(a)

    # ---- value-range checks (and S1 linear -> dB)
    if modality == "s1":
        fin = np.concatenate([_finite(a).ravel() for a in raw])
        if fin.min() >= 0 and float(np.median(fin)) < 1.0:
            floor = 1e-5
            raw = [10.0 * np.log10(np.maximum(np.nan_to_num(a, nan=floor), floor)).astype(np.float32) for a in raw]
            assumptions.append("values looked linear (all >= 0, median < 1): converted to dB = 10*log10(x), floor 1e-5 (-50 dB)")
            checks.append("S1 values detected as linear power; converted to dB")
            fin = np.concatenate([a.ravel() for a in raw])
        in_range = float(np.mean((fin >= -50.0) & (fin <= 10.0)))
        if in_range < 0.9:
            raise unsupported(
                f"These Sentinel-1 values do not look like backscatter in dB (only {in_range:.0%} of pixels are within "
                f"-50..+10, value range {fin.min():.4g}..{fin.max():.4g}). Expected dB values or linear power < 1.",
                value_min=float(fin.min()), value_max=float(fin.max()))
        checks.append(f"S1 values look like dB ({in_range:.0%} within -50..+10)")
        assumptions.append("S1 values clipped to VV [-25, 0] dB and VH [-32.5, 0] dB like the dataset patches")
    else:
        vmax = max(float(_finite(a).max()) for a in raw)
        if vmax <= 100.0:
            raise unsupported(
                f"These Sentinel-2 values do not look like reflectance x 10000 (maximum is {vmax:.4g}; expected a "
                f"maximum above 100, e.g. uint16 L2A digital numbers). Scale reflectance 0..1 images by 10000 first.",
                value_max=vmax)
        checks.append(f"S2 values look like reflectance x 10000 (max {vmax:.0f})")
        assumptions.append("S2 values assumed to be surface reflectance x 10000 (as in BigEarthNet / BEN-GE)")

    # ---- resample every band to the 10 m grid
    prep: list[np.ndarray] = []
    pixel_ms: list[float] = []
    notes_seen: set[str] = set()
    for b, rf, a in zip(names, singles, raw):
        pix = rf.pixel_size_m
        if pix is None:
            pix = S2_NOMINAL_PIXEL_M[b] if (modality == "s2" and len(files) > 1) else TARGET_PIXEL_M
            msg = f"no GeoTIFF pixel-size tag: assumed {pix:g} m for {'band ' + b if len(files) > 1 else 'all bands'}"
            if msg not in notes_seen:
                notes_seen.add(msg)
                assumptions.append(msg)
        for n in rf.notes:
            if n not in notes_seen:
                notes_seen.add(n)
                assumptions.append(n)
        pixel_ms.append(pix)
        # NaN handling mirrors the dataset readers: S1 NaN -> lower clip bound; S2 NaN -> 0
        if modality == "s1":
            lo, hi = CLIP_RANGE_DB[b]
            a = np.nan_to_num(a, nan=lo, posinf=hi, neginf=lo)
        else:
            a = np.nan_to_num(a, nan=0.0, posinf=65535.0, neginf=0.0)
        a, rmsg = _to_10m(a, pix)
        if rmsg is not None and f"{b}: {rmsg}" not in notes_seen:
            notes_seen.add(f"{b}: {rmsg}")
            assumptions.append(f"{b}: {rmsg}")
        prep.append(a)
    shapes = {a.shape for a in prep}
    if len(shapes) != 1:
        listing = ", ".join(f"{b} {a.shape[0]}x{a.shape[1]}" for b, a in zip(names, prep))
        raise unsupported(f"After resampling to 10 m the bands do not share one grid ({listing}); all bands must cover "
                          f"the same area.", shapes={b: list(a.shape) for b, a in zip(names, prep)})
    h, w = prep[0].shape
    if h < PATCH_SIZE_PX or w < PATCH_SIZE_PX:
        raise unsupported(
            f"The image is {h}x{w} pixels at 10 m; at least {PATCH_SIZE_PX}x{PATCH_SIZE_PX} pixels "
            f"({PATCH_SIZE_PX * 10} m x {PATCH_SIZE_PX * 10} m) are required.", height=h, width=w)
    top, left = (h - PATCH_SIZE_PX) // 2, (w - PATCH_SIZE_PX) // 2
    cropped = (h, w) != (PATCH_SIZE_PX, PATCH_SIZE_PX)
    if cropped:
        assumptions.append(f"{h}x{w} px image centre-cropped to {PATCH_SIZE_PX}x{PATCH_SIZE_PX}")
    stack = np.stack([a[top:top + PATCH_SIZE_PX, left:left + PATCH_SIZE_PX] for a in prep])
    if modality == "s1":
        for k, b in enumerate(names):
            lo, hi = CLIP_RANGE_DB[b]
            stack[k] = np.clip(stack[k], lo, hi)
        out = stack.astype(np.float16).astype(np.float32)          # same rounding as the float16 cache
    else:
        out = np.clip(np.rint(stack), 0, 65535).astype(np.uint16)

    finest = int(np.argmin(pixel_ms))
    fr = singles[finest]
    centre = centre_to_lat_lon(fr)
    if centre is None:
        assumptions.append("no CRS / geotransform: location unknown, same-location and distance filters are skipped")
    return ParsedUpload(
        modality=modality, bands=names, array=out, assumptions=assumptions, checks=checks,
        original_shape=(int(fr.data.shape[1]), int(fr.data.shape[2])), pixel_size_m=float(pixel_ms[finest]),
        cropped=cropped, centre_lat_lon=centre,
    )
