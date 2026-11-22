"""Extract the BEN-GE-8K zip to a local disk for fast reads (source zip is only read).

Reproduces the Drive layout, including the two Sentinel-1 patches that the zip stores
nested inside other patch folders: they are copied up to sentinel-1/<id>/ (the nested
copies are left in place, matching the audited Drive state).

Usage: python scripts/extract_dataset.py <zip_path> <dest_dir>
"""
import shutil
import sys
import time
import zipfile
from pathlib import Path

NESTED = {
    "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_68_45": "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49",
    "S1A_IW_GRDH_1SDV_20170617T064659_29UPU_55_8": "S1A_IW_GRDH_1SDV_20170617T064659_29UPU_44_6",
}


def main(zip_path: str, dest: str) -> None:
    dest_p = Path(dest)
    dest_p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        for i, m in enumerate(members, 1):
            target = dest_p / m.filename
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == m.file_size:
                continue  # resumable
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if i % 10000 == 0:
                print(f"{i}/{len(members)} files, {time.time() - t0:.0f}s", flush=True)
    s1 = dest_p / "ben-ge-8k" / "sentinel-1"
    for pid, parent in NESTED.items():
        src_dir, dst_dir = s1 / parent / pid, s1 / pid
        dst_dir.mkdir(exist_ok=True)
        for f in src_dir.iterdir():
            if f.is_file() and not (dst_dir / f.name).exists():
                shutil.copy2(f, dst_dir / f.name)
    n_s1 = sum(1 for p in s1.iterdir() if p.is_dir())
    n_s2 = sum(1 for p in (dest_p / "ben-ge-8k" / "sentinel-2").iterdir() if p.is_dir())
    print(f"DONE in {time.time() - t0:.0f}s; s1 folders={n_s1} s2 folders={n_s2}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
