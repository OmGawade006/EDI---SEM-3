"""Download pretrained CROMA weights into <repo>/models/croma/ and print sha256 + size.

Primary source: Hugging Face ``antofuller/CROMA`` (official). Fallback: ``torchgeo/croma`` (mirror).
Uses ``huggingface_hub`` when installed; otherwise falls back to a plain HTTPS download of the
public ``resolve/main`` URL (resumable via a ``.part`` file). The file is never executed; it is
only ever loaded with ``torch.load(..., weights_only=True)``.

    python scripts/download_weights.py                # CROMA_base.pt
    python scripts/download_weights.py --size large   # CROMA_large.pt (about 3x bigger)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import _common  # noqa: F401  (makes ``app`` importable)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "models" / "croma"
REPOS = ("antofuller/CROMA", "torchgeo/croma")
# Mirror file names differ slightly; tried in order per repo.
FILENAMES = {"base": ("CROMA_base.pt", "CROMA_base.pth"), "large": ("CROMA_large.pt", "CROMA_large.pth")}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download_urllib(repo: str, filename: str, dest: Path) -> None:
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "edi-retrieval-download/1.0"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if (have and resp.status == 206) else "wb"
        total = int(resp.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
        done = have if mode == "ab" else 0
        with open(part, mode) as out:
            while block := resp.read(1 << 20):
                out.write(block)
                done += len(block)
                if total:
                    print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.replace(dest)


def fetch(size: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"CROMA_{size}.pt"
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"already present: {dest}")
        return dest
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None
    errors: list[str] = []
    for repo in REPOS:
        for name in FILENAMES[size]:
            try:
                print(f"downloading {repo}/{name} ...")
                if hf_hub_download is not None:
                    got = Path(hf_hub_download(repo_id=repo, filename=name, local_dir=str(out_dir)))
                    if got != dest:
                        shutil.copyfile(got, dest)
                else:
                    _download_urllib(repo, name, dest)
                return dest
            except Exception as exc:  # try the next candidate
                errors.append(f"{repo}/{name}: {type(exc).__name__}: {exc}")
    sys.exit("all download attempts failed:\n  " + "\n  ".join(errors))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=("base", "large"), default="base")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    path = fetch(args.size, args.out_dir)
    print({"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})


if __name__ == "__main__":
    main()
