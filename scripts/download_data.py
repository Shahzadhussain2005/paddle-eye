"""Download OpenTTGames files (CC BY-NC-SA 4.0, non-commercial use only).

    python scripts/download_data.py              # test_2 only (about 225 MB)
    python scripts/download_data.py test_1 game_4
    python scripts/download_data.py test_1 --dry-run

Files go to data/raw/<name>.mp4 and data/annotations/<name>/. Partial downloads
resume. Nothing is downloaded unless everything requested fits on disk with
--reserve-gb left over.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://lab.osai.ai/datasets/openttgames/data"
NAMES = [f"game_{i}" for i in range(1, 6)] + [f"test_{i}" for i in range(1, 8)]
DATA = Path(__file__).resolve().parents[1] / "data"
CHUNK = 1 << 20


def remote_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url: str, dest: Path, size: int) -> None:
    if dest.exists() and dest.stat().st_size == size:
        print(f"{dest.name}: already downloaded")
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            resumed = have and r.status == 206
            done = have if resumed else 0
            shown = -1
            with open(part, "ab" if resumed else "wb") as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    done += len(chunk)
                    if (pct := done * 100 // size) // 10 != shown:
                        shown = pct // 10
                        print(f"{dest.name}: {pct}%", flush=True)
    if part.stat().st_size != size:
        raise OSError(f"{dest.name}: got {part.stat().st_size} of {size} bytes; run again to resume")
    part.replace(dest)


def extract(archive: Path, dest: Path) -> None:
    """Extract, refusing any member that would land outside dest."""
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in {archive.name}: {member}")
        z.extractall(root)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", default=["test_2"], help="e.g. test_2 game_1 (default: test_2)")
    p.add_argument("--reserve-gb", type=float, default=10, help="free space to keep (default: 10)")
    p.add_argument("--dry-run", action="store_true", help="only report sizes and free space")
    a = p.parse_args()
    if bad := [n for n in a.names if n not in NAMES]:
        p.error(f"unknown: {', '.join(bad)}. Choose from {', '.join(NAMES)}")

    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    jobs = []
    needed = 0
    for name in dict.fromkeys(a.names):
        for ext in ("zip", "mp4"):
            url, dest = f"{BASE_URL}/{name}.{ext}", raw / f"{name}.{ext}"
            size = remote_size(url)
            jobs.append((url, dest, size))
            if not (dest.exists() and dest.stat().st_size == size):
                part = dest.with_name(dest.name + ".part")
                needed += max(0, size - (part.stat().st_size if part.exists() else 0))
    free = shutil.disk_usage(DATA).free
    print(f"To download: {needed / 1e9:.2f} GB. Free: {free / 1e9:.1f} GB.")
    if needed + a.reserve_gb * 1e9 > free:
        print(f"Not enough space (keeping {a.reserve_gb} GB in reserve).", file=sys.stderr)
        return 1
    if a.dry_run:
        return 0
    for url, dest, size in jobs:
        download(url, dest, size)
        if dest.suffix == ".zip":
            extract(dest, DATA / "annotations" / dest.stem)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
