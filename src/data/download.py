"""Download the Scholten, Zendle and Walker (2020) data from OSF into ``data/raw/``.

The dataset is public (OSF project 8bfyj, DOI 10.17605/OSF.IO/8BFYJ), so it is
fetched rather than committed: each raw part is over GitHub's 100 MB file limit.
Every file is pinned to the md5 checksum OSF reports, so a changed or corrupted
download is refused rather than analysed. Files already present with the right
checksum are skipped.

Usage:
    python -m src.data.download
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOAD = "https://osf.io/download/{guid}/"

# name: (OSF file guid, md5), as listed by https://api.osf.io/v2/nodes/8bfyj/files/osfstorage/
FILES = {
    "raw_data_part_1.csv": ("d73hk", "5816a503285a2cb41674496bb75101ef"),
    "raw_data_part_2.csv": ("mnez3", "9cbe6bc6a76c3acc3755bb2916eafb5a"),
    "raw_data_part_3.csv": ("4n7sw", "93f98306060e3cc9866523eb3d2aa1e8"),
    "raw_data_part_4.csv": ("tr4xs", "29f9f7d7c3d60f32f3e60db3f9ecd913"),
    "raw_data_part_5.csv": ("tqau4", "2795e98cd79d29d871021b50059f0e24"),
    "raw_data_part_6.csv": ("z5ybx", "a0afe7764fef9a2f75e737a6769fcc58"),
    "raw_data_part_7.csv": ("kbu83", "d6150bddbf7a0b3888a35c2a8ec70f18"),
    # The authors' per-player measures and analysis notebook (reference only).
    "measures_table.csv": ("25vcj", "6e95b8eff2f65b13502d8b77a71e0c38"),
    "scholten2020.ipynb": ("7xa6d", "507a73f9209649b9afafca830cd4f69a"),
}
CHUNK = 1 << 20


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str, guid: str, expected: str, out_dir: Path = RAW_DIR) -> str:
    """Download one file to ``out_dir`` unless it is already there intact.
    Returns "kept" or "downloaded"; raises if the checksum does not match."""
    path = out_dir / name
    if path.exists() and md5(path) == expected:
        return "kept"
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(DOWNLOAD.format(guid=guid), timeout=120) as resp, open(part, "wb") as f:
        for block in iter(lambda: resp.read(CHUNK), b""):
            f.write(block)
    got = md5(part)
    if got != expected:
        part.unlink()
        raise ValueError(f"{name}: md5 {got}, expected {expected}")
    part.replace(path)
    return "downloaded"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, (guid, expected) in FILES.items():
        print(f"{name}: {fetch(name, guid, expected)}")


if __name__ == "__main__":
    main()
