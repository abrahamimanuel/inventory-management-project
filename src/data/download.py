"""Download the M5 Forecasting Accuracy data (Walmart, CC-BY-4.0) into data/raw/m5/.

Source: the Zenodo mirror https://zenodo.org/records/12636070 (one 48 MB zip, no account
or API key needed). The zip is checked against Zenodo's MD5 checksum, and only the three
CSV files the project uses are extracted.

The data loader calls ``ensure_m5()`` automatically when a raw file is missing, so running
any script is enough. To fetch the data up front:

    python -m src.data.download            # skips the download if the files are present
    python -m src.data.download --force    # download again
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
MD5 = "86f57416a314197f40a17cc6fc60cbb4"
SIZE = 48_009_163
FILES = ("calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv")


def _resolve(m5_dir: str | Path) -> Path:
    return Path(m5_dir) if Path(m5_dir).is_absolute() else ROOT / m5_dir


def _fetch(url: str, dest: Path) -> None:
    """Stream the zip to disk with a simple progress line."""
    req = urllib.request.Request(url, headers={"User-Agent": "m5-inventory-rl/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or SIZE)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            print(f"\r  downloading M5 data: {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_m5(m5_dir: str | Path = "data/raw/m5", force: bool = False) -> Path:
    """Make sure the M5 CSVs exist in ``m5_dir``; download and extract them if not."""
    target = _resolve(m5_dir)
    if not force and all((target / f).exists() for f in FILES):
        return target
    target.mkdir(parents=True, exist_ok=True)
    print(f"M5 data not found in {target}; fetching it from Zenodo (CC-BY-4.0) ...")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "m5.zip"
        try:
            _fetch(URL, zpath)
        except OSError as e:
            raise RuntimeError(
                f"Could not download the M5 data ({e}). Download it by hand from "
                f"https://zenodo.org/records/12636070 or "
                f"https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and put "
                f"{', '.join(FILES)} in {target}") from e
        if _md5(zpath) != MD5:
            raise RuntimeError("The downloaded M5 zip failed its checksum; please run the command again.")
        with zipfile.ZipFile(zpath) as z:
            # match by file name only and write to fixed paths, so no archive path is trusted
            members = {Path(n).name: n for n in z.namelist() if Path(n).name in FILES}
            missing = [f for f in FILES if f not in members]
            if missing:
                raise RuntimeError(f"The M5 zip does not contain {missing}")
            for name in FILES:
                with z.open(members[name]) as src, open(target / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"M5 data ready in {target}")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="data/raw/m5", help="target folder (default: data/raw/m5)")
    ap.add_argument("--force", action="store_true", help="download again even if the files exist")
    args = ap.parse_args()
    ensure_m5(args.dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
