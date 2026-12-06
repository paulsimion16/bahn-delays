"""Download monthly parquet files from the piebro/deutsche-bahn-data dataset on Hugging Face.

Usage: uv run python src/download_data.py 2026-09 2026-10 2026-11
Files land in data/raw/ (gitignored, ~350 MB each). Existing files are skipped.
"""
import sys
import urllib.request

from bahn_delays.db import ROOT

BASE = "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/monthly_processed_data"
months = sys.argv[1:] or ["2026-09", "2026-10", "2026-11"]
out = ROOT / "data/raw"
out.mkdir(parents=True, exist_ok=True)
for m in months:
    path = out / f"data-{m}.parquet"
    if path.exists() and path.stat().st_size > 0:
        print(f"{path.name} already there")
        continue
    print(f"downloading {path.name} ...", flush=True)
    urllib.request.urlretrieve(f"{BASE}/data-{m}.parquet", path)
    print(f"  {path.stat().st_size / 1e6:.0f} MB")
