#!/usr/bin/env python3
"""
6a_FetchStormData.py — Topic 2 data acquisition.

1. HURDAT2 Atlantic hurricane tracks (nhc.noaa.gov, ~5MB)
2. NOAA Storm Events Database detail files 1990-2024 (ncei.noaa.gov, csv.gz)
   - resume-capable: skip files already downloaded with plausible size

Outputs:
- data/raw/hurdat2_atlantic.txt
- data/raw/stormevents/StormEvents_details_YYYY.csv.gz
Date: 2026-12-11
"""
import os
import re
import urllib.request

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
SE_DIR = f"{RAW}/stormevents"
os.makedirs(SE_DIR, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

def fetch(url, dest, timeout=600):
    if os.path.exists(dest) and os.path.getsize(dest) > 100000:
        print(f"  skip (exists): {os.path.basename(dest)}")
        return
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    print(f"  saved {os.path.getsize(dest):,} bytes: {os.path.basename(dest)}")

# ---- 1. HURDAT2 ----
print("=== HURDAT2 ===")
try:
    fetch("https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2024-050125.txt",
          f"{RAW}/hurdat2_atlantic.txt")
except Exception as e:
    print("HURDAT2 failed:", e)

# ---- 2. Storm Events index ----
print("\n=== Storm Events index ===")
req = urllib.request.Request(
    "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/", headers=UA)
with urllib.request.urlopen(req, timeout=120) as r:
    idx = r.read().decode("utf-8", "ignore")
files = sorted(set(re.findall(r'href="([^"]*StormEvents_details-ftp_v1\.0_d\d+_c\d+\.csv\.gz)"', idx)))
print(f"detail files on server: {len(files)}")
by_year = {}
for f in files:
    y = int(re.search(r'_d(\d{4})_', f).group(1))
    by_year.setdefault(y, []).append(f)

print("\n=== download 1990-2024 ===")
n_done = 0
for y in range(1990, 2025):
    if y not in by_year:
        print(f"  {y}: no file on server")
        continue
    # prefer the latest revision
    f = sorted(by_year[y])[-1]
    url = f"https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/{f}"
    try:
        fetch(url, f"{SE_DIR}/{f}")
        n_done += 1
    except Exception as e:
        print(f"  {y} failed: {e}")

print(f"\nDONE: {n_done}/35 years attempted")
