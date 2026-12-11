#!/usr/bin/env python3
"""
6e_HurdatParse.py

Parse HURDAT2 Atlantic file -> track table + US landfall events.
HURDAT2 format:
  header: AL012005, NAME, n_entries
  entry:  YYYYMMDD, HHMM, [record_id], status, lat, lon, wind_kt, pressure_mb, ...

Landfall heuristic (documented): first track point (in chronological order)
inside the continental US bounding box (lon -106..-60, lat 24..50) that is
preceded by a point outside it; storms forming inside the box are excluded
from the landfall catalog. Honest simplification: no coastline mask.

Outputs:
- data/intermediate/hurdat_tracks.parquet
- data/intermediate/hurdat_landfalls.parquet
Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

rows = []
with open(f"{RAW}/hurdat2_atlantic.txt") as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    parts = lines[i].strip().split(",")
    if len(parts) >= 3 and parts[0].strip().startswith(("AL", "EP")):
        sid = parts[0].strip()
        name = parts[1].strip()
        n_entries = int(parts[2].strip())
        i += 1
        for j in range(n_entries):
            if i >= len(lines):
                break
            e = lines[i].strip().split(",")
            if len(e) >= 7:
                date = e[0].strip()
                hhmm = e[1].strip()
                status = e[3].strip()
                try:
                    lat = float(e[4].strip().rstrip("N").rstrip("S"))
                    lon = float(e[5].strip().rstrip("E").rstrip("W"))
                    if e[4].strip().endswith("S"):
                        lat = -lat
                    if e[5].strip().endswith("W"):
                        lon = -lon
                    wind = float(e[6].strip())
                    pres = float(e[7].strip()) if len(e) > 7 and e[7].strip() not in ("", "-999") else None
                except (ValueError, IndexError):
                    i += 1
                    continue
                rows.append(dict(
                    storm_id=sid, name=name,
                    year=int(date[:4]), month=int(date[4:6]), day=int(date[6:8]),
                    hour=int(hhmm[:2]), minute=int(hhmm[2:4]), status=status,
                    lat=lat, lon=lon, wind_kt=wind, pressure_mb=pres,
                ))
            i += 1
    else:
        i += 1

print(f"track points: {len(rows):,}")
import pandas as pd
tr = pd.DataFrame(rows)
con.register("tr", tr)
con.execute(f"COPY tr TO '{INT}/hurdat_tracks.parquet' (FORMAT PARQUET)")

# landfalls: first entry into US box from outside (chronological within storm)
con.execute(f"""
CREATE OR REPLACE TABLE trk AS
SELECT *, make_date(year, month, day) + INTERVAL (hour) HOUR + INTERVAL (minute) MINUTE AS ts
FROM read_parquet('{INT}/hurdat_tracks.parquet')
WHERE year BETWEEN 1990 AND 2024 AND status <> ''
""")
con.execute(f"""
CREATE OR REPLACE TABLE pos AS
SELECT *, ROW_NUMBER() OVER (PARTITION BY storm_id ORDER BY ts) AS rn,
       CASE WHEN lon BETWEEN -106 AND -60 AND lat BETWEEN 24 AND 50 THEN 1 ELSE 0 END AS in_us
FROM trk
""")
con.execute(f"""
CREATE OR REPLACE TABLE land AS
SELECT p.storm_id, p.name, p.ts, p.lat, p.lon, p.wind_kt, p.pressure_mb, p.status
FROM pos p
WHERE p.in_us = 1
  AND EXISTS (SELECT 1 FROM pos r WHERE r.storm_id = p.storm_id AND r.rn < p.rn AND r.in_us = 0)
""")
n_lf = con.execute("SELECT COUNT(*) FROM land").fetchone()[0]
n_st = con.execute("SELECT COUNT(DISTINCT storm_id) FROM land").fetchone()[0]
print(f"US entries (1990-2024, box heuristic): {n_lf} entries from {n_st} storms")
con.execute(f"COPY land TO '{INT}/hurdat_landfalls.parquet' (FORMAT PARQUET)")

print("\nlandfalls by year (top 12):")
for r in con.execute("""
SELECT year(ts) y, COUNT(*) n FROM land GROUP BY 1 ORDER BY 2 DESC LIMIT 12
""").fetchall():
    print(f"  {r[0]}: {r[1]}")

print("\nsample landfalls:")
for r in con.execute("""
SELECT storm_id, name, ts, wind_kt, pressure_mb FROM land
ORDER BY ts DESC LIMIT 10
""").fetchall():
    print(f"  {r[0]} {r[1]}: {r[2]} wind {r[3]}kt pres {r[4]}mb")
print("DONE")
