#!/usr/bin/env python3
"""
6d_StormEventsClean.py

Aggregate Storm Events 1990-2024 -> county-day convective event table.
- CZ_TYPE='C' (county records), CZ_FIPS 5-digit
- event classes of interest for cascades
- damage parsing ("500.00K" / "1.2M" -> dollars)

Output: data/intermediate/storm_events_county_day.parquet
Date: 2026-12-11
"""
import duckdb
import glob
import os

SE = "/Volumes/UIBE-tran/NFIP_tail/data/raw/stormevents"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
files = sorted(glob.glob(f"{SE}/StormEvents_details-ftp_v1.0_d*.csv.gz"))
print(f"files: {len(files)}")

con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

# glob read all years, filter, aggregate
from_list = ("read_csv_auto([" + ", ".join(f"'{f}'" for f in files)
             + "], filename=true, strict_mode=false, ignore_errors=true)")
con.execute(f"""
CREATE OR REPLACE TABLE se AS
SELECT
  LPAD(CAST(STATE_FIPS AS VARCHAR),2,'0') || LPAD(CAST(CZ_FIPS AS VARCHAR),3,'0') AS county_fips,
  YEAR,
  EVENT_TYPE,
  strptime(BEGIN_DATE_TIME, '%d-%b-%y %H:%M:%S')::DATE AS event_date,
  COALESCE(
  CASE
    WHEN NULLIF(DAMAGE_PROPERTY,'') IS NULL THEN NULL
    WHEN DAMAGE_PROPERTY LIKE '%K' THEN TRY_CAST(REPLACE(REPLACE(DAMAGE_PROPERTY,'K',''),'$','') AS DOUBLE)*1000
    WHEN DAMAGE_PROPERTY LIKE '%M' THEN TRY_CAST(REPLACE(REPLACE(DAMAGE_PROPERTY,'M',''),'$','') AS DOUBLE)*1000000
    WHEN DAMAGE_PROPERTY LIKE '%B' THEN TRY_CAST(REPLACE(REPLACE(DAMAGE_PROPERTY,'B',''),'$','') AS DOUBLE)*1e9
    ELSE TRY_CAST(NULLIF(DAMAGE_PROPERTY,'') AS DOUBLE)
  END, 0) AS damage_prop
FROM {from_list}
WHERE CZ_TYPE = 'C'
  AND CZ_FIPS IS NOT NULL
  AND EVENT_TYPE IN ('Thunderstorm Wind','Hail','Tornado','Flash Flood','Flood',
                     'Heavy Rain','High Wind','Marine Thunderstorm Wind','Waterspout',
                     'Tropical Storm','Hurricane','Hurricane (Typhoon)','Storm Surge/Tide')
""")
n = con.execute("SELECT COUNT(*) FROM se").fetchone()[0]
print(f"rows: {n:,}")

con.execute(f"""
CREATE OR REPLACE TABLE se_day AS
SELECT county_fips, event_date, EVENT_TYPE AS event_type,
       COUNT(*) AS n_events,
       SUM(damage_prop) AS damage_prop
FROM se GROUP BY 1,2,3
""")
n2 = con.execute("SELECT COUNT(*) FROM se_day").fetchone()[0]
con.execute(f"COPY se_day TO '{INT}/storm_events_county_day.parquet' (FORMAT PARQUET)")
print(f"county-day-event rows: {n2:,}")

print("\nsanity: hurricane-related storm events by year (top 8):")
for r in con.execute("""
SELECT YEAR, COUNT(*) n, ROUND(SUM(damage_prop)/1e9,1) dmg_bn
FROM se WHERE EVENT_TYPE IN ('Tropical Storm','Hurricane','Hurricane (Typhoon)','Storm Surge/Tide')
GROUP BY 1 ORDER BY 3 DESC LIMIT 8
""").fetchall():
    print(f"  {r[0]}: {r[1]:,} events | ${r[2]}B")

print("\ntotal convective damage 1990-2024:")
r = con.execute("SELECT ROUND(SUM(damage_prop)/1e9,1) FROM se").fetchone()
print(f"  ${r[0]}B")
print("DONE")
