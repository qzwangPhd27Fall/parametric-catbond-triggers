#!/usr/bin/env python3
"""
6c_InspectStorm.py

Inspect Storm Events details files: schema, event types, geography fields.
Read-only.
"""
import duckdb

SE = "/Volumes/UIBE-tran/NFIP_tail/data/raw/stormevents"
con = duckdb.connect()

cols = con.execute(f"""
DESCRIBE SELECT * FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz')
""").fetchall()
print("columns:")
for r in cols:
    print(f"  {r[0]} [{r[1]}]")

n = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz')").fetchone()[0]
print(f"\n2017 rows: {n:,}")

print("\nevent types (2017):")
for r in con.execute(f"""
SELECT EVENT_TYPE, COUNT(*) n FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz')
GROUP BY 1 ORDER BY 2 DESC LIMIT 20
""").fetchall():
    print(f"  {r[0]}: {r[1]:,}")

print("\nkey field coverage (2017):")
r = con.execute(f"""
SELECT
  COUNT(*) FILTER (WHERE CZ_FIPS IS NOT NULL) AS has_fips,
  COUNT(*) FILTER (WHERE BEGIN_DATE_TIME IS NOT NULL) AS has_begin,
  COUNT(*) FILTER (WHERE DAMAGE_PROPERTY IS NOT NULL AND DAMAGE_PROPERTY <> '') AS has_dmg,
  COUNT(*) AS tot
FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz')
""").fetchone()
print(f"  CZ_FIPS: {r[0]:,}/{r[3]:,} | BEGIN: {r[1]:,} | DAMAGE: {r[2]:,}")

print("\nsample rows:")
for r in con.execute(f"""
SELECT EVENT_TYPE, BEGIN_DATE_TIME, CZ_FIPS, CZ_NAME, DAMAGE_PROPERTY, DAMAGE_PROPERTY_CROPS
FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz') LIMIT 5
""").fetchall():
    print("  ", r)

# check CZ_TYPE (county vs zone)
print("\nCZ_TYPE distribution (2017):")
for r in con.execute(f"""
SELECT CZ_TYPE, COUNT(*) n FROM read_csv_auto('{SE}/StormEvents_details-ftp_v1.0_d2017_c20261119.csv.gz')
GROUP BY 1 ORDER BY 2 DESC LIMIT 6
""").fetchall():
    print(f"  {r[0]}: {r[1]:,}")
print("DONE")
