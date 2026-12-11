#!/usr/bin/env python3
"""
6b_CountyDayClaims.py

County-day claims aggregates (finer granularity than county-year, needed for
cascade-event windows). Also county-day storm-event indicators will join here.

Input:  data/raw/NfipClaimsV3.parquet
Output: data/intermediate/claims_county_day.parquet
Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

# state map (majority vote, same as 1a)
con.execute(f"""
CREATE OR REPLACE TABLE fips_state_map AS
SELECT fips, state FROM (
  SELECT
    LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips,
    state,
    COUNT(*) AS n,
    ROW_NUMBER() OVER (PARTITION BY LPAD(CAST(countyCode AS VARCHAR),5,'0')
                       ORDER BY COUNT(*) DESC) AS rn
  FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
  WHERE countyCode IS NOT NULL AND state IS NOT NULL AND state <> ''
  GROUP BY 1,2
) WHERE rn = 1
""")

con.execute(f"""
CREATE OR REPLACE TABLE cday AS
SELECT
  c.fips AS county_fips,
  m.state,
  c.dateOfLoss,
  c.n_claims, c.paid_total
FROM (
  SELECT
    LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips,
    dateOfLoss,
    COUNT(*) AS n_claims,
    SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_total
  FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
  WHERE countyCode IS NOT NULL
    AND dateOfLoss >= DATE '1990-01-01' AND dateOfLoss <= DATE '2024-12-31'
  GROUP BY 1, 2
) c
JOIN fips_state_map m ON c.fips = m.fips
""")
n = con.execute("SELECT COUNT(*) FROM cday").fetchone()[0]
con.execute(f"COPY cday TO '{INT}/claims_county_day.parquet' (FORMAT PARQUET)")
print(f"county-day rows: {n:,}")
s = con.execute("SELECT MIN(dateOfLoss), MAX(dateOfLoss), SUM(paid_total)/1e9 FROM cday").fetchone()
print(f"range: {s[0]} .. {s[1]} | total paid: ${s[2]:.1f}B")
print("DONE")
