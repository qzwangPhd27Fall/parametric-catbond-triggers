#!/usr/bin/env python3
"""
6k1_PrepEventTable.py — Topic 2 event master table

Per cascade event (claims>0): anchor wind/pressure, name+year,
spatial decay curve (cumulative claim share at 0/50/100/200/300/500/800 km),
high-SVI claim totals (event window), county TIV-weighted hazard index
(with FIXED county FIPS master_county_year).

Outputs: data/intermediate/topic2_event_table.parquet
"""
import duckdb
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev = ev[ev.paid_total > 0].reset_index(drop=True)
ev["t0"] = pd.to_datetime(ev.t0)
ev["year"] = ev.t0.dt.year
ev["name_yr"] = ev["name"] + " (" + ev["year"].astype(str) + ")"
n = len(ev)
print(f"cascade events with claims: {n}")
print("SANDY pressure:", ev.loc[ev.name == "SANDY", ["name_yr", "wind_kt", "pressure_mb"]].to_dict("records"))
print("pressure non-null:", int(ev.pressure_mb.notna().sum()), f"/{n}")

# ---- county centroids from claims lat/lon ----
cent = con.execute(f"""
SELECT countyCode, AVG(latitude) AS lat, AVG(longitude) AS lon
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE countyCode IS NOT NULL AND latitude BETWEEN 20 AND 52 AND longitude BETWEEN -125 AND -65
GROUP BY countyCode
""").fetchdf()
cent["county_fips"] = cent.countyCode.astype(str).str.zfill(5)
cent = cent.dropna(subset=["lat", "lon"])
cent_map = dict(zip(cent.county_fips, zip(cent.lat, cent.lon)))
print(f"county centroids: {len(cent_map)}")

# ---- county-day claims ----
cd = con.execute(f"SELECT * FROM read_parquet('{INT}/claims_county_day.parquet')").fetchdf()
cd["county_fips"] = cd.county_fips.astype(str).str.zfill(5)
cd["dateOfLoss"] = pd.to_datetime(cd.dateOfLoss)
cd = cd.sort_values("dateOfLoss").reset_index(drop=True)
cd_dates = cd.dateOfLoss.values

# ---- SVI ----
svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
cd = cd.merge(svi, on="county_fips", how="left")
cd["hi_paid"] = cd.paid_total.where(cd.svi >= 0.75, 0.0).astype(float)

# ---- county TIV (fixed) ----
tiv = con.execute(f"""
SELECT county_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_county_year.parquet')
WHERE year = 2024
""").fetchdf()
tiv["county_fips"] = tiv.county_fips.astype(str).str.zfill(5)
tiv_map = dict(zip(tiv.county_fips, tiv.tiv))
TIV_TOT = float(tiv.tiv.sum())

# ---- storm events (county-day hazards) ----
se = con.execute(f"SELECT * FROM read_parquet('{INT}/storm_events_county_day.parquet')").fetchdf()
se["county_fips"] = se.county_fips.astype(str).str.zfill(5)
se["event_date"] = pd.to_datetime(se.event_date)
WGT = {"Flash Flood": 1.0, "Thunderstorm Wind": 0.5, "Tornado": 3.0}
se["w"] = se.event_type.map(WGT).fillna(0.5)
se["hw"] = se.n_events * se.w

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

BANDS = [0, 50, 100, 200, 300, 500, 800]
decay_cols = [f"share_le_{b}" for b in BANDS]
rows = []
for i, r in ev.iterrows():
    lo = np.searchsorted(cd_dates, np.datetime64(r.t0))
    hi = np.searchsorted(cd_dates, np.datetime64(r.t0 + pd.Timedelta(days=7)), side="right")
    w = cd.iloc[lo:hi]
    tot = float(w.paid_total.sum())
    hi_paid = float(w.hi_paid.sum())
    # distances
    lats = np.array([cent_map.get(c, (np.nan, np.nan))[0] for c in w.county_fips])
    lons = np.array([cent_map.get(c, (np.nan, np.nan))[1] for c in w.county_fips])
    ok = ~np.isnan(lats)
    dist = np.full(len(w), np.inf)
    dist[ok] = haversine(r.anchor_lat, r.anchor_lon, lats[ok], lons[ok])
    share = {}
    for b in BANDS:
        share[f"share_le_{b}"] = float(w.paid_total[dist <= b].sum() / tot) if tot > 0 else np.nan
    # exposure-weighted hazard index
    m = se[(se.event_date >= r.t0) & (se.event_date <= r.t0 + pd.Timedelta(days=7))]
    iexp = 0.0
    if len(m):
        m = m[m.county_fips.isin(tiv_map)]
        if len(m):
            iexp = float(sum(tiv_map[c] * h for c, h in zip(m.county_fips, m.hw)) / TIV_TOT)
    rows.append(dict(storm_id=r.storm_id, name=r["name"], name_yr=r.name_yr, year=int(r.year),
                     t0=r.t0, anchor_lat=r.anchor_lat, anchor_lon=r.anchor_lon,
                     wind_kt=float(r.wind_kt), pressure_mb=float(r.pressure_mb) if pd.notna(r.pressure_mb) else np.nan,
                     paid_total=float(r.paid_total), n_tornado=int(r.n_tornado),
                     n_flash=int(r.n_flash), n_thunderwind=int(r.n_thunderwind),
                     hi_paid=hi_paid, iexp=iexp, **share))

out = pd.DataFrame(rows)
out.to_parquet(f"{INT}/topic2_event_table.parquet")
print("\nevent table written:", out.shape)
print(out[["name_yr", "wind_kt", "pressure_mb", "paid_total", "share_le_200"]].head(8).to_string())
print("\nshare_le_200 mean:", out.share_le_200.mean().round(3), "median:", out.share_le_200.median().round(3))
print("DONE")
