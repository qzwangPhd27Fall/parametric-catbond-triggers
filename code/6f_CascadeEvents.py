#!/usr/bin/env python3
"""
6f_CascadeEvents.py (v3 — vectorized corridor computation)

Cascade events: for each US-landfalling Atlantic storm 1990-2024,
choose the US entry anchoring the maximal NFIP claims in its +7d window,
then characterize the cascade (multi-entry storms handled).

Vectorized: county-centroid vs track-point distance matrix per entry.
"""
import duckdb
import numpy as np
import pandas as pd

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

cent = con.execute(f"""
SELECT LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips, AVG(latitude) AS lat, AVG(longitude) AS lon
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE latitude IS NOT NULL AND longitude IS NOT NULL
  AND latitude BETWEEN 20 AND 52 AND longitude BETWEEN -125 AND -60
GROUP BY 1
""").fetchdf()
cent_fips = cent.fips.tolist()
C = np.column_stack([cent.lat.values, cent.lon.values])  # N x 2
N = len(cent_fips)

tracks = con.execute(f"SELECT * FROM read_parquet('{INT}/hurdat_tracks.parquet')").fetchdf()
entries = con.execute(f"SELECT * FROM read_parquet('{INT}/hurdat_landfalls.parquet')").fetchdf()
claims = con.execute(f"SELECT * FROM read_parquet('{INT}/claims_county_day.parquet')").fetchdf()
sev = con.execute(f"SELECT * FROM read_parquet('{INT}/storm_events_county_day.parquet')").fetchdf()
sev = sev[sev.county_fips.isin(cent_fips)]

def min_dist_km(trk_lat, trk_lon):
    """N x T haversine-approx in km; returns min distance per county."""
    dlat = C[:, 0:1] - np.asarray(trk_lat)[None, :]
    dlon = (C[:, 1:2] - np.asarray(trk_lon)[None, :]) * np.cos(np.radians(C[:, 0:1]))
    d = np.hypot(dlat, dlon) * 111.0
    return d.min(axis=1)

def window_paid(corridor, t0d):
    t1 = t0d + pd.Timedelta(days=7)
    cl = claims[claims.county_fips.isin(corridor) &
                (claims.dateOfLoss >= t0d) & (claims.dateOfLoss <= t1)]
    return cl, cl.paid_total.sum()

rows = []
storms = sorted(entries.storm_id.unique())
print(f"storms with US entries: {len(storms)}")
for sid in storms:
    name = entries[entries.storm_id == sid].name.iloc[0]
    trk = tracks[tracks.storm_id == sid]
    trk_ts = pd.to_datetime(dict(year=trk.year, month=trk.month, day=trk.day,
                                 hour=trk.hour, minute=trk.minute))
    # anchor = track point inside US box with maximum wind (landfall proxy)
    in_box = (trk.lon.between(-106, -60)) & (trk.lat.between(24, 50))
    trk_in = trk[in_box]
    if len(trk_in) == 0:
        continue
    am = trk_in.loc[trk_in.wind_kt.idxmax()]
    t0 = pd.Timestamp(year=int(am.year), month=int(am.month), day=int(am.day),
                      hour=int(am.hour), minute=int(am.minute))
    t1 = t0 + pd.Timedelta(days=7)
    w = (trk_ts >= t0) & (trk_ts <= t1)
    if not w.any():
        continue
    dmin = min_dist_km(trk.lat.values[w], trk.lon.values[w])
    corr_idx = np.where(dmin <= 200)[0]
    corridor = [cent_fips[i] for i in corr_idx]
    if not corridor:
        continue
    e_lat, e_lon, e_wind, e_pres = am.lat, am.lon, am.wind_kt, am.pressure_mb
    t0d = pd.Timestamp(t0.date())
    cl, paid_total = window_paid(corridor, t0d)
    # distance bands of paid claims from the anchor point
    d_anchor = min_dist_km(np.array([e_lat]), np.array([e_lon]))
    dist_map = {cent_fips[i]: d_anchor[i] for i in corr_idx}
    cl2 = cl.copy()
    cl2["dist"] = cl2.county_fips.map(dist_map)
    bands = {}
    for lo, hi in [(0, 100), (100, 200), (200, 400), (400, 1e9)]:
        bands[f"paid_{lo}_{hi if hi < 1e9 else 'plus'}"] = cl2[
            (cl2.dist >= lo) & (cl2.dist < hi)].paid_total.sum()
    paid_far = bands["paid_200_400"] + bands["paid_400_plus"]
    t1d = t0d + pd.Timedelta(days=7)
    sv = sev[sev.county_fips.isin(corridor) &
             (sev.event_date >= t0d) & (sev.event_date <= t1d)]
    rows.append(dict(
        storm_id=sid, name=name, t0=t0, anchor_lat=e_lat, anchor_lon=e_lon,
        wind_kt=e_wind, pressure_mb=e_pres,
        n_corridor=len(corridor),
        paid_total=paid_total,
        paid_0_100=bands["paid_0_100"], paid_100_200=bands["paid_100_200"],
        paid_200_400=bands["paid_200_400"], paid_400_plus=bands["paid_400_plus"],
        share_beyond_200km=(paid_far / paid_total) if paid_total > 0 else 0.0,
        n_tornado=sv[sv.event_type == "Tornado"].n_events.sum(),
        n_thunderwind=sv[sv.event_type == "Thunderstorm Wind"].n_events.sum(),
        n_flash=sv[sv.event_type.isin(["Flash Flood", "Flood"])].n_events.sum(),
        sev_damage=sv.damage_prop.sum(),
    ))

cat = pd.DataFrame(rows)
cat.to_parquet(f"{INT}/cascade_events.parquet")
print(f"cascade events: {len(cat)}")

big = cat[cat.paid_total > 50e6].sort_values("paid_total", ascending=False)
print(f"\nstorms with paid > $50M: {len(big)}")
print(f"mean share beyond 200km: {big.share_beyond_200km.mean():.2%} | median: {big.share_beyond_200km.median():.2%}")
print("\ntop 12 by paid:")
for r in big.head(12).itertuples():
    print(f"  {r.name} ({r.t0.date()}): ${r.paid_total/1e9:.2f}B | >200km {r.share_beyond_200km:.0%} | "
          f"torn {r.n_tornado} | twind {r.n_thunderwind} | flash {r.n_flash} | sev dmg ${r.sev_damage/1e9:.1f}B")
print("\nDONE")
