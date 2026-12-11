#!/usr/bin/env python3
"""
6t_TrackAttribution.py — spatiotemporal track-band attribution (v2 full)

Replaces the naive 7-day full-US window with:
  d_perp <= R (base 500 km) AND loss date in [t_close - 1d, t_close + 5d],
  unique attribution by minimum d_perp under band overlap.
Also computes d_along, v_e, D_land, TICI, and the loss-release curve.
"""
import duckdb
import numpy as np
import pandas as pd
import json
import sys

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
R_BASE = float(sys.argv[1]) if len(sys.argv) > 1 else 500.0
GAMMA = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
P0 = 1013.0
OUT_PATH = sys.argv[3] if len(sys.argv) > 3 else f"{INT}/topic2_event_table_v2.parquet"
con = duckdb.connect()

def parse_hurdat2(path):
    storms = {}
    with open(path, "r") as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or not ln.startswith("AL"):
            i += 1
            continue
        parts = ln.split(",")
        name = parts[1].strip()
        yr = int(parts[0][4:8])
        npts = int(parts[2].strip())
        pts = []
        for k in range(i + 1, i + 1 + npts):
            d = lines[k].split(",")
            if len(d) < 8:
                continue
            date = d[0].strip()
            yyyy, mm, dd = int(date[:4]), int(date[4:6]), int(date[6:8])
            hh = int(d[1].strip()[:2])
            lat = d[4].strip(); lon = d[5].strip()
            if lat == "" or lon == "" or "N" not in lat:
                continue
            la = float(lat[:-1]) * (1 if lat[-1] == "N" else -1)
            lo = float(lon[:-1]) * (-1 if lon[-1] == "W" else 1)
            pres_raw = d[7].strip()
            pres = float(pres_raw) if pres_raw.lstrip("-").isdigit() else np.nan
            pts.append(dict(t=pd.Timestamp(yyyy, mm, dd, hh), lat=la, lon=lo,
                            pres=pres))
        if pts:
            storms[(name, yr)] = pd.DataFrame(pts)
        i += 1 + npts
    return storms

storms = parse_hurdat2(f"{RAW}/hurdat2_atlantic.txt")
print(f"HURDAT2 storms parsed: {len(storms)}")

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev["t0"] = pd.to_datetime(ev.t0)
print(f"cascade catalog: {len(ev)} events")

# county centroids
cent = con.execute(f"""
SELECT countyCode, AVG(latitude) AS lat, AVG(longitude) AS lon
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE countyCode IS NOT NULL AND latitude BETWEEN 20 AND 52 AND longitude BETWEEN -125 AND -65
GROUP BY countyCode
""").fetchdf()
cent["county_fips"] = cent.countyCode.astype(str).str.zfill(5)
cent = cent.dropna(subset=["lat", "lon"])
C_lat = cent.lat.values; C_lon = cent.lon.values; C_fips = cent.county_fips.values

# county TIV (2024)
tiv = con.execute(f"""
SELECT county_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_county_year.parquet')
WHERE year = 2024
""").fetchdf()
tiv["county_fips"] = tiv.county_fips.astype(str).str.zfill(5)
tiv_map = dict(zip(tiv.county_fips, tiv.tiv))
TIV_arr = np.array([tiv_map.get(c, 0.0) for c in C_fips])

# SVI
svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
svi_map = dict(zip(svi.county_fips, svi.svi))

# county-day claims
cd = con.execute(f"SELECT * FROM read_parquet('{INT}/claims_county_day.parquet')").fetchdf()
cd["county_fips"] = cd.county_fips.astype(str).str.zfill(5)
cd["dateOfLoss"] = pd.to_datetime(cd.dateOfLoss)
cd = cd.sort_values("dateOfLoss").reset_index(drop=True)

def hav_pts(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1); dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def point_seg_dist(clat, clon, a_lat, a_lon, b_lat, b_lon):
    """min haversine distance from point(s) to segment a-b.
    Returns (dist_a, dist_b, d_ab, along_km): along_km = projection distance
    from a (UNclipped; can be negative or > d_ab)."""
    R = 6371.0
    p1 = np.radians(clat); p2 = np.radians(a_lat); p3 = np.radians(b_lat)
    d21 = np.radians(clat - a_lat); d31 = np.radians(clon - a_lon)
    d32 = np.radians(b_lat - a_lat); d33 = np.radians(b_lon - a_lon)
    aa = np.sin(d21 / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(d31 / 2) ** 2
    dist_a = 2 * R * np.arcsin(np.sqrt(np.clip(aa, 0, 1)))
    a2 = np.sin(d32 / 2) ** 2 + np.cos(p2) * np.cos(p3) * np.sin(d33 / 2) ** 2
    d_ab = 2 * R * np.arcsin(np.sqrt(np.clip(a2, 0, 1)))
    a3 = np.sin(np.radians(clat - b_lat) / 2) ** 2 + np.cos(p1) * np.cos(p3) * np.sin(np.radians(clon - b_lon) / 2) ** 2
    dist_b = 2 * R * np.arcsin(np.sqrt(np.clip(a3, 0, 1)))
    along_km = (dist_a ** 2 + d_ab ** 2 - dist_b ** 2) / (2 * d_ab + 1e-9)
    return dist_a, dist_b, d_ab, along_km

rows = []
assignments = []  # (county_fips, dateOfLoss, storm_id, d_perp)
tici_rows = {}
cnt = dict(no_track=0, short_pre=0, short_post=0, no_band=0, no_claims=0)
for _, e in ev.iterrows():
    key = (e["name"], int(e.t0.year))
    tr = storms.get(key)
    if tr is None or len(tr) < 2:
        cnt["no_track"] += 1
        continue
    tr = tr[tr.t >= e.t0].reset_index(drop=True)
    if len(tr) < 2:
        cnt["short_pre"] += 1
        continue
    # cap track at 7 days post landfall
    tr = tr[tr.t <= e.t0 + pd.Timedelta(days=7)].reset_index(drop=True)
    if len(tr) < 2:
        cnt["short_post"] += 1
        continue
    T_lat = tr.lat.values; T_lon = tr.lon.values; T_t = tr.t.values; T_p = tr.pres.values
    npts = len(T_lat)
    # point-to-polyline: min over segments (unclipped projection)
    dmin = np.full(len(C_lat), np.inf)
    along_best = np.zeros(len(C_lat))
    seg_idx = np.zeros(len(C_lat), dtype=int)
    seg_lens = np.zeros(npts - 1)
    for s in range(npts - 1):
        da, db, dab, along = point_seg_dist(C_lat, C_lon, T_lat[s], T_lon[s],
                                            T_lat[s + 1], T_lon[s + 1])
        inside = (along >= 0) & (along <= dab)
        cross = np.where(inside, np.sqrt(np.clip(da ** 2 - along ** 2, 0, None)),
                         np.minimum(da, db))
        upd = cross < dmin
        dmin = np.where(upd, cross, dmin)
        along_best = np.where(upd, along, along_best)
        seg_idx = np.where(upd, s, seg_idx)
        seg_lens[s] = dab
    band = dmin <= R_BASE
    n_band = int(band.sum())
    if n_band == 0:
        cnt["no_band"] += 1
        continue
    # t_close per county = time of closest track point (segment start + along frac)
    t_close = np.array([T_t[max(seg_idx[i], 0)] + pd.Timedelta(hours=6 * min(max(along_best[i], 0) / max(seg_lens[seg_idx[i]], 1e-9), 1))
                        for i in range(len(C_lat))])
    d_along = np.array([seg_lens[:seg_idx[i]].sum() + max(min(along_best[i], seg_lens[seg_idx[i]]), 0)
                        if seg_idx[i] < len(seg_lens) else 0 for i in range(len(C_lat))])
    band_fips = C_fips[band]
    band_tclose = pd.Series(t_close, index=C_fips)[band].to_dict()
    band_dperp = pd.Series(dmin, index=C_fips)[band].to_dict()
    band_dalong = pd.Series(d_along, index=C_fips)[band].to_dict()
    # claims attribution
    tclose_df = pd.DataFrame({"county_fips": list(band_tclose.keys()),
                              "t_close": list(band_tclose.values()),
                              "d_perp": list(band_dperp.values()),
                              "d_along": list(band_dalong.values())})
    m = cd[cd.county_fips.isin(band_fips)].merge(tclose_df, on="county_fips", how="inner")
    m["lo"] = (m.t_close - pd.Timedelta(days=1)).dt.floor("D")
    m["hi"] = (m.t_close + pd.Timedelta(days=5)).dt.floor("D")
    m = m[(m.dateOfLoss >= m.lo) & (m.dateOfLoss <= m.hi)]
    if len(m) == 0:
        cnt["no_claims"] += 1
        continue
    assignments.append(m[["county_fips", "dateOfLoss", "d_perp"]]
                       .assign(storm_id=e.storm_id, d_along=m.d_along))
    # TICI
    tici = 0.0
    for s in range(npts):
        pv = T_p[s]
        if np.isnan(pv):
            continue
        dd = hav_pts(C_lat, C_lon, T_lat[s], T_lon[s])
        tiv_band = float(TIV_arr[dd <= R_BASE].sum())
        tici += max(P0 - pv, 0.0) ** GAMMA * tiv_band
    # track speed / land residence
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    track_km = cum[-1]
    dur_h = max((pd.Timestamp(T_t[-1]) - pd.Timestamp(T_t[0])).total_seconds() / 3600.0, 6.0)
    v_e = track_km / dur_h
    D_land = min(dur_h, 168.0)
    tici_rows[e.storm_id] = dict(tici=float(tici), v_e=float(v_e), D_land=float(D_land),
                                 track_km=float(track_km), n_band=int(n_band))
    rows.append(e)

print(f"events with attributed claims: {len(rows)}")
print(f"failure counts: {cnt}")

# overlap resolution: keep min d_perp per (county, date)
ass = pd.concat(assignments, ignore_index=True)
ass = ass.sort_values("d_perp").drop_duplicates(subset=["county_fips", "dateOfLoss"], keep="first")
print(f"attributed county-day rows (unique): {len(ass):,}")

# aggregate per event: merge claims paid back
ass2 = ass.merge(cd[["county_fips", "dateOfLoss", "paid_total"]], on=["county_fips", "dateOfLoss"], how="left")
agg = ass2.groupby("storm_id").agg(paid_attr=("paid_total", "sum"), n_rows=("paid_total", "count"),
                                   mean_dperp=("d_perp", "mean"), max_dalong=("d_along", "max"))
agg["svi"] = np.nan
sv = ass2[["county_fips", "paid_total"]].copy()
sv["svi_v"] = sv.county_fips.map(svi_map)
sv["hi_paid"] = sv.paid_total.where(sv.svi_v >= 0.75, 0.0)
hi = sv.groupby(ass2.storm_id).agg(hi_paid=("hi_paid", "sum"), tot_paid=("paid_total", "sum"))
agg["hi_paid"] = hi.hi_paid; agg["tot_paid_attr"] = hi.tot_paid
agg["svi_share"] = hi.hi_paid / hi.tot_paid.replace(0, np.nan)

out = ev.merge(agg, left_on="storm_id", right_index=True, how="left")
tici_df = pd.DataFrame.from_dict(tici_rows, orient="index").rename_axis("storm_id")
out = out.merge(tici_df, on="storm_id", how="left")
out = out[out.paid_attr.notna() & (out.paid_attr > 0)].reset_index(drop=True)
print(f"final events with positive attributed claims: {len(out)}")

# loss-release curve by day offset for a few representative storms
def release_curve(sid, t0):
    m = ass2[ass2.storm_id == sid].copy()
    if len(m) == 0:
        return {}
    m["day"] = (m.dateOfLoss - t0).dt.days
    tot = m.paid_total.sum()
    curve = {}
    for d in range(-1, 11):
        curve[d] = float(m.paid_total[m.day <= d].sum() / tot) if tot > 0 else 0.0
    return curve

release = {}
for nm in ["KATRINA", "HARVEY", "SANDY", "FLORENCE", "IDA"]:
    sub = out[out["name"] == nm].sort_values("paid_attr", ascending=False)
    if len(sub):
        r = sub.iloc[0]
        release[nm] = release_curve(r.storm_id, r.t0)

meta = dict(R=R_BASE, gamma=GAMMA, P0=P0, n_cascade=int(len(ev)),
            n_attributed=int(len(out)), total_paid_attr=float(out.paid_attr.sum()),
            total_paid_old=float(out.paid_total.sum()))
out.to_parquet(OUT_PATH, index=False)
json.dump({"meta": meta, "release": release, "tici": {k: v for k, v in tici_rows.items()}},
          open(f"{RES}/attribution_meta.json", "w"), indent=2)
print("\ncomparison old (naive 7-day) vs new (track-band) paid totals ($B):")
print(out[["name", "t0", "paid_total", "paid_attr"]].sort_values("paid_attr", ascending=False).head(12).to_string())
print(f"\nmeta: {meta}")
print("DONE")
