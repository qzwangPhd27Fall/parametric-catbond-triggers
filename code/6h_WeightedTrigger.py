#!/usr/bin/env python3
"""
6h_WeightedTrigger.py — exposure-weighted multi-node trigger

Index: I_exp = sum_c TIV_c * H_c / sum_c TIV_c, where H_c is the 7-day
hazard count in county c (flash flood x1, thunderstorm wind x0.5, tornado x3)
from Storm Events. Compare against single-node (wind) trigger on the same
EL-matched basis; join with 6g metrics for the three-way comparison.

Outputs: results/tables/weighted_trigger_metrics.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"

con = duckdb.connect()
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev = ev[ev.paid_total > 0].reset_index(drop=True)
ev["t0"] = pd.to_datetime(ev.t0)
n = len(ev)
L = ev.paid_total.values
W = ev.wind_kt.values

# county TIV 2024
tiv = con.execute(f"""
SELECT county_fips, tiv_bldg+tiv_cont AS tiv
FROM read_parquet('{CLEAN}/master_county_year.parquet') WHERE year=2024
""").fetchdf()
tiv["county_fips"] = tiv.county_fips.astype(str).str.zfill(5)
tiv_map = dict(zip(tiv.county_fips, tiv.tiv))
TIV_TOTAL = float(tiv.tiv.sum())

# storm events at county-day with hazard weights
se = con.execute(f"SELECT * FROM read_parquet('{INT}/storm_events_county_day.parquet')").fetchdf()
se["county_fips"] = se.county_fips.astype(str).str.zfill(5)
se["event_date"] = pd.to_datetime(se.event_date)
WGT = {"Flash Flood": 1.0, "Thunderstorm Wind": 0.5, "Tornado": 3.0}
se["w"] = se.event_type.map(WGT).fillna(0.5)
se["hw"] = se.n_events * se.w
se = se[se.w > 0]

# per-event exposure-weighted hazard index
I_exp = np.zeros(n)
for i, r in ev.iterrows():
    m = se[(se.event_date >= r.t0) & (se.event_date <= r.t0 + pd.Timedelta(days=7))]
    if len(m) == 0:
        I_exp[i] = 0.0
        continue
    m = m[m.county_fips.isin(tiv_map.keys())]
    if len(m) == 0:
        I_exp[i] = 0.0
        continue
    num = sum(tiv_map[c] * h for c, h in zip(m.county_fips, m.hw))
    I_exp[i] = num / TIV_TOTAL

# SVI high-vulnerability claims per event (reuse 6g logic)
svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi["FIPS"].astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
claims = con.execute(f"SELECT * FROM read_parquet('{INT}/claims_county_day.parquet')").fetchdf()
claims["county_fips"] = claims.county_fips.astype(str).str.zfill(5)
claims = claims.merge(svi, on="county_fips", how="left")
hi_svi = claims[claims.svi >= 0.75]
hi_svi["dateOfLoss"] = pd.to_datetime(hi_svi.dateOfLoss)
hi_tot = np.zeros(n)
for i, r in ev.iterrows():
    m = (hi_svi.dateOfLoss >= r.t0) & (hi_svi.dateOfLoss <= r.t0 + pd.Timedelta(days=7))
    hi_tot[i] = hi_svi.loc[m, "paid_total"].sum()

def norm_cdf(v): return 0.5 * (1 + erf(v / sqrt(2)))
def norm_ppf(u):
    from scipy import stats
    return stats.norm.ppf(u)

def evaluate(trigger_vec, name):
    p = trigger_vec.mean()
    F = (0.02 * L.sum()) / (p * n) if p > 0 else 0.0
    payout = trigger_vec * F
    el = payout.mean()
    wang = F * norm_cdf(norm_ppf(p) + 0.3)
    coc = el + 0.08 * (np.quantile(payout, 0.995) - el)
    top = L >= np.quantile(L, 0.75)
    return dict(name=name, trigger_rate=float(p), face=float(F), el=float(el),
                wang_price=float(wang), coc_price=float(coc),
                spread_wang=float(wang / el - 1 if el > 0 else np.nan),
                p_no_payout_top_quartile=float(1 - trigger_vec[top].mean()),
                uncovered_top_quartile=float((L[top] * (1 - trigger_vec[top])).mean()),
                coverage_hi_svi_claims=float(np.sum(payout) / np.sum(hi_tot)) if np.sum(hi_tot) > 0 else np.nan)

out = {}
for rate in (0.10, 0.15, 0.20, 0.25, 0.30):
    tau = np.quantile(W, 1 - rate)
    theta = np.quantile(I_exp, 1 - rate)
    out[f"rate_{int(rate*100)}pct"] = dict(
        single=evaluate(W >= tau, f"wind>={tau:.0f}kt"),
        weighted=evaluate(I_exp >= theta, f"I_exp>={theta:.3f}"),
    )

print("\n%-28s %-8s %-8s %-8s %-10s %-10s" % ("design", "rate", "EL $M", "Wang $M", "negBasis", "uncov $M"))
for k, v in out.items():
    for d in ("single", "weighted"):
        r = v[d]
        print(f"{k} {r['name'][:20]:20s} {r['trigger_rate']*100:5.1f}% {r['el']/1e6:7.1f} "
              f"{r['wang_price']/1e6:7.1f} {r['p_no_payout_top_quartile']*100:6.0f}% "
              f"{r['uncovered_top_quartile']/1e6:8.1f}")

h = out["rate_20pct"]
print("\nHEADLINE (20% trigger rate, EL-matched):")
for d in ("single", "weighted"):
    r = h[d]
    print(f"  {r['name']}: negBasis={r['p_no_payout_top_quartile']*100:.0f}% | "
          f"uncovered ${r['uncovered_top_quartile']/1e6:.0f}M | Wang spread {r['spread_wang']*100:.1f}% | "
          f"high-SVI coverage {r['coverage_hi_svi_claims']*100:.0f}%")

with open(f"{RES}/weighted_trigger_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/weighted_trigger_metrics.json")
print("DONE")
