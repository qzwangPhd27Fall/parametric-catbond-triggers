#!/usr/bin/env python3
"""
6g_BasisRisk.py — single-node vs multi-node parametric triggers

Single-node: binary payout iff anchor max wind >= tau (landfall-intensity
             convention used by index cat bonds).
Multi-node:  binary payout iff spatial index (n_corridor = affected counties)
             >= theta.  Payout face F calibrated per design so expected
             loss (EL) matches at the same trigger rate.

Metrics per design (and across trigger-rate grid):
- trigger rate, EL, Wang price (lambda=0.3), CoC price (r=8%), spread
- negative basis risk: P(no payout | event in top quartile of actual losses)
- expected uncovered loss among top-quartile events
- coverage of claims in high-SVI counties (SVI >= 0.75)

Outputs: results/tables/basis_risk_metrics.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"

con = duckdb.connect()
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev = ev[ev.paid_total > 0].reset_index(drop=True)
n = len(ev)
L = ev.paid_total.values          # actual event losses
W = ev.wind_kt.values             # anchor max wind
I = (ev.n_flash + ev.n_thunderwind + ev.n_tornado).values  # multi-node hazard index
print(f"cascade events with claims: {n}")

# high-SVI county claims per event: join claims_county_day -> county SVI
svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi["FIPS"].astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
claims = con.execute(f"SELECT * FROM read_parquet('{INT}/claims_county_day.parquet')").fetchdf()
claims["county_fips"] = claims.county_fips.astype(str).str.zfill(5)
claims = claims.merge(svi, on="county_fips", how="left")
hi_svi = claims[claims.svi >= 0.75]

# per-event high-SVI claim totals via 7-day window join (use event t0 + claims date)
ev["t0"] = pd.to_datetime(ev.t0)
hi_svi["dateOfLoss"] = pd.to_datetime(hi_svi.dateOfLoss)
hi_tot = np.zeros(n)
for i, r in ev.iterrows():
    mask = ((hi_svi.dateOfLoss >= r.t0) & (hi_svi.dateOfLoss <= r.t0 + pd.Timedelta(days=7)))
    hi_tot[i] = hi_svi.loc[mask, "paid_total"].sum()
print(f"high-SVI claims per event: mean ${np.mean(hi_tot)/1e6:.1f}M, zero for {int((hi_tot==0).sum())} events")

def norm_cdf(v): return 0.5 * (1 + erf(v / sqrt(2)))
def norm_ppf(u):
    from scipy import stats
    return stats.norm.ppf(u)

def evaluate(trigger_vec, name):
    """Binary trigger; face F set so EL = 2% of total expected loss (market EL anchor)."""
    p = trigger_vec.mean()
    F = (0.02 * L.sum()) / (p * n) if p > 0 else 0.0
    payout = trigger_vec * F
    el = payout.mean()
    p_wang = norm_cdf(norm_ppf(p) + 0.3)
    wang = F * p_wang
    coc = el + 0.08 * (np.quantile(payout, 0.995) - el)
    top = L >= np.quantile(L, 0.75)
    neg_basis = float(1 - trigger_vec[top].mean())
    uncovered = float((L[top] * (1 - trigger_vec[top])).mean())
    cov_hi = float(np.sum(payout) / np.sum(hi_tot)) if np.sum(hi_tot) > 0 else np.nan
    cov_hi_events = float((hi_tot[trigger_vec].sum()) / np.sum(hi_tot)) if np.sum(hi_tot) > 0 else np.nan
    return dict(name=name, trigger_rate=float(p), face=float(F), el=float(el),
                wang_price=float(wang), coc_price=float(coc),
                spread_wang=float(wang / el - 1 if el > 0 else np.nan),
                spread_coc=float(coc / el - 1 if el > 0 else np.nan),
                p_no_payout_top_quartile=neg_basis,
                uncovered_top_quartile=uncovered,
                coverage_hi_svi_claims=cov_hi,
                coverage_hi_svi_event_claims=cov_hi_events)

out = {}
# trigger-rate grid for comparability: target rates 10-30%
for rate in (0.10, 0.15, 0.20, 0.25, 0.30):
    tau = np.quantile(W, 1 - rate)
    theta = np.quantile(I, 1 - rate)
    ts = W >= tau
    tm = I >= theta
    out[f"rate_{int(rate*100)}pct"] = dict(
        single=evaluate(ts, f"wind>={tau:.0f}kt"),
        multi=evaluate(tm, f"hazard_count>={theta:.0f}"),
    )

print("\n%-28s %-8s %-8s %-8s %-8s %-8s %-10s" % ("design", "rate", "EL $M", "Wang $M", "CoC $M", "negBasis", "uncov $M"))
for k, v in out.items():
    for d in ("single", "multi"):
        r = v[d]
        print(f"{k} {r['name'][:20]:20s} {r['trigger_rate']*100:5.1f}% {r['el']/1e6:7.1f} "
              f"{r['wang_price']/1e6:7.1f} {r['coc_price']/1e6:7.1f} "
              f"{r['p_no_payout_top_quartile']*100:6.0f}% {r['uncovered_top_quartile']/1e6:8.1f}")

# headline comparison at 20% trigger rate
h = out["rate_20pct"]
print("\nHEADLINE (20% trigger rate, EL-matched):")
for d in ("single", "multi"):
    r = h[d]
    print(f"  {r['name']}: negBasis={r['p_no_payout_top_quartile']*100:.0f}% | "
          f"uncovered(top25%) ${r['uncovered_top_quartile']/1e6:.0f}M | "
          f"Wang spread {r['spread_wang']*100:.1f}% | high-SVI claim coverage {r['coverage_hi_svi_claims']*100:.0f}%")

with open(f"{RES}/basis_risk_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/basis_risk_metrics.json")
print("DONE")
