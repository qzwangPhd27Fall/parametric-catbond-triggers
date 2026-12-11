#!/usr/bin/env python3
"""
6j_DualTrigger.py — dual-condition trigger: wind>=tau OR hazard_count>=theta

EL-matched comparison against single-node; reports whether the dual design
captures cascade events (Harvey/Sandy) without inflating EL.

Outputs: results/tables/dual_trigger_metrics.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev = ev[ev.paid_total > 0].reset_index(drop=True)
n = len(ev)
L = ev.paid_total.values
W = ev.wind_kt.values
I = (ev.n_flash + ev.n_thunderwind + ev.n_tornado).values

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
    harvey_idx = (ev.name == "HARVEY").to_numpy()
    sandy_idx = (ev.name == "SANDY").to_numpy()
    return dict(name=name, trigger_rate=float(p), face=float(F), el=float(el),
                wang_price=float(wang), coc_price=float(coc),
                spread_wang=float(wang / el - 1 if el > 0 else np.nan),
                p_no_payout_top_quartile=float(1 - trigger_vec[top].mean()),
                uncovered_top_quartile=float((L[top] * (1 - trigger_vec[top])).mean()),
                catches_harvey=bool(trigger_vec[harvey_idx][0]) if harvey_idx.any() else None,
                catches_sandy=bool(trigger_vec[sandy_idx][0]) if sandy_idx.any() else None,
                )

out = {}
for rate in (0.15, 0.20, 0.25, 0.30):
    tau = np.quantile(W, 1 - rate * 0.9)          # wind leg slightly laxer
    theta = np.quantile(I, 1 - rate * 0.1)        # hazard leg rare
    ts = W >= tau
    tm = I >= theta
    td = ts | tm
    out[f"rate_{int(rate*100)}pct"] = dict(
        single=evaluate(ts, f"wind>={tau:.0f}kt"),
        dual=evaluate(td, f"wind>={tau:.0f} OR haz>={theta:.0f}"),
    )

print("\n%-30s %-7s %-8s %-9s %-10s %-12s" % ("design", "rate", "EL $M", "negBasis", "uncov $M", "catches"))
for k, v in out.items():
    for d in ("single", "dual"):
        r = v[d]
        catches = []
        if r.get("catches_harvey"): catches.append("Harvey")
        if r.get("catches_sandy"): catches.append("Sandy")
        print(f"{k} {r['name'][:24]:24s} {r['trigger_rate']*100:4.1f}% {r['el']/1e6:7.1f} "
              f"{r['p_no_payout_top_quartile']*100:6.0f}% {r['uncovered_top_quartile']/1e6:9.1f} "
              f"{','.join(catches)}")

with open(f"{RES}/dual_trigger_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/dual_trigger_metrics.json")
print("DONE")
