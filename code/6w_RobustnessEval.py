#!/usr/bin/env python3
"""6w_RobustnessEval.py — negBasis@25% across R buffer / TICI gamma variants"""
import json
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)

def neg_at_25(L, score, direction):
    n = len(L)
    top_mask = L >= np.quantile(L, 0.75)
    n_trig = int(round(0.25 * n))
    order = np.lexsort((rng.permutation(n), score if direction == "ge" else -score))
    T = np.zeros(n)
    T[order[-n_trig:]] = 1.0
    return float(L[top_mask & (T == 0)].sum() / L[top_mask].sum())

out = {}
r2 = json.load(open(f"{RES}/results_topic2_v2.json"))
base = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
base["t0"] = pd.to_datetime(base.t0)
base = base.sort_values("t0").reset_index(drop=True)
L_base = base.paid_attr.values.astype(float)
top_base = L_base >= np.quantile(L_base, 0.75)

def neg_from_T(L_, T_, top_):
    return float(L_[top_ & (np.array(T_) == 0)].sum() / L_[top_].sum())

out["base_R500"] = dict(
    wind=neg_from_T(L_base, r2["T25"]["wind@25"], top_base),
    pressure=neg_from_T(L_base, r2["T25"]["pressure@25"], top_base),
    TICI_g1=neg_from_T(L_base, r2["T25"]["TICI@25"], top_base))

for R in (300, 800):
    v = pd.read_parquet(f"{INT}/topic2_event_table_v2_R{R}.parquet")
    out[f"R{R}"] = dict(
        wind=neg_at_25(v.paid_attr.values, v.wind_kt.values, "ge"),
        pressure=neg_at_25(v.paid_attr.values, v.pressure_mb.values, "le"),
        TICI_g1=neg_at_25(v.paid_attr.values, v.tici.values, "ge"))

g15 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g15.parquet")
g2 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g2.parquet")
tg = json.load(open(f"{RES}/tici_gamma_v2.json"))
out["gamma"] = dict(
    g1=out["base_R500"]["TICI_g1"],
    g1p5=tg["g1p5"]["neg_is"],
    g2=tg["g2"]["neg_is"])

json.dump(out, open(f"{RES}/robustness_v2.json", "w"), indent=2)
print(json.dumps(out, indent=2))
