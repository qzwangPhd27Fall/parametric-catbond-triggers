#!/usr/bin/env python3
"""6x_TiciGamma.py — OOS / LOOCV / hit-matrix for TICI gamma variants

Answers the overfitting question honestly:
  - gamma selected on full sample -> validated OOS (train <=2014) and LOOCV
  - which events fire at gamma=2 @25%
"""
import json
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)

base = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
base["t0"] = pd.to_datetime(base.t0)
base = base.sort_values("t0").reset_index(drop=True)
g15 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g15.parquet")
g15["t0"] = pd.to_datetime(g15.t0)
g15 = g15.sort_values("t0").reset_index(drop=True)
g2 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g2.parquet")
g2["t0"] = pd.to_datetime(g2.t0)
g2 = g2.sort_values("t0").reset_index(drop=True)
L = base.paid_attr.values.astype(float)
n = len(L)
top_mask = L >= np.quantile(L, 0.75)
year = pd.to_datetime(base.t0).dt.year.values
tici = {"g1": base.tici.values, "g1p5": g15.tici.values, "g2": g2.tici.values}

out = {"n": n}
for gname, score in tici.items():
    # in-sample 25%
    n_trig = int(round(0.25 * n))
    order = np.lexsort((rng.permutation(n), score))
    T = np.zeros(n); T[order[-n_trig:]] = 1.0
    neg_is = float(L[top_mask & (T == 0)].sum() / L[top_mask].sum())
    # OOS: train <=2014 -> test
    tr = year <= 2014; te = ~tr
    sc_tr = score[tr]
    n_trig_tr = int(round(0.25 * tr.sum()))
    order_tr = np.lexsort((rng.permutation(int(tr.sum())), sc_tr))
    tau_tr = float(np.sort(sc_tr)[-n_trig_tr])
    T_te = score[te] >= tau_tr
    top_te = top_mask[te]
    neg_te = float(L[te][top_te & (~T_te)].sum() / L[te][top_te].sum())
    rate_te = float(T_te.mean())
    # LOOCV negBasis
    negs_loo = []
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        sc = score[m]
        n_t = int(round(0.25 * m.sum()))
        ordr = np.lexsort((rng.permutation(int(m.sum())), -sc))
        tau = float(np.sort(sc)[-n_t])
        trig = score[i] >= tau
        if top_mask[i] and not trig:
            negs_loo.append(L[i])
    loo = float(sum(negs_loo) / L[top_mask].sum())
    out[gname] = dict(neg_is=neg_is, neg_oos=neg_te, neg_loocv=loo,
                      rate_te=rate_te,
                      tau=float(np.sort(score)[-n_trig]))

# hit matrix at gamma=2: top-10 events fired?
score = tici["g2"]
n_trig = int(round(0.25 * n))
order = np.lexsort((rng.permutation(n), score))
T = np.zeros(n); T[order[-n_trig:]] = 1.0
out["g2_T25"] = T.astype(int).tolist()
top10 = base.nlargest(10, "paid_attr")
out["g2_top10"] = {}
for _, row in top10.iterrows():
    i = int(row.name)
    out["g2_top10"][row["name"]] = dict(fired=int(T[i]), paid_attr=float(row.paid_attr))

json.dump(out, open(f"{RES}/tici_gamma_v2.json", "w"), indent=2)
print(json.dumps(out, indent=2))
