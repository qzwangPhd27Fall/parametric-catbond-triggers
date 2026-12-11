#!/usr/bin/env python3
"""6aa_checktop20.py — verify g2/wind/pressure hits among top-20 events"""
import json
import pandas as pd
import numpy as np

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
base = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
base["t0"] = pd.to_datetime(base.t0)
base = base.sort_values("t0").reset_index(drop=True)
tg = json.load(open(f"{RES}/tici_gamma_v2.json"))
r2 = json.load(open(f"{RES}/results_topic2_v2.json"))
g2T = np.array(tg["g2_T25"])
wT = np.array(r2["T25"]["wind@25"])
pT = np.array(r2["T25"]["pressure@25"])
top20 = base.nlargest(20, "paid_attr")
for nm, T in (("g2", g2T), ("wind", wT), ("pressure", pT)):
    miss = [(r["name"], int(pd.to_datetime(r["t0"]).year)) for _, r in top20.iterrows() if not T[int(r.name)]]
    print(nm, "misses in top20:", miss)
