#!/usr/bin/env python3
"""6z_AppendixC.py — Top-20 event table for Appendix C (one page)"""
import json
import pandas as pd
import numpy as np

RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"

base = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")  # unsorted, same order as 6x
base["t0"] = pd.to_datetime(base.t0)
base = base.sort_values("t0").reset_index(drop=True)
g2 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g2.parquet")
r2 = json.load(open(f"{RES}/results_topic2_v2.json"))
tg = json.load(open(f"{RES}/tici_gamma_v2.json"))
g2T = np.array(tg["g2_T25"])
wT = np.array(r2["T25"]["wind@25"])
pT = np.array(r2["T25"]["pressure@25"])

top20 = base.nlargest(20, "paid_attr")
L = []
L.append("\\begin{table}[htbp]\\centering\\footnotesize")
L.append("\\caption{Top-20 events: physical features and trigger hits at the 25\\% rate.}\\label{tab:appc}")
L.append("\\begin{tabular}{lrrrrrccc}")
L.append("\\toprule")
L.append("Event & Wind & $P_{\\min}$ & $v_e$ & $D_{\\mathrm{land}}$ & Loss & TICI-$\\gamma^2$ & Wind & Press. \\\\")
L.append(" & (kt) & (hPa) & (km/h) & (h) & (\\$B) & & & \\\\")
L.append("\\midrule")
for _, r in top20.iterrows():
    i = int(r.name)
    nm = f"{r['name'].capitalize()} {int(pd.to_datetime(r['t0']).year)}"
    wind = r.wind_kt
    pres = r.pressure_mb
    ve = r.v_e
    dland = r.D_land
    loss = r.paid_attr / 1e9
    g2hit = "\\checkmark" if g2T[i] else "$\\times$"
    whit = "\\checkmark" if wT[i] else "$\\times$"
    phit = "\\checkmark" if pT[i] else "$\\times$"
    L.append(f"{nm} & {wind:.0f} & {pres:.0f} & {ve:.1f} & {dland:.0f} & {loss:.2f} & {g2hit} & {whit} & {phit} \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}")
L.append("\\vspace{2pt}")
L.append("\\begin{minipage}{\\textwidth}\\footnotesize")
L.append("\\emph{Notes.} $P_{\\min}$: minimum central pressure on the post-landfall track; "
         "$v_e$: mean post-landfall translation speed; $D_{\\mathrm{land}}$: land residence time "
         "within the 7-day cap. Hit columns indicate whether the design's 25\\%-rate trigger "
         "(fixed seed 20261211) fires on the event. Full event-level data accompany the replication package.")
L.append("\\end{minipage}")
L.append("\\end{table}")

with open(f"{RES}/t2_appc.tex", "w") as f:
    f.write("\n".join(L) + "\n")
print("wrote t2_appc.tex")
print(f"top20 events: {len(top20)}")
