#!/usr/bin/env python3
"""6q2_MakeTables.py — Topic 2 v2 LaTeX tables (programmatic, split into 6 files)"""
import json
import pandas as pd
import numpy as np

RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
r2 = json.load(open(f"{RES}/results_topic2_v2.json"))
rob = json.load(open(f"{RES}/robustness_v2.json"))
tg = json.load(open(f"{RES}/tici_gamma_v2.json"))
t = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
t["year"] = pd.to_datetime(t.t0).dt.year

names = {"wind": "Wind", "pressure": "Pressure", "hazard_count": "Hazard count",
         "tiv_weighted": "TIV-weighted", "TICI": "TICI ($\\gamma{=}1$)",
         "wind_pressure": "Wind OR Pressure", "wind_hazard": "Wind OR Hazard"}

def num(x, dec=2):
    return f"{x:.{dec}f}"

blocks = {}

# ---- Table 1: funnel + descriptives ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Sample construction and event summary statistics.}\\label{tab:funnel}")
L.append("\\begin{tabular}{lcc}")
L.append("\\toprule")
L.append("Panel A. Sample funnel & Events & Share of claims \\\\")
L.append("\\midrule")
L.append("U.S. landfalling named storms (HURDAT2) & 196 & -- \\\\")
L.append("Events with NFIP claims in the 7-day window (naive) & 107 & -- \\\\")
L.append("Events retained under track-band attribution & 103 & -- \\\\")
L.append("\\midrule")
L.append("Panel B. Attributed event loss (\\$M) & Mean & Median \\\\")
L.append("\\midrule")
L.append(f"Track-band attributed loss (103 events, total \\${t.paid_attr.sum()/1e9:.1f}B) & "
         + num(t.paid_attr.mean() / 1e6) + " & " + num(t.paid_attr.median() / 1e6) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}\\end{table}")
blocks["t2_tab1"] = "\n".join(L)

# ---- Table 2: main comparison at 20% ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Trigger designs at the aligned 20\\% rate: basis risk, dollar coverage, equity, and pricing multiples.}\\label{tab:main20}")
L.append("\\begin{tabular}{lccccc}")
L.append("\\toprule")
L.append("Design & negBasis & 95\\% CI & Cov\\$ (cat) & Hi-SVI cov. & CoC (5\\%) \\\\")
L.append("\\midrule")
for d in ["wind", "pressure", "hazard_count", "tiv_weighted", "TICI", "wind_pressure", "wind_hazard"]:
    v = r2["designs"][d]["20"]
    L.append(" & ".join([names[d], num(v["neg_basis"], 3),
                         f"[{num(v['neg_basis_ci95'][0], 3)}, {num(v['neg_basis_ci95'][1], 3)}]",
                         num(v["cov_dollar"], 3), num(v["hi_svi_coverage"], 2),
                         num(v["pricing"]["coc"]["5"], 2)]) + " \\\\")
L.append("\\midrule")
v = r2["designs"]["oracle"]["20"]
L.append(" & ".join(["Loss oracle", num(v["neg_basis"], 3), "--", num(v["cov_dollar"], 3),
                    num(v["hi_svi_coverage"], 2), num(v["pricing"]["coc"]["5"], 2)]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}\\end{table}")
blocks["t2_tab2"] = "\n".join(L)

# ---- Table 3: frontier ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Negative basis across the trigger-rate frontier (10\\%--30\\%).}\\label{tab:frontier}")
L.append("\\begin{tabular}{lccccc}")
L.append("\\toprule")
L.append("Design & 10\\% & 15\\% & 20\\% & 25\\% & 30\\% \\\\")
L.append("\\midrule")
for d in ["wind", "pressure", "hazard_count", "tiv_weighted", "TICI", "wind_pressure", "wind_hazard"]:
    L.append(" & ".join([names[d]] + [num(r2["designs"][d][str(r_)]["neg_basis"], 3)
                                      for r_ in (10, 15, 20, 25, 30)]) + " \\\\")
L.append(" & ".join(["Loss oracle"] + [num(r2["designs"]["oracle"][str(r_)]["neg_basis"], 3)
                                      for r_ in (10, 15, 20, 25, 30)]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}\\end{table}")
blocks["t2_tab3"] = "\n".join(L)

# ---- Table 4: OOS / LOOCV / TICI gamma / pricing ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Out-of-sample validation, LOOCV, TICI tuning, and pricing multiples.}\\label{tab:oos}")
L.append("\\begin{tabular}{lcccc}")
L.append("\\toprule")
L.append("Panel A. Out-of-sample (train 1990--2014, test 2015--2024, 25\\%) & Rate$_{test}$ & negBasis$_{test}$ \\\\")
L.append("\\midrule")
for d in ["wind", "pressure", "hazard_count", "tiv_weighted", "TICI"]:
    v = r2["oos"][d]
    neg_txt = "--" if v["neg_basis_te"] is None else num(v["neg_basis_te"], 3)
    L.append(" & ".join([names[d], num(v["rate_te"], 3), neg_txt]) + " \\\\")
L.append("\\midrule")
L.append("Panel B. Design stability at the 25\\% rate & In-sample & LOOCV & OOS \\\\")
L.append("\\midrule")
L.append(" & ".join(["Wind", num(r2["designs"]["wind"]["25"]["neg_basis"], 3),
                   num(r2["loocv"]["wind"], 3), num(r2["oos"]["wind"]["neg_basis_te"], 3)]) + " \\\\")
L.append(" & ".join(["Pressure", num(r2["designs"]["pressure"]["25"]["neg_basis"], 3),
                   num(r2["loocv"]["pressure"], 3), num(r2["oos"]["pressure"]["neg_basis_te"], 3)]) + " \\\\")
for g, gname in (("g1", "1"), ("g1p5", "1.5"), ("g2", "2")):
    L.append(" & ".join([f"TICI ($\\gamma = {gname}$)", num(tg[g]["neg_is"], 3),
                         num(tg[g]["neg_loocv"], 3), num(tg[g]["neg_oos"], 3)]) + " \\\\")
L.append("\\midrule")
L.append("Panel C. Cost-of-capital multiples at $p{=}0.25$ & $r{=}5\\%$ & 8\\% & 10\\% & 12\\% \\\\")
L.append("\\midrule")
coc = r2["designs"]["wind"]["25"]["pricing"]["coc"]
L.append(" & ".join(["$1+r(1-p)/p$"] + [num(coc[k], 3) for k in ("5", "8", "10", "12")]) + " \\\\")
L.append("\\midrule")
L.append("Panel D. Wang-transform multiples at $p{=}0.25$ & $\\lambda{=}0.2$ & 0.3 & 0.4 \\\\")
L.append("\\midrule")
wang = r2["designs"]["wind"]["25"]["pricing"]["wang"]
L.append(" & ".join(["$\\Phi(\\Phi^{-1}(p)+\\lambda)/p$"] + [num(wang[k], 3) for k in ("0.2", "0.3", "0.4")]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}")
L.append("\\vspace{2pt}")
L.append("\\begin{minipage}{\\textwidth}\\footnotesize")
L.append("\\emph{Notes.} Panel A: thresholds fit on 1990--2014 and applied to 2015--2024; "
         "negBasis$_{test}$ is the missed top-quartile loss share in the test period. Panel B: "
         "OOS column reports the test-period negBasis of each 25\\%-calibrated design. Panels C--D: "
         "multiples evaluated at the realized discrete trigger rate $p = 26/103 = 0.2524$.")
L.append("\\end{minipage}")
L.append("\\end{table}")
blocks["t2_tab4"] = "\n".join(L)

# ---- Table 5: stepped / budgets / hit matrix ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Stepped vs. binary payout, budget sensitivity, and top-10 hit matrix (25\\% rate).}\\label{tab:stepped}")
L.append("\\begin{tabular}{lccc}")
L.append("\\toprule")
L.append("Panel A. Payout structure at equal EL & negBasis & Uncovered (\\$B) \\\\")
L.append("\\midrule")
st = r2["stepped"]
L.append(" & ".join(["Binary (wind)", num(st["binary"]["neg_basis"], 3),
                   num(st["binary"]["uncov_top_sum"] / 1e9, 1)]) + " \\\\")
L.append(" & ".join(["Stepped ramp", num(st["stepped"]["neg_basis"], 3),
                   num(st["stepped"]["uncov_top_sum"] / 1e9, 1)]) + " \\\\")
L.append("\\midrule")
L.append("Panel B. Budget share $c$ & TICI negBasis & Press. negBasis & TVaR$_{95}$ red. TICI (\\%) \\\\")
L.append("\\midrule")
for c_ in (2, 5, 10, 15):
    tv = r2["budgets"]["TICI"][str(c_)]["hedge"]["tvar95_red"] * 100
    L.append(" & ".join([f"$c = {c_}\\%$", num(r2["budgets"]["TICI"][str(c_)]["neg_basis"], 3),
                         num(r2["budgets"]["pressure"][str(c_)]["neg_basis"], 3),
                         num(tv, 1)]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}")
L.append("\\vspace{4pt}")
L.append("\\begin{tabular}{lcccc}")
L.append("\\toprule")
L.append("Panel C. Top-10 events hit (25\\% rate) & Loss (\\$B) & TICI-$\\gamma^2$ & Wind & Pressure \\\\")
L.append("\\midrule")
for nm, v in tg["g2_top10"].items():
    w = r2["hit_matrix"]["hits"]["wind"][nm]
    p = r2["hit_matrix"]["hits"]["pressure"][nm]
    L.append(" & ".join([nm.capitalize(), num(v["paid_attr"] / 1e9, 1),
                         "\\checkmark" if v["fired"] else "$\\times$",
                         "\\checkmark" if w else "$\\times$",
                         "\\checkmark" if p else "$\\times$"]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}\\end{table}")
blocks["t2_tab5"] = "\n".join(L)

# ---- Table 6: robustness ----
L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Robustness: attribution band $R$ and TICI exponent $\\gamma$ (negBasis @25\\%).}\\label{tab:robust}")
L.append("\\begin{tabular}{lccc}")
L.append("\\toprule")
L.append("Specification & Wind & Pressure & TICI \\\\")
L.append("\\midrule")
L.append(" & ".join(["$R{=}300$ km", num(rob["R300"]["wind"], 3), num(rob["R300"]["pressure"], 3),
                   num(rob["R300"]["TICI_g1"], 3)]) + " \\\\")
L.append(" & ".join(["$R{=}500$ km (base)", num(rob["base_R500"]["wind"], 3),
                   num(rob["base_R500"]["pressure"], 3), num(rob["base_R500"]["TICI_g1"], 3)]) + " \\\\")
L.append(" & ".join(["$R{=}800$ km", num(rob["R800"]["wind"], 3), num(rob["R800"]["pressure"], 3),
                   num(rob["R800"]["TICI_g1"], 3)]) + " \\\\")
L.append("\\midrule")
for g, gname in (("g1", "1"), ("g1p5", "1.5"), ("g2", "2")):
    L.append(" & ".join([f"TICI $\\gamma = {gname}$", "--", "--", num(rob["gamma"][g], 3)]) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}\\end{table}")
blocks["t2_tab6"] = "\n".join(L)

for fname, content in blocks.items():
    with open(f"{RES}/{fname}.tex", "w") as f:
        f.write(content + "\n")
print("wrote:", ", ".join(blocks.keys()))
