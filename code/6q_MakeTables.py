#!/usr/bin/env python3
"""
6q_MakeTables.py — generate topic2_tables.tex from results_topic2_master.json
"""
import json
import numpy as np
import pandas as pd

RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
M = json.load(open(f"{RES}/results_topic2_master.json"))
t = pd.read_parquet(f"{INT}/topic2_event_table.parquet")
D = M["designs"]
DESIGNS = ["wind", "pressure", "hazard", "tivw", "dual_wh", "dual_wp"]
LBL = {"wind": "Wind (single)", "pressure": "Pressure (single)", "hazard": "Hazard count",
       "tivw": "TIV-weighted", "dual_wh": "Wind OR hazard", "dual_wp": "Wind OR pressure"}

def fmt(x, nd=3):
    return f"{x:.{nd}f}"

L = []
# Table 1: event catalog summary — computed from data
Lg = t.paid_total / 1e9
def s(x):
    return f"{x:.1f}" if x < 100 else f"{x:.0f}"
L.append(r"\begin{table}[t]")
L.append(r"\caption{Event catalog summary ($n=97$ events with positive NFIP claims, 1990--2024).}")
L.append(r"\label{tab:t2_summary}")
L.append(r"\begin{center}\small")
L.append(r"\begin{tabular}{lccccc}")
L.append(r"\toprule")
L.append(r" & Mean & Median & 75th pct. & Max & \\")
L.append(r"\midrule")
L.append(r"Event claims (\$B, 2024) & " + f"{Lg.mean():.2f} & {Lg.median():.2f} & "
         f"{Lg.quantile(0.75):.2f} & {Lg.max():.2f} & (Katrina) \\")
L.append(r"Anchor wind (kt) & " + f"{t.wind_kt.mean():.1f} & {t.wind_kt.median():.0f} & "
         f"{t.wind_kt.quantile(0.75):.0f} & {t.wind_kt.max():.0f} & \\")
L.append(r"Anchor pressure (hPa) & " + f"{t.pressure_mb.mean():.1f} & {t.pressure_mb.median():.0f} & "
         f"{t.pressure_mb.quantile(0.75):.0f} & {t.pressure_mb.max():.0f} & (min "
         f"{t.pressure_mb.min():.0f}, Rita) \\")
L.append(r"Window tornadoes & " + f"{t.n_tornado.mean():.1f} & {t.n_tornado.median():.0f} & "
         f"{t.n_tornado.quantile(0.75):.0f} & {t.n_tornado.max():.0f} & (Ivan 2004) \\")
L.append(r"Window flash floods & " + f"{t.n_flash.mean():.1f} & {t.n_flash.median():.0f} & "
         f"{t.n_flash.quantile(0.75):.0f} & {t.n_flash.max():.0f} & (Ida 2021) \\")
L.append(r"Window thunderstorm winds & " + f"{t.n_thunderwind.mean():.1f} & {t.n_thunderwind.median():.0f} & "
         f"{t.n_thunderwind.quantile(0.75):.0f} & {t.n_thunderwind.max():.0f} & (Ida 2021) \\")
L.append(r"Share of claims within 200 km & " + f"{t.share_le_200.mean():.2f} & {t.share_le_200.median():.2f} & "
         f"{t.share_le_200.quantile(0.75):.2f} & {t.share_le_200.max():.2f} & \\")
L.append(r"Share of claims beyond 800 km & " + f"{(1-t.share_le_800).mean():.2f} & {(1-t.share_le_800).median():.2f} & "
         f"{(1-t.share_le_800).quantile(0.75):.2f} & {(1-t.share_le_800).max():.2f} & \\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{center}")
L.append(r"{\footnotesize Notes: All monetary values deflated to 2024 dollars. Distance "
         r"shares are computed from county centroids.}")
L.append(r"\end{table}")

L.append(r"\begin{table}[t]")
L.append(r"\caption{Design comparison at aligned trigger rate 20\% (19 of 97 events). "
         r"All designs share the same trigger rate by construction; expected loss is anchored "
         r"at 2\% of total event claims. negBasis is the share of top-quartile losses missed; "
         r"95\% bootstrap CIs (1{,}000 event resamples, seed 20261211) in brackets.}")
L.append(r"\label{tab:t2_designs}")
L.append(r"\begin{center}\small")
L.append(r"\begin{tabular}{lcccccccc}")
L.append(r"\toprule")
L.append(r"Design & Trigger rate & Threshold & negBasis (95\% CI) & Uncovered & "
         r"posProb & Waste & $\Delta$VaR$_{95}$ & corr \\")
L.append(r" & (\%) & & (\%) & (\$B) & (\%) & (\$M) & (\%) & \\")
L.append(r"\midrule")
for d in DESIGNS:
    r = D[d]["20"]
    thr = r["threshold"]
    if isinstance(thr, list) or isinstance(thr, tuple):
        thr_s = f"({thr[0]:.0f}, {thr[1]:.0f})"
    else:
        thr_s = f"{thr:.0f}"
    L.append(f"{LBL[d]} & {r['trigger_rate']*100:.1f} & {thr_s} & "
             f"{r['neg_basis']*100:.1f} [{r['neg_basis_ci95'][0]*100:.0f},{r['neg_basis_ci95'][1]*100:.0f}] & "
             f"{r['uncov_top_sum']/1e9:.1f} & {r['pos_basis_prob']*100:.1f} & "
             f"{r['pos_waste']/1e6:.0f} & {r['hedge']['var95_red']*100:.1f} & "
             f"{r['hedge']['corr']:.2f} \\\\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{center}")
L.append(r"{\footnotesize Notes: Thresholds in kt (wind), hPa (pressure), weighted event count (hazard), "
         r"$\$B$ TIV-weighted index (tivw); dual designs report the (wind, second-leg) pair. "
         r"Uncovered = top-quartile event losses missed, summed over the catalog. "
         r"Waste = face amount paid on low-loss (non-top-quartile) events. "
         r"$\Delta$VaR$_{95}$ = reduction in 95\% VaR of premium-adjusted net loss.}")
L.append(r"\end{table}")

# Table: trigger-rate grid negBasis
L.append(r"\begin{table}[t]")
L.append(r"\caption{Negative basis risk across the aligned trigger-rate grid (\%). "
         r"Every cell is computed at the same achieved trigger rate "
         r"($\lfloor r\cdot 97\rfloor/97$).}")
L.append(r"\label{tab:t2_grid}")
L.append(r"\begin{center}\small")
L.append(r"\begin{tabular}{lccccc}")
L.append(r"\toprule")
L.append(r"Design & 10\% & 15\% & 20\% & 25\% & 30\% \\")
L.append(r"\midrule")
for d in DESIGNS:
    vals = [f"{D[d][str(r)]['neg_basis']*100:.1f}" for r in (10, 15, 20, 25, 30)]
    L.append(f"{LBL[d]} & " + " & ".join(vals) + r" \\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{center}")
L.append(r"{\footnotesize Notes: Trigger rates are exactly aligned across designs "
         r"(10, 15, 19, 24, 29 of 97 events) using deterministic random tie-breaking at score ties.}")
L.append(r"\end{table}")

# Table: pricing
L.append(r"\begin{table}[t]")
L.append(r"\caption{Indicative pricing multiples over expected loss at the 20\% trigger rate. "
         r"Cost-of-capital uses the 95\% TVaR of the payout layer; Wang uses the "
         r"distorted Bernoulli trigger probability.}")
L.append(r"\label{tab:t2_pricing}")
L.append(r"\begin{center}\small")
L.append(r"\begin{tabular}{lccccccc}")
L.append(r"\toprule")
L.append(r"Design & \multicolumn{4}{c}{Cost of capital $r_{\mathrm{CoC}}$} & \multicolumn{3}{c}{Wang ($\lambda$)} \\")
L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}")
L.append(r" & 5\% & 8\% & 10\% & 12\% & 0.2 & 0.3 & 0.4 \\")
L.append(r"\midrule")
for d in DESIGNS:
    r = D[d]["20"]
    coc = [f"{r['pricing']['coc'][k]:.2f}" for k in ("5", "8", "10", "12")]
    wg = [f"{r['pricing']['wang'][k]:.2f}" for k in ("0.2", "0.3", "0.4")]
    L.append(f"{LBL[d]} & " + " & ".join(coc) + " & " + " & ".join(wg) + r" \\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{center}")
L.append(r"{\footnotesize Notes: A multiple of 1.00 prices at pure expected loss. All designs share "
         r"the same trigger rate and EL, so pricing differences reflect only the payout layer's "
         r"tail concentration, which is minimal for binary triggers (TVaR$_{95}$ equals the face "
         r"amount for every design).}")
L.append(r"\end{table}")

# Table: stepped + SVI
L.append(r"\begin{table}[t]")
L.append(r"\caption{Stepped payout vs.\ binary reference, and high-SVI coverage across designs "
         r"(20\% trigger rate).}")
L.append(r"\label{tab:t2_stepped}")
L.append(r"\begin{center}\small")
L.append(r"\begin{tabular}{lcccc}")
L.append(r"\toprule")
L.append(r"Panel A: Stepped (100--130\,kt linear) vs.\ binary wind & rate & negBasis & "
         r"Uncovered & corr \\")
L.append(r"\midrule")
st = M["stepped"]; br = st["binary_ref"]
L.append(f"Binary wind (same rate) & {br['trigger_rate']*100:.1f}\\% & {br['neg_basis']*100:.1f}\\% & "
         f"\${br['uncov_top_mean']/1e6:.0f}M & {br['hedge']['corr']:.2f} \\\\")
L.append(f"Stepped & {st['trigger_rate']*100:.1f}\\% & {st['neg_basis']*100:.1f}\\% & "
         f"\${st['uncov_top_mean']/1e6:.0f}M & {st['hedge']['corr']:.2f} \\\\")
L.append(r"\midrule")
L.append(r"Panel B: High-SVI coverage & cov (top-quartile) & cov (all events) & & \\")
L.append(r"\midrule")
for d in DESIGNS:
    v = M["svi"][d]
    L.append(f"{LBL[d]} & {v['cov_top']*100:.1f}\\% & {v['cov_all']*100:.1f}\\% & & \\\\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{center}")
L.append(r"{\footnotesize Notes: Stepped and binary wind share the same expected loss "
         r"(2\% anchor) and the same trigger rate (31 of 97 events); the stepped schedule "
         r"pays fractionally for winds 100--130\,kt. High-SVI = county SVI (2020) at or above "
         r"the national 75th percentile; cov (top-quartile) is the share of high-SVI claim "
         r"dollars inside top-quartile events that a triggered design pays; cov (all events) "
         r"uses all 97 events. High-SVI claims account for 43.5\% of all catalog claims." +
         r"}")
L.append(r"\end{table}")

with open(f"{RES}/topic2_tables.tex", "w") as f:
    # guarantee every data row ends with exactly two backslashes (f-string escape variance)
    fixed = []
    for ln in L:
        n_bs = len(ln) - len(ln.rstrip("\\"))
        if n_bs == 1:
            ln = ln + "\\"
        fixed.append(ln)
    f.write("\n".join(fixed))
print("wrote topic2_tables.tex with 5 tables")
# verification prints for prose numbers
for nm in ["KATRINA", "HARVEY", "SANDY", "IKE", "IRENE", "IDA"]:
    r = t[t["name"] == nm].sort_values("paid_total", ascending=False).head(1)
    if len(r):
        rr = r.iloc[0]
        print(f"{nm}: ${rr.paid_total/1e9:.2f}B wind {rr.wind_kt:.0f}kt p {rr.pressure_mb:.0f}hPa "
              f"le200 {rr.share_le_200*100:.0f}%")
st = M["stepped"]
print("stepped uncov_top_mean $M:", st["uncov_top_mean"] / 1e6)
print("stepped n_partial:", st["n_partial"], "trigger_rate:", st["trigger_rate"])
print("binary_ref neg:", st["binary_ref"]["neg_basis"], "uncov $M:", st["binary_ref"]["uncov_top_mean"] / 1e6)
