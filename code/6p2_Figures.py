#!/usr/bin/env python3
"""6p2_Figures.py — Topic 2 v2 figures (spatiotemporal attribution + TICI)

fig_t2v2_1: (a) d_along vs d_perp scatter (paid-size bubbles) + v_e legend;
            (b) loss-release curves Katrina/Harvey/Sandy/Florence/Ida
fig_t2v2_2: 20% aligned comparison: negBasis bars + bootstrap CI, uncovered $ panel
fig_t2v2_3: trigger-rate frontier (negBasis vs rate) all designs + oracle;
            IBRA shading for TICI-g2
fig_t2v2_4: (a) hi-SVI coverage @25%; (b) budget sensitivity negBasis;
            (c) stepped vs binary
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results"
FIG = f"{RES}/figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
GOLD = "#c9a96e"; NAVY = "#1f3a5f"; TEAL = "#2a9d8f"; RED = "#c0504d"

t = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
g15 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g15.parquet")
g2 = pd.read_parquet(f"{INT}/topic2_event_table_v2_g2.parquet")
t["tici_g15"] = g15.tici.values
t["tici_g2"] = g2.tici.values
rng = np.random.default_rng(20261211)
L = t.paid_attr.values.astype(float)
n = len(L)
top_mask = L >= np.quantile(L, 0.75)
meta = json.load(open(f"{RES}/tables/attribution_meta.json"))
r2 = json.load(open(f"{RES}/tables/results_topic2_v2.json"))
rob = json.load(open(f"{RES}/tables/robustness_v2.json"))
tg = json.load(open(f"{RES}/tables/tici_gamma_v2.json"))

def neg_ts(score, direction, rate=0.25):
    n_trig = int(round(rate * n))
    order = np.lexsort((rng.permutation(n), score if direction == "ge" else -score))
    T = np.zeros(n); T[order[-n_trig:]] = 1.0
    return T

# ---------------- Fig 1: geometry + release ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax0 = ax[0]
sc = ax0.scatter(t.max_dalong, t.mean_dperp, s=np.clip(L / 2e8, 4, 400),
                 c=t.v_e, cmap="viridis", alpha=0.75, edgecolors="grey", linewidths=0.4)
ax0.set_xlabel("Along-track distance from landfall $d_\\parallel$ (km)")
ax0.set_ylabel("Avg. cross-track distance $d_\\perp$ (km)", labelpad=2)
ax0.set_title("(a) Event footprint geometry")
cb = fig.colorbar(sc, ax=ax0, shrink=0.85)
cb.set_label("$v_e$ (km/h)")
ax0.axhline(500, color=GOLD, ls="--", lw=0.8)
ax0.annotate("$R=500$ km", xy=(1050, 505), fontsize=8, color=GOLD)
ax1 = ax[1]
for nm, col in [("KATRINA", NAVY), ("HARVEY", TEAL), ("SANDY", RED),
                ("FLORENCE", GOLD), ("IDA", "purple")]:
    if nm in meta["release"]:
        cur = meta["release"][nm]
        days = sorted([int(k) for k in cur.keys()])
        ax1.plot(days, [cur[str(d)] for d in days], "-o", ms=3, lw=1.4,
                 label=nm.capitalize(), color=col)
ax1.set_xlabel("Days relative to landfall")
ax1.set_ylabel("Cumulative share of attributed claims")
ax1.set_title("(b) Loss-release curves")
ax1.legend(fontsize=7, frameon=False)
ax1.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_t2v2_1.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 2: 20% comparison ----------------
rate = "20"
des_order = ["wind", "pressure", "hazard_count", "tiv_weighted", "TICI",
             "wind_pressure", "wind_hazard"]
names = ["Wind", "Press.", "Hazard", "TIV-W", "TICI", "W|P", "W|H"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
neg = [r2["designs"][d][rate]["neg_basis"] for d in des_order]
ci = [r2["designs"][d][rate]["neg_basis_ci95"] for d in des_order]
lo = [c[0] for c in ci]; hi = [c[1] for c in ci]
yerr = [[v - l for v, l in zip(neg, lo)], [h - v for v, h in zip(neg, hi)]]
cols = [TEAL if d == "pressure" else (RED if d == "TICI" else "#8aa3c4") for d in des_order]
bars = ax[0].bar(names, neg, yerr=yerr, capsize=3, color=cols, edgecolor="white", lw=0.5)
ax[0].set_ylabel("Negative basis (share of top-quartile loss missed)")
ax[0].set_title(f"(a) negBasis at aligned {rate}% trigger rate")
ax[0].tick_params(axis="x", labelsize=7.5)
ax[1].bar(names, [r2["designs"][d][rate]["uncov_top_sum"] / 1e9 for d in des_order],
          color="#c7b9d9", edgecolor="white", lw=0.5)
ax[1].set_ylabel("Uncovered top-quartile losses ($B)")
ax[1].set_title("(b) Missed catastrophe exposure")
ax[1].tick_params(axis="x", labelsize=7.5)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_t2v2_2.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 3: frontier + IBRA shading ----------------
rates = [0.10, 0.15, 0.20, 0.25, 0.30]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(rates, [r2["designs"]["oracle"][str(int(r_ * 100))]["neg_basis"] for r_ in rates],
        "-", color="black", lw=1.2, label="Loss oracle (lower bound)")
for d, nm, col, ls in [("wind", "Wind", "#8aa3c4", "--"), ("pressure", "Pressure", TEAL, "-"),
                       ("TICI", "TICI ($\\gamma$=1)", RED, "-"), ("wind_pressure", "Wind OR Pressure", "grey", ":")]:
    ax.plot(rates, [r2["designs"][d][str(int(r_ * 100))]["neg_basis"] for r_ in rates],
            ls, color=col, lw=1.4, label=nm)
# TICI g2 curve computed directly from the gamma-2 index
tici_g2 = t.tici_g2.values
g2_curve = []
for r_ in rates:
    T = neg_ts(tici_g2, "ge", r_)
    g2_curve.append(float(L[top_mask & (T == 0)].sum() / L[top_mask].sum()))
ax.plot(rates, g2_curve, "-o", color=GOLD, lw=2, ms=4, label="TICI ($\\gamma$=2)")
# IBRA shading: TICI-g2 gap above oracle
ax.fill_between(rates, [r2["designs"]["oracle"][str(int(r_ * 100))]["neg_basis"] for r_ in rates],
                g2_curve, color=GOLD, alpha=0.18)
ax.set_xlabel("Trigger rate $p$")
ax.set_ylabel("Negative basis (share of top-quartile loss missed)")
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_t2v2_3.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 4: equity / budgets / stepped ----------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
ax0 = ax[0]
hi = {d: r2["designs"][d]["25"]["hi_svi_coverage"] for d in des_order}
ax0.bar(names, [hi[d] for d in des_order], color="#d9a8a6", edgecolor="white", lw=0.5)
ax0.axhline(r2["hi_svi_share"], color=NAVY, ls="--", lw=0.9)
ax0.annotate("uncond. share", xy=(0.02, r2["hi_svi_share"] + 0.01), fontsize=7, color=NAVY)
ax0.set_ylabel("Hi-SVI claim share covered")
ax0.set_title("(a) Equity coverage @25%")
ax0.tick_params(axis="x", labelsize=7.5)
ax0.set_ylim(0, 1)
ax1 = ax[1]
for d, nm, col in [("wind", "Wind", "#8aa3c4"), ("pressure", "Pressure", TEAL),
                   ("TICI", "TICI $\\gamma$=1", RED), ("wind_pressure", "Wind OR Pressure", "grey")]:
    tvar_curve = [r2["budgets"][d][str(int(c_ * 100))]["hedge"]["tvar95_red"] * 100
                  for c_ in (0.02, 0.05, 0.10, 0.15)]
    ax1.plot([2, 5, 10, 15], tvar_curve, "-o", ms=3.5, lw=1.3, color=col, label=nm)
ax1.set_xlabel("Budget share $c$ (%)")
ax1.set_ylabel("TVaR$_{95}$ reduction of net loss (%)")
ax1.set_title("(b) Budget sensitivity: hedge efficiency")
ax1.legend(fontsize=6.5, frameon=False)
ax1.grid(alpha=0.25)
ax2 = ax[2]
st = r2["stepped"]
x = ["Binary", "Stepped"]
ax2.bar(x, [st["binary"]["neg_basis"], st["stepped"]["neg_basis"]], color=[NAVY, GOLD],
        edgecolor="white", lw=0.5)
ax2.set_ylabel("negBasis (equal EL)")
ax2.set_title("(c) Stepped vs binary")
for i, v in enumerate([st["binary"]["neg_basis"], st["stepped"]["neg_basis"]]):
    ax2.annotate(f"{v:.2f}", (i, v + 0.02), ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_t2v2_4.pdf", bbox_inches="tight")
plt.close(fig)

print("figures done:")
import os
for f in sorted(os.listdir(FIG)):
    if "t2v2" in f:
        print(" ", f, os.path.getsize(f"{FIG}/{f}") // 1024, "KB")
