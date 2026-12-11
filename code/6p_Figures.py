#!/usr/bin/env python3
"""
6p_Figures.py — Topic 2 four publication figures (vector PDF)

Fig1: spatial decay curves + event scatter (wind vs loss, color=>200km share)
Fig2: negBasis with bootstrap CI + uncovered severity / posBasis waste
Fig3: negBasis across aligned trigger-rate grid + hedge (var95_red)
Fig4: hi-SVI coverage + stepped vs binary reference

Data: results/tables/results_topic2_master.json + topic2_event_table.parquet
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
FIG = "/Volumes/UIBE-tran/NFIP_tail/results/figures"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
M = json.load(open(f"{RES}/results_topic2_master.json"))
t = pd.read_parquet(f"{INT}/topic2_event_table.parquet")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
D = M["designs"]
DESIGNS = ["wind", "pressure", "hazard", "tivw", "dual_wh", "dual_wp"]
LABEL = {"wind": "Wind\n(single)", "pressure": "Pressure\n(single)", "hazard": "Hazard\n(count)",
         "tivw": "TIV-\nweighted", "dual_wh": "Wind OR\nHazard", "dual_wp": "Wind OR\nPressure"}
COLOR = {"wind": "#1f77b4", "pressure": "#2ca02c", "hazard": "#d62728",
         "tivw": "#9467bd", "dual_wh": "#ff7f0e", "dual_wp": "#8c564b"}

# ---------------- Fig 1: spatial decay + scatter ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
bands = [0, 50, 100, 200, 300, 500, 800]
for _, r in t.iterrows():
    ax1.plot(bands, [r[f"share_le_{b}"] * 100 for b in bands], color="#b0b0b0",
             lw=0.5, alpha=0.6, zorder=1)
mean_curve = [M["decay"][f"overall_le_{b}"] * 100 for b in bands]
ax1.plot(bands, mean_curve, color="black", lw=2.2, label="Mean (all events)", zorder=3)
rep_col = {"KATRINA": "#d62728", "HARVEY": "#1f77b4", "SANDY": "#2ca02c", "IRENE": "#ff7f0e"}
for nm in ["KATRINA", "HARVEY", "SANDY", "IRENE"]:
    d = M["decay"]["representative"].get(nm)
    if not d:
        continue
    ax1.plot(bands, [d[f"le_{b}"] * 100 for b in bands], color=rep_col[nm], lw=1.5,
             ls="--", label=nm.title(), zorder=2)
ax1.axvline(200, color="gray", ls=":", lw=1)
ax1.text(205, 96, "200 km", fontsize=7.5, color="gray")
ax1.set_xlabel("Distance from landfall anchor (km)")
ax1.set_ylabel("Cumulative share of event claims (%)")
ax1.set_ylim(0, 100)
ax1.set_title("(a) Claims geography: most losses far inland")
ax1.legend(loc="lower right", frameon=False)

ax2.scatter(t.wind_kt, t.paid_total / 1e9, s=np.clip(t.paid_total / 1e7, 12, 260),
            c=(t.share_le_200 * 100), cmap="YlOrRd", edgecolor="black", lw=0.3, alpha=0.85)
top8 = t.sort_values("paid_total", ascending=False).head(8)
used_pos = []
for _, r in top8.iterrows():
    x, y = r.wind_kt, r.paid_total / 1e9
    dy = 0.35
    while any(abs(x - px) < 8 and abs(y + dy - py) < 0.8 for px, py in used_pos):
        dy += 0.6
    used_pos.append((x, y + dy))
    ax2.annotate(r.name_yr, (x, y), textcoords="offset points",
                 xytext=(0, 6), ha="center", fontsize=7)
cb = plt.colorbar(ax2.collections[0], ax=ax2, pad=0.02)
cb.set_label("Claims beyond 200 km (%)", fontsize=8)
ax2.set_xlabel("Landfall max wind (kt)")
ax2.set_ylabel("Event claims ($B, log scale)")
ax2.set_yscale("log")
ax2.set_title("(b) Wind alone is a weak predictor of loss")
fig.savefig(f"{FIG}/fig_t2_1.pdf")
plt.close(fig)
print("fig_t2_1.pdf: nodes/events plotted:", len(t))

# ---------------- Fig 2: negBasis + uncovered/posBasis ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
xs = np.arange(len(DESIGNS))
neg = [D[d]["20"]["neg_basis"] * 100 for d in DESIGNS]
ci_lo = [D[d]["20"]["neg_basis_ci95"][0] * 100 for d in DESIGNS]
ci_hi = [D[d]["20"]["neg_basis_ci95"][1] * 100 for d in DESIGNS]
err = [[n - l for n, l in zip(neg, ci_lo)], [h - n for n, h in zip(neg, ci_hi)]]
ax1.bar(xs, neg, yerr=err, capsize=3, color=[COLOR[d] for d in DESIGNS],
        edgecolor="black", lw=0.4, alpha=0.9)
ax1.set_xticks(xs); ax1.set_xticklabels([LABEL[d] for d in DESIGNS])
ax1.set_ylabel("Negative basis risk (%)")
ax1.set_title("(a) Share of top-quartile losses missed (rate = 20%)")
ax1.set_ylim(0, 110)
ax1.grid(axis="y", alpha=0.25)

unc = [D[d]["20"]["uncov_top_sum"] / 1e6 for d in DESIGNS]
waste = [D[d]["20"]["pos_waste"] / 1e6 for d in DESIGNS]
w_ = 0.38
ax2.bar(xs - w_ / 2, unc, w_, label="Uncovered top-quartile loss", color="#555",
       edgecolor="black", lw=0.4)
ax2.bar(xs + w_ / 2, waste, w_, label="Payout on low-loss events (waste)", color="#e8b84b",
       edgecolor="black", lw=0.4)
ax2.set_xticks(xs); ax2.set_xticklabels([LABEL[d] for d in DESIGNS])
ax2.set_ylabel("$ million (per event year)")
ax2.set_title("(b) Uncovered severity vs. false-positive waste")
ax2.legend(fontsize=7, frameon=False)
ax2.grid(axis="y", alpha=0.25)
fig.savefig(f"{FIG}/fig_t2_2.pdf")
plt.close(fig)
print("fig_t2_2.pdf done")

# ---------------- Fig 3: trigger-rate grid ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
rates = [10, 15, 20, 25, 30]
for d in DESIGNS:
    y = [D[d][str(r)]["neg_basis"] * 100 for r in rates]
    ax1.plot(rates, y, marker="o", ms=3.5, lw=1.4, color=COLOR[d], label=LABEL[d].replace("\n", " "))
ax1.set_xlabel("Trigger rate (%)")
ax1.set_ylabel("Negative basis risk (%)")
ax1.set_title("(a) negBasis declines with broader triggers")
ax1.legend(fontsize=7, frameon=False, ncol=2)
ax1.grid(alpha=0.25)

for d in DESIGNS:
    y = [D[d][str(r)]["hedge"]["var95_red"] * 100 for r in rates]
    ax2.plot(rates, y, marker="s", ms=3.5, lw=1.4, color=COLOR[d], label=LABEL[d].replace("\n", " "))
y2 = [D[d][str(r)]["hedge"]["corr"] for d in DESIGNS for r in rates]
ax2.set_xlabel("Trigger rate (%)")
ax2.set_ylabel("VaR95 reduction of net loss (%)")
ax2.set_title("(b) Hedge efficiency (premium-adjusted)")
ax2.grid(alpha=0.25)
fig.savefig(f"{FIG}/fig_t2_3.pdf")
plt.close(fig)
print("fig_t2_3.pdf done")

# ---------------- Fig 4: SVI coverage + stepped ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
cov = [M["svi"][d]["cov_top"] * 100 for d in DESIGNS]
ax1.bar(xs, cov, color=[COLOR[d] for d in DESIGNS], edgecolor="black", lw=0.4, alpha=0.9)
ax1.axhline(M["meta"]["hi_share_all"] * 100, color="red", ls="--", lw=1)
ax1.text(4.7, M["meta"]["hi_share_all"] * 100 + 2, "Share of all claims\nin high-SVI counties",
         fontsize=7, color="red", ha="center")
ax1.set_xticks(xs); ax1.set_xticklabels([LABEL[d] for d in DESIGNS])
ax1.set_ylabel("High-SVI claims covered, top-quartile events (%)")
ax1.set_title("(a) Equity coverage at 20% trigger rate")
ax1.grid(axis="y", alpha=0.25)
ax1.set_ylim(0, 100)

st = M["stepped"]; br = st["binary_ref"]
grp = ["Binary wind\n(same rate)", "Stepped\n(100\u2013130 kt)"]
negv = [br["neg_basis"] * 100, st["neg_basis"] * 100]
corv = [br["hedge"]["corr"], st["hedge"]["corr"]]
uncv = [br["uncov_top_mean"] / 1e6, st["uncov_top_mean"] / 1e6]
x2 = np.arange(2)
ax2b = ax2.twinx()
b1 = ax2.bar(x2 - 0.18, negv, 0.36, color="#1f77b4", edgecolor="black", lw=0.4,
             label="negBasis (%)")
b2 = ax2b.bar(x2 + 0.18, uncv, 0.36, color="#2ca02c", edgecolor="black", lw=0.4,
              label="Uncovered ($M/event)")
ax2.set_xticks(x2); ax2.set_xticklabels(grp)
ax2.set_ylabel("Negative basis risk (%)", color="#1f77b4")
ax2b.set_ylabel("Uncovered severity ($M/event)", color="#2ca02c")
ax2.set_title("(b) Stepped payout at equal EL")
h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
ax2.grid(axis="y", alpha=0.25)
fig.savefig(f"{FIG}/fig_t2_4.pdf")
plt.close(fig)
print("fig_t2_4.pdf done")
print("ALL FIGURES DONE")
