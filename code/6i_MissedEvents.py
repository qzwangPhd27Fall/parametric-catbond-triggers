#!/usr/bin/env python3
"""
6i_MissedEvents.py — which top-quartile events does each trigger miss?

Also: figures for Topic 2
- fig_t2a: event severity vs anchor wind, size = share of claims beyond 200km
- fig_t2b: negative basis risk comparison (3 designs, 20% EL-matched)

Outputs: results/tables/missed_events.json, results/figures/fig_t2a.png, fig_t2b.png
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results"
con = duckdb.connect()

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/cascade_events.parquet')").fetchdf()
ev = ev[ev.paid_total > 0].reset_index(drop=True)
n = len(ev)
L = ev.paid_total.values
W = ev.wind_kt.values
I = (ev.n_flash + ev.n_thunderwind + ev.n_tornado).values

top = L >= np.quantile(L, 0.75)
tau20 = np.quantile(W, 0.80)
missed = ev.loc[top & (W < tau20), ["name", "t0", "wind_kt", "paid_total",
                                     "share_beyond_200km", "n_flash", "n_tornado"]]
missed = missed.sort_values("paid_total", ascending=False)
out = missed.to_dict(orient="records")
with open(f"{RES}/tables/missed_events.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("Top-quartile events missed by wind trigger (>=120kt):")
print(missed.to_string(index=False))

# ---- fig_t2a: severity vs wind, size = paid_total, color = share beyond 200km ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 4.2))
sizes = 12 + 120 * (ev.paid_total / ev.paid_total.max())
sc = ax.scatter(ev.wind_kt, ev.paid_total / 1e9, s=sizes, alpha=0.6,
                c=ev.share_beyond_200km, cmap="YlOrRd", edgecolors="#7F8C8D", linewidths=0.4)
for _, r in ev.iterrows():
    if r["name"] in ("HARVEY", "IAN", "KATRINA", "SANDY", "IDA", "HELENE", "MILTON", "IRMA", "IKE", "IRENE"):
        ax.annotate(r["name"], (r.wind_kt, r.paid_total / 1e9), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
ax.axvline(120, color="#1F4E79", ls="--", lw=1)
ax.text(120.5, ax.get_ylim()[1] * 0.97, " 120 kt", color="#1F4E79", fontsize=8)
ax.set_xlabel("Anchor max wind (kt)")
ax.set_ylabel("Event paid claims ($B, 2024)")
ax.set_yscale("log")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25, ls=":")
cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
cbar.set_label("Share of claims >200 km from anchor")
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig_t2a.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)

# ---- fig_t2b: negBasis comparison (3 designs at 20% + dual at 25%) ----
b = json.load(open(f"{RES}/tables/basis_risk_metrics.json"))["rate_20pct"]
w = json.load(open(f"{RES}/tables/weighted_trigger_metrics.json"))["rate_20pct"]
d = json.load(open(f"{RES}/tables/dual_trigger_metrics.json"))["rate_25pct"]
designs = ["Single-node\n(wind, 20% rate)", "Multi-node\n(hazard count, 20%)", "Multi-node\n(TIV-weighted, 20%)", "Dual\n(wind OR hazard, 25%)"]
neg = [b["single"]["p_no_payout_top_quartile"], b["multi"]["p_no_payout_top_quartile"],
       w["weighted"]["p_no_payout_top_quartile"], d["dual"]["p_no_payout_top_quartile"]]
unc = [b["single"]["uncovered_top_quartile"], b["multi"]["uncovered_top_quartile"],
       w["weighted"]["uncovered_top_quartile"], d["dual"]["uncovered_top_quartile"]]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
colors = ["#1F4E79", "#D95F02", "#7F8C8D", "#2E8B57"]
a1.bar(designs, [x * 100 for x in neg], color=colors, alpha=0.85)
a1.set_ylabel("Negative basis risk (% of top-quartile events)")
a1.set_ylim(0, 100)
a1.spines[["top", "right"]].set_visible(False)
a1.grid(alpha=0.25, axis="y", ls=":")
for i, v in enumerate(neg):
    a1.text(i, v * 100 + 2, f"{v*100:.0f}%", ha="center", fontsize=9)
a2.bar(designs, [u / 1e6 for u in unc], color=colors, alpha=0.85)
a2.set_ylabel("Expected uncovered loss, top-quartile events ($M)")
a2.spines[["top", "right"]].set_visible(False)
a2.grid(alpha=0.25, axis="y", ls=":")
for i, v in enumerate(unc):
    a2.text(i, v / 1e6 + 25, f"${v/1e6:.0f}M", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig_t2b.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"\nsaved figures + {RES}/tables/missed_events.json")
print("DONE")
