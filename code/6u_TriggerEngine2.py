#!/usr/bin/env python3
"""
6u_TriggerEngine2.py — upgraded trigger-comparison engine on the
track-band-attributed event table (topic2_event_table_v2).

Designs (direction):
  wind (ge) | pressure (le) | hazard-count (ge) | TIV-weighted iexp (ge)
  wind-OR-pressure (dual) | wind-OR-hazard (dual) | TICI (ge) | oracle (L, ge)
Metrics per design/rate (grid {10,15,20,25,30}%):
  negBasis (top-quartile loss share missed) + bootstrap CI
  cov_dollar (equal-EL dollar coverage of catastrophic losses)
  m_D/m vs M_D/K marginal-hit condition (Proposition 1)
  posBasis prob, pos-waste, uncovered sum, hedge efficiency,
  CORRECTED CoC multiple 1+r(1-p)/p, Wang multiple, hi-SVI coverage
Validation:
  OOS 1990-2014 train -> 2015-2024 test; LOOCV (pressure & TICI @25%);
  top-10 hit matrix; budget grid c in {2,5,10,15}%;
  IBRA = integrated negBasis gap above the loss-oracle frontier.
Output: results/tables/results_topic2_v2.json
"""
import json
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)

t = pd.read_parquet(f"{INT}/topic2_event_table_v2.parquet")
t["year"] = pd.to_datetime(t.t0).dt.year
t = t.sort_values("t0").reset_index(drop=True)
n = len(t)
L = t.paid_attr.values.astype(float)
wind = t.wind_kt.values.astype(float)
pres = t.pressure_mb.values.astype(float)
tici = t.tici.values.astype(float)
hi_paid = t.hi_paid.values.astype(float)
years = 35.0
tot_loss = float(L.sum())
top_mask = L >= np.quantile(L, 0.75)
L_top = L[top_mask]
n_top = int(top_mask.sum())
K = n

con = duckdb.connect()
n_landfalls = con.execute(
    f"SELECT COUNT(DISTINCT storm_id) AS c FROM read_parquet('{INT}/hurdat_landfalls.parquet')"
).fetchdf().c.iloc[0]

# rebuild iexp (TIV-weighted exposure index) on the new event set (same def as 6k1)
tiv = con.execute(
    "SELECT county_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('data/clean/master_county_year.parquet') WHERE year = 2024"
).fetchdf()
tiv["county_fips"] = tiv.county_fips.astype(str).str.zfill(5)
tiv_map = dict(zip(tiv.county_fips, tiv.tiv))
TIV_TOT = float(tiv.tiv.sum())
se = con.execute(f"SELECT * FROM read_parquet('{INT}/storm_events_county_day.parquet')").fetchdf()
se["county_fips"] = se.county_fips.astype(str).str.zfill(5)
se["event_date"] = pd.to_datetime(se.event_date)
WGT = {"Flash Flood": 1.0, "Thunderstorm Wind": 0.5, "Tornado": 3.0}
se["hw"] = se.event_type.map(WGT).fillna(0.0)
iexp_list = []
for _, r in t.iterrows():
    m = se[(se.event_date >= r.t0) & (se.event_date <= r.t0 + pd.Timedelta(days=7))]
    m = m[m.county_fips.isin(tiv_map)]
    iexp_list.append(float(sum(tiv_map[c] * h for c, h in zip(m.county_fips, m.hw)) / TIV_TOT) if len(m) else 0.0)
t["iexp"] = iexp_list
iexp = t.iexp.values.astype(float)

haz = (t.n_tornado * 3.0 + t.n_flash * 1.0 + t.n_thunderwind * 0.5).values.astype(float)

def tvar(x, q):
    thr = np.quantile(x, q)
    return float(x[x >= thr].mean())

def exact_select(score, direction, n_trig):
    order = np.lexsort((rng.permutation(n), score if direction == "ge" else -score))
    T = np.zeros(n)
    T[order[-n_trig:]] = 1.0
    tau = float(np.sort(score)[-n_trig] if direction == "ge" else np.sort(score)[n_trig - 1])
    return T, tau

def neg_bs_ci(T):
    T_top = T[top_mask]
    L_top_ = L_top.copy()
    n_top_ = len(L_top_)
    bs = []
    for _ in range(1000):
        b = rng.choice(n_top_, n_top_, replace=True)
        nb = (L_top_[b] * (1 - T_top[b])).sum()
        den = L_top_[b].sum()
        bs.append(nb / max(den, 1e-12))
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

def build_row(T, tau, r_target, c_share=0.02):
    p = int(T.sum())
    rate = p / n
    F = c_share * tot_loss / max(p, 1)
    el = F * p
    payout = F * T
    neg = float(L[top_mask & (T.astype(bool) == False)].sum() / L_top.sum())
    ci = neg_bs_ci(T)
    uncov = L[top_mask] * (1 - T[top_mask])
    m_D = int((T.astype(bool) & top_mask).sum())
    M_D = n_top
    m = p
    hit_ratio = m_D / max(m, 1)
    avg_hit = M_D / K
    # dollar coverage of catastrophic losses at equal EL (Proposition 1)
    cov_dollar = F * m_D / L_top.sum()
    low = ~top_mask
    pos_prob = float(T[low].mean())
    pos_waste = float(F * T[low].sum())
    prem_i = F * p / n
    net = L - payout + prem_i
    var_red = float(1 - np.var(net) / np.var(L))
    var95_red = float(1 - np.quantile(net, 0.95) / np.quantile(L, 0.95))
    tvar95_red = float(1 - tvar(net, 0.95) / tvar(L, 0.95))
    corr = float(np.corrcoef(payout, L)[0, 1])
    coc = {str(int(r_ * 100)): float(1 + r_ * (1 - rate) / rate)
           for r_ in (0.05, 0.08, 0.10, 0.12)}
    wang = {}
    for lam in (0.2, 0.3, 0.4):
        q = stats.norm.cdf(stats.norm.ppf(rate) + lam)
        wang[str(lam)] = float(q / rate)
    hi_cov = float(hi_paid[T.astype(bool)].sum() / hi_paid.sum())
    return dict(rate_target=r_target, n_trig=p, trigger_rate=float(rate),
                threshold=tau if isinstance(tau, tuple) else float(tau), face=float(F), el=float(el),
                el_share=float(el / tot_loss), neg_basis=neg, neg_basis_ci95=ci,
                cov_dollar=float(cov_dollar), hit_ratio=float(hit_ratio),
                avg_hit=avg_hit, m_D=m_D, M_D=M_D,
                uncov_top_sum=float(uncov.sum()), pos_basis_prob=pos_prob,
                pos_waste=pos_waste,
                hedge=dict(var_red=var_red, var95_red=var95_red,
                           tvar95_red=tvar95_red, corr=corr),
                pricing=dict(coc=coc, wang=wang), hi_svi_coverage=float(hi_cov))

def dual(score1, dir1, score2, dir2, r_target, c_share=0.02, return_T=False):
    n_trig = int(round(r_target * n))
    qgrid = np.arange(0.02, 1.0, 0.02)
    best = None
    for q1 in qgrid:
        tau1 = np.quantile(score1, q1) if dir1 == "ge" else np.quantile(score1, 1 - q1)
        T1 = (score1 >= tau1) if dir1 == "ge" else (score1 <= tau1)
        for q2 in qgrid:
            tau2 = np.quantile(score2, q2) if dir2 == "ge" else np.quantile(score2, 1 - q2)
            T2 = (score2 >= tau2) if dir2 == "ge" else (score2 <= tau2)
            T = (T1 | T2).astype(float)
            err = abs(T.sum() - n_trig)
            if best is None or err < best[0]:
                best = (err, T, (tau1, tau2))
    _, T, taus = best
    # exact-count adjustment via random tiebreak
    p = int(T.sum())
    if p > n_trig:
        idx = np.where(T == 1)[0]
        drop = rng.choice(idx, p - n_trig, replace=False)
        T[drop] = 0
    elif p < n_trig:
        idx = np.where(T == 0)[0]
        add = rng.choice(idx, n_trig - p, replace=False)
        T[add] = 1
    row_ = build_row(T, taus, r_target, c_share)
    return (row_, T) if return_T else row_

DESIGNS = {
    "wind": ("ge", wind),
    "pressure": ("le", pres),
    "hazard_count": ("ge", haz),
    "tiv_weighted": ("ge", iexp),
    "TICI": ("ge", tici),
    "oracle": ("ge", L),
}
GRID = [0.10, 0.15, 0.20, 0.25, 0.30]

out = {"funnel": dict(n_landfalls=int(n_landfalls), n_cascade=107, n_attributed=int(n)),
       "n_events": n, "tot_loss": tot_loss, "tot_loss_top": float(L_top.sum()),
       "n_top": n_top, "hi_svi_share": float(hi_paid.sum() / L.sum()),
       "designs": {}}
T_store = {}
for dname, (direction, score) in DESIGNS.items():
    out["designs"][dname] = {}
    for r_ in GRID:
        T, tau = exact_select(score, direction, int(round(r_ * n)))
        T_store[(dname, r_)] = (T.copy(), tau)
        out["designs"][dname][str(int(r_ * 100))] = build_row(T, tau, r_)
for dname in ("wind_pressure", "wind_hazard"):
    s1 = (wind, "ge"); s2 = (pres, "le") if dname == "wind_pressure" else (haz, "ge")
    out["designs"][dname] = {}
    for r_ in GRID:
        row_, T_ = dual(s1[0], s1[1], s2[0], s2[1], r_, return_T=True)
        T_store[(dname, r_)] = (T_.copy(), row_["threshold"])
        out["designs"][dname][str(int(r_ * 100))] = row_

# IBRA vs oracle over the rate frontier
def ibra(dname):
    vals = []
    for r_ in GRID:
        g = float(out["designs"][dname][str(int(r_ * 100))]["neg_basis"])
        o = float(out["designs"]["oracle"][str(int(r_ * 100))]["neg_basis"])
        vals.append(max(g - o, 0.0))
    return float(np.trapezoid(vals, GRID))
out["ibra"] = {d: ibra(d) for d in out["designs"] if d != "oracle"}

# budget sensitivity for key designs
out["budgets"] = {}
for dname in ("wind", "pressure", "TICI", "wind_pressure"):
    out["budgets"][dname] = {}
    for c_share in (0.02, 0.05, 0.10, 0.15):
        r_ = 0.25
        T, tau = T_store[(dname, r_)]
        out["budgets"][dname][str(int(c_share * 100))] = build_row(T, tau, r_, c_share)

# OOS: train <=2014, test >=2015
tr_mask = t.year.values <= 2014
te_mask = ~tr_mask
out["oos"] = {}
for dname, (direction, score) in DESIGNS.items():
    if dname == "oracle":
        continue
    r_ = 0.25
    n_trig_tr = int(round(r_ * tr_mask.sum()))
    sc_tr = score[tr_mask]
    order = np.lexsort((rng.permutation(int(tr_mask.sum())),
                        sc_tr if direction == "ge" else -sc_tr))
    tau_tr = float(np.sort(sc_tr)[-n_trig_tr] if direction == "ge" else np.sort(sc_tr)[n_trig_tr - 1])
    sc_te = score[te_mask]
    T_te = (sc_te >= tau_tr) if direction == "ge" else (sc_te <= tau_tr)
    p_te = int(T_te.sum())
    top_te = top_mask[te_mask]
    neg_te = float(L[te_mask][top_te & (~T_te)].sum() / L[te_mask][top_te].sum()) if p_te else np.nan
    out["oos"][dname] = dict(tau_train=tau_tr, n_te=int(te_mask.sum()), p_te=p_te,
                             rate_te=float(p_te / te_mask.sum()),
                             neg_basis_te=neg_te if p_te else None)
# LOOCV for wind, pressure & TICI at 25%
for dname in ("wind", "pressure", "TICI"):
    direction, score = DESIGNS[dname]
    r_ = 0.25
    negs = []
    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        sc = score[mask]
        n_trig = int(round(r_ * mask.sum()))
        order = np.lexsort((rng.permutation(int(mask.sum())), sc if direction == "ge" else -sc))
        tau = float(np.sort(sc)[-n_trig] if direction == "ge" else np.sort(sc)[n_trig - 1])
        trig = (score[i] >= tau) if direction == "ge" else (score[i] <= tau)
        if top_mask[i] and not trig:
            negs.append(L[i])
        denom = L_top.sum() - (L[i] if top_mask[i] else 0)
    out["loocv"] = out.get("loocv", {})
    out["loocv"][dname] = float(sum(negs) / (L_top.sum() * (n_top - 1) / n_top))

# top-10 hit matrix at 25%
top10 = t.nlargest(10, "paid_attr")
hit = {}
for dname in ["wind", "pressure", "hazard_count", "tiv_weighted", "TICI",
              "wind_pressure", "wind_hazard"]:
    T, tau = T_store[(dname, 0.25)]
    hit[dname] = {}
    for _, row in top10.iterrows():
        i = int(row.name)
        hit[dname][row["name"]] = int(T[i])
out["hit_matrix"] = dict(events=[f"{r['name']} ({int(r['year'])}): ${r['paid_attr']/1e9:.2f}B"
                                 for _, r in top10.iterrows()],
                         hits=hit)
out["T25"] = {f"{d[0]}@{int(d[1]*100)}": T_store[d][0].tolist()
              for d in T_store if d[1] == 0.25}

# stepped vs binary at equal EL for wind
r_ = 0.25
T, tau = T_store[("wind", r_)]
row_bin = build_row(T, tau, r_)
# stepped: linear ramp 100-130 kt, calibrated to same p and same EL
p = int(T.sum())
F_bin = 0.02 * tot_loss / p
T_step = np.zeros(n)
for i in np.where(T == 1)[0]:
    w = wind[i]
    T_step[i] = np.clip((w - 100.0) / 30.0, 0.05, 1.0) if w < 130 else 1.0
F_step = F_bin * p / T_step.sum()
row_step = build_row(T_step, tau, r_)
out["stepped"] = dict(binary=row_bin, stepped=row_step, face_step=float(F_step))

json.dump(out, open(f"{RES}/results_topic2_v2.json", "w"), indent=2)
print("funnel:", out["funnel"])
print("tot_loss $B:", round(tot_loss / 1e9, 2), "n events:", n)
print("\nnegBasis by design/rate (25% row highlighted):")
for dname in ("wind", "pressure", "hazard_count", "tiv_weighted", "TICI",
              "wind_pressure", "wind_hazard", "oracle"):
    row = out["designs"][dname]
    print(f"  {dname:14s} " + " ".join(f"{k}%:{v['neg_basis']:.3f}" for k, v in row.items()))
print("\nCoC multiples (25%):")
for dname in ("wind", "pressure", "TICI", "oracle"):
    print(f"  {dname:14s} {out['designs'][dname]['25']['pricing']['coc']}")
print("\nIBRA:", {k: round(v, 3) for k, v in out["ibra"].items()})
print("\nOOS (25%):", {k: dict(rate_te=round(v["rate_te"], 3), neg_te=None if v["neg_basis_te"] is None else round(v["neg_basis_te"], 3)) for k, v in out["oos"].items()})
print("\nLOOCV:", out.get("loocv"))
print("\nstepped negBasis: binary", round(row_bin["neg_basis"], 3), "vs stepped", round(row_step["neg_basis"], 3))
print("DONE")
