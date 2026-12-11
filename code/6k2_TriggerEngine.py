#!/usr/bin/env python3
"""
6k2_TriggerEngine.py — Topic 2 trigger-comparison engine (aligned rates)

Six designs at exactly aligned trigger-rate grid {10,15,20,25,30}%:
  wind | pressure | hazard-count | TIV-weighted | wind-OR-hazard | wind-OR-pressure
Metrics per design/rate: negBasis (bootstrap 95% CI), uncovered severity,
posBasis, pos-waste, hedge efficiency (var/VaR95/TVaR95 reduction, corr),
CoC pricing (r in 5/8/10/12%), Wang pricing (lambda in 0.2/0.3/0.4).
Plus stepped (100-130 kt linear) vs binary at equal EL; hi-SVI coverage.

Output: results/tables/results_topic2_master.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)

t = pd.read_parquet(f"{INT}/topic2_event_table.parquet")
n = len(t)
L = t.paid_total.values
wind = t.wind_kt.values
pres = t.pressure_mb.values
iexp = t.iexp.values
hi_paid = t.hi_paid.values
hi_share_all = hi_paid.sum() / L.sum()
tot_loss = L.sum()
years = 35.0
annual_el = tot_loss / years
TARGET_PREM_SHARE = 0.02
top_mask = L >= np.quantile(L, 0.75)

# hazard-count trigger score (from storm_events weights, event-level total)
haz = (t.n_tornado * 3.0 + t.n_flash * 1.0 + t.n_thunderwind * 0.5).values

def vaR(x, q):
    return np.quantile(x, q)

def tvar(x, q):
    thr = np.quantile(x, q)
    return x[x >= thr].mean()

def exact_select(score, direction, n_trig):
    """Select exactly n_trig events by score (with deterministic random tiebreak)."""
    order = np.lexsort((rng.permutation(n), score if direction == "ge" else -score))
    T = np.zeros(n)
    T[order[-n_trig:]] = 1.0
    tau = float(np.sort(score)[-n_trig] if direction == "ge" else np.sort(score)[n_trig - 1])
    return T, tau

def design_metrics(score, direction, r_target):
    n_trig = int(round(r_target * n))
    T, tau = exact_select(score, direction, n_trig)
    return build_row(T, tau, r_target)

def build_row(T, tau, r_target):
    p = int(T.sum())
    rate = p / n
    F = TARGET_PREM_SHARE * tot_loss / max(p, 1)
    el = F * p
    payout = F * T
    # negBasis: share of top-quartile losses missed
    neg = L[top_mask & (T == 0)].sum() / L[top_mask].sum()
    # bootstrap 95% CI (event resample within top quartile)
    L_top = L[top_mask]
    T_top = T[top_mask]
    n_top = len(L_top)
    bs = []
    for _ in range(1000):
        b = rng.choice(n_top, n_top, replace=True)
        nb = (L_top[b] * (1 - T_top[b])).sum()
        den = L_top[b].sum()
        bs.append(nb / max(den, 1e-12))
    ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    # uncovered severity (top quartile, per event)
    uncov = L[top_mask] * (1 - T[top_mask])
    # posBasis
    low = ~top_mask
    pos_prob = T[low].mean()
    pos_waste = F * T[low].sum()  # total wasted payout on low-loss events
    # hedge efficiency
    prem_i = F * p / n
    net = L - payout + prem_i
    var_red = 1 - np.var(net) / np.var(L)
    var95_red = 1 - vaR(net, 0.95) / vaR(L, 0.95)
    tvar95_red = 1 - tvar(net, 0.95) / tvar(L, 0.95)
    corr = np.corrcoef(payout, L)[0, 1]
    # pricing
    el_annual = el / years
    coc = {}
    for r_ in (0.05, 0.08, 0.10, 0.12):
        tvar95_p = tvar(payout, 0.95)
        coc[str(int(r_ * 100))] = float((el + r_ * (tvar95_p - el)) / el)
    wang = {}
    for lam in (0.2, 0.3, 0.4):
        q = stats.norm.cdf(stats.norm.ppf(rate) + lam)
        wang[str(lam)] = float(F * q / (F * rate))  # premium multiple over EL
    return dict(rate_target=r_target, n_trig=p, trigger_rate=float(rate),
                threshold=tau if isinstance(tau, tuple) else float(tau),
                face=float(F), el=float(el),
                el_share=float(el / tot_loss), neg_basis=float(neg),
                neg_basis_ci95=ci, uncov_top_mean=float(uncov.mean()),
                uncov_top_sum=float(uncov.sum()), pos_basis_prob=float(pos_prob),
                pos_waste=float(pos_waste),
                hedge=dict(var_red=float(var_red), var95_red=float(var95_red),
                           tvar95_red=float(tvar95_red), corr=float(corr)),
                pricing=dict(coc=coc, wang=wang))

GRID = [0.10, 0.15, 0.20, 0.25, 0.30]

def dual(score1, dir1, score2, dir2, r_target):
    """Grid-search thresholds for OR trigger, then exact-count tiebreak:
    prioritize events satisfying BOTH legs, then tiebreak randomly."""
    n_trig = int(round(r_target * n))
    qgrid = np.arange(0.02, 1.0, 0.02)
    best = None
    for q1 in qgrid:
        tau1 = np.quantile(score1, q1) if dir1 == "ge" else np.quantile(score1, 1 - q1)
        T1 = (score1 >= tau1) if dir1 == "ge" else (score1 <= tau1)
        for q2 in qgrid:
            tau2 = np.quantile(score2, q2) if dir2 == "ge" else np.quantile(score2, 1 - q2)
            T2 = (score2 >= tau2) if dir2 == "ge" else (score2 <= tau2)
            T = (T1 | T2)
            err = abs(T.sum() - n_trig)
            if best is None or err < best[0]:
                best = (err, T1, T2, tau1, tau2)
            if err <= 0.005 * n:
                break
        if best[0] <= 0.005 * n:
            break
    err, T1, T2, tau1, tau2 = best
    assert err <= 0.02 * n, f"dual rate miss: {err:.1f} events at target {r_target}"
    # exact selection: prefer both-leg events, tiebreak deterministic-random
    order = np.lexsort((rng.permutation(n), -(T1.astype(int) + T2.astype(int))))
    T = np.zeros(n)
    T[order[:n_trig]] = 1.0
    return None, T, (float(tau1), float(tau2))

M = dict(meta=dict(n_events=n, years=years, total_loss=float(tot_loss),
                   annual_el=float(annual_el), target_prem_share=TARGET_PREM_SHARE,
                   hi_svi_threshold=0.75, hi_share_all=float(hi_share_all),
                   seed=20261211, n_bootstrap=1000),
         designs={}, stepped={}, decay={}, svi={})

for name, score, direction in [
        ("wind", wind, "ge"), ("pressure", pres, "le"),
        ("hazard", haz, "ge"), ("tivw", iexp, "ge")]:
    M["designs"][name] = {f"{int(r*100)}": design_metrics(score, direction, r) for r in GRID}

M["designs"]["dual_wh"] = {}
M["designs"]["dual_wp"] = {}
for r in GRID:
    _, Td, th = dual(wind, "ge", haz, "ge", r)
    M["designs"]["dual_wh"][f"{int(r*100)}"] = build_row(Td, th, r)
    _, Td, th = dual(wind, "ge", pres, "le", r)
    M["designs"]["dual_wp"][f"{int(r*100)}"] = build_row(Td, th, r)

# ---- stepped payout: s(w) = clip((w-100)/30, 0, 1) ----
s = np.clip((wind - 100.0) / 30.0, 0, 1)
F_s = TARGET_PREM_SHARE * tot_loss / max(s.sum(), 1e-12)
payout_s = F_s * s
el_s = payout_s.sum()
rate_s = float((s > 0).mean())
neg_s = L[top_mask & (s == 0)].sum() / L[top_mask].sum()
uncov_s = L[top_mask] * (1 - s[top_mask])
prem_s = el_s / n
net_s = L - payout_s + prem_s
M["stepped"] = dict(trigger_rate=rate_s, face_per_kt=float(F_s), el=float(el_s),
                    neg_basis=float(neg_s), uncov_top_mean=float(uncov_s.mean()),
                    uncov_top_sum=float(uncov_s.sum()),
                    hedge=dict(var_red=float(1 - np.var(net_s) / np.var(L)),
                               var95_red=float(1 - vaR(net_s, 0.95) / vaR(L, 0.95)),
                               tvar95_red=float(1 - tvar(net_s, 0.95) / tvar(L, 0.95)),
                               corr=float(np.corrcoef(payout_s, L)[0, 1])),
                    n_partial=int((s > 0).sum()))
# binary wind reference at the stepped trigger rate (equal rate, equal EL)
n_s = int((s > 0).sum())
T_bin, tau_bin = exact_select(wind, "ge", n_s)
M["stepped"]["binary_ref"] = build_row(T_bin, tau_bin, float(n_s / n))

# ---- hi-SVI coverage (event-level top-quartile + county-level all-events) ----
n_trig20 = int(round(0.20 * n))
for dname, d in M["designs"].items():
    row20 = d["20"]
    T = None
    # recompute T for each design at rate 20% (exact-select) for coverage
    if dname == "wind":
        T, _ = exact_select(wind, "ge", n_trig20); T = T.astype(bool)
    elif dname == "pressure":
        T, _ = exact_select(pres, "le", n_trig20); T = T.astype(bool)
    elif dname == "hazard":
        T, _ = exact_select(haz, "ge", n_trig20); T = T.astype(bool)
    elif dname == "tivw":
        T, _ = exact_select(iexp, "ge", n_trig20); T = T.astype(bool)
    elif dname == "dual_wh":
        _, Td, _ = dual(wind, "ge", haz, "ge", 0.20); T = Td.astype(bool)
    elif dname == "dual_wp":
        _, Td, _ = dual(wind, "ge", pres, "le", 0.20); T = Td.astype(bool)
    cov_top = hi_paid[top_mask & T].sum() / max(hi_paid[top_mask].sum(), 1e-12)
    cov_all = hi_paid[T].sum() / max(hi_paid.sum(), 1e-12)
    M["svi"][dname] = dict(cov_top=float(cov_top), cov_all=float(cov_all),
                           hi_share_top_quartile=float(hi_paid[top_mask].sum() / L[top_mask].sum()))

# ---- spatial decay: overall + representative storms ----
for b in [0, 50, 100, 200, 300, 500, 800]:
    M["decay"][f"overall_le_{b}"] = float(np.nanmean(t[f"share_le_{b}"]))
reps = {}
for nm in ["KATRINA", "HARVEY", "SANDY", "IKE", "IRENE", "IDA"]:
    r_ = t[t["name"] == nm].sort_values("paid_total", ascending=False).head(1)
    if len(r_):
        reps[nm] = {f"le_{b}": float(r_[f"share_le_{b}"].iloc[0]) for b in [0, 50, 100, 200, 300, 500, 800]}
        reps[nm]["wind_kt"] = float(r_.wind_kt.iloc[0])
        reps[nm]["pressure_mb"] = float(r_.pressure_mb.iloc[0])
        reps[nm]["paid_total"] = float(r_.paid_total.iloc[0])
M["decay"]["representative"] = reps

# ---- assertions ----
for dname, d in M["designs"].items():
    for k, row in d.items():
        expect = round(int(k) / 100 * n) / n
        assert abs(row["trigger_rate"] - expect) <= 1e-9, f"rate miss {dname} {k}: {row['trigger_rate']}"
# all designs share the same achieved rate at each grid point
for k in [str(int(r * 100)) for r in GRID]:
    rates = {dname: round(d[k]["trigger_rate"], 6) for dname, d in M["designs"].items()}
    assert len(set(rates.values())) == 1, f"rate misalignment at {k}: {rates}"
assert abs(M["stepped"]["el"] / tot_loss - TARGET_PREM_SHARE) < 5e-4, "stepped EL not anchored"
print(f"n={n} | total loss ${tot_loss/1e9:.2f}B | annual EL ${annual_el/1e9:.2f}B | hi share all {hi_share_all*100:.1f}%")

with open(f"{RES}/results_topic2_master.json", "w") as f:
    json.dump(M, f, indent=2)

# ---- concise report ----
print("\nnegBasis at 20% (share of top-quartile losses missed):")
for dname, d in M["designs"].items():
    r20 = d["20"]
    print(f"  {dname:10s} rate={r20['trigger_rate']*100:.0f}% neg={r20['neg_basis']*100:5.1f}% "
          f"CI[{r20['neg_basis_ci95'][0]*100:.0f},{r20['neg_basis_ci95'][1]*100:.0f}] "
          f"uncov ${r20['uncov_top_mean']/1e6:.0f}M | varRed {r20['hedge']['var_red']*100:.0f}% "
          f"corr {r20['hedge']['corr']:.2f} | posProb {r20['pos_basis_prob']*100:.1f}%")
print("\nstepped: negBasis", f"{M['stepped']['neg_basis']*100:.1f}%",
      "| varRed", f"{M['stepped']['hedge']['var_red']*100:.0f}%",
      "| corr", f"{M['stepped']['hedge']['corr']:.2f}",
      "| trigger rate", f"{M['stepped']['trigger_rate']*100:.1f}%")
print("\nhi-SVI coverage at 20% trigger rate (top-quartile events):")
for dname, v in M["svi"].items():
    print(f"  {dname:10s} cov_top={v['cov_top']*100:5.1f}%  cov_all={v['cov_all']*100:5.1f}%")
print("\nspatial decay (overall mean share within radius):")
for b in [0, 50, 100, 200, 300, 500, 800]:
    print(f"  {b:4d} km: {M['decay'][f'overall_le_{b}']*100:5.1f}%")
print("\nsaved results_topic2_master.json | DONE")
