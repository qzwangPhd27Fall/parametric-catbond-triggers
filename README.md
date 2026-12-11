# Parametric Cat Bond Triggers for Cascading TC Flood Losses

**Designing Parametric Catastrophe Bonds for Cascading Tropical-Cyclone Flood Losses: Track-Integrated Triggers, Basis Risk, and Equity under Equal Expected Loss**

Qinzheng Wang — School of Insurance and Actuarial Science, University of International Business and Economics (UIBE)

[`paper/topic2_catbond.pdf`](paper/topic2_catbond.pdf) — working paper (December 2026)

## Overview

Tropical cyclones generate most of their U.S. insured flood losses far from the
landfall point — inland freshwater flooding, stalled-storm rainfall, and extratropical
transitions. Yet parametric cat bonds are almost universally triggered on
single-station coastal wind. This paper rebuilds the event catalog with a
**track-band attribution rule** (HURDAT2 six-hourly tracks × NFIP county-day claims)
and evaluates seven trigger architectures — including a novel
**Track-Integrated Cascade Index (TICI)** — at exactly aligned trigger rates and equal
expected loss, validated out-of-sample and by leave-one-out.

Three hypotheses:

- **H1 (crowding-out):** at equal expected loss, broad low-information triggers dilute
  the face amount so marginal low-loss events crowd out catastrophe coverage.
- **H2 (integrated intensity):** the loss-relevant state is the intensity integrated
  *along the inland track* and weighted by exposure, not any coastal scalar.
- **H3 (structure is not breadth):** payout smoothing (stepped vs binary) cannot
  reduce negative basis at equal rate and expected loss.

## Headline results

- **Track-band attribution** reproduces true event magnitudes: Katrina $15.9B, Sandy
  $8.6B, Helene $6.7B (the naive national 7-day window misses Helene's Appalachian
  flooding entirely).
- **TICI with a quadratic pressure-deficit term (γ = 2)** cuts negative basis at the
  25% trigger rate to **0.034**, versus 0.092 for central pressure and 0.239 for wind —
  a 65% reduction. The gain survives **out-of-sample validation (0.029, train
  1990–2014 → test 2015–2024)** and **leave-one-out (0.034)**.
- TICI-γ² fires on **all ten largest events** (Katrina, Sandy, Helene, Harvey, Ian,
  Ike, Ivan, Ida, Irene, Milton); wind misses Sandy/Ike/Irene; pressure misses Ike/Irene.
- **H1 confirmed:** hazard-count and TIV-weighted designs miss 71–86% of top-quartile
  losses at the 20% rate — false-positive crowding-out (Proposition 1).
- **H3 confirmed:** stepped payouts leave negative basis unchanged (0.239 vs 0.239)
  and raise uncovered catastrophe exposure by 52%.
- Corrected cost-of-capital pricing multiples (1.15–1.36 at p = 26/103) and Wang
  transforms close the pricing exercise.

## Data

| Source | Files | Use |
|---|---|---|
| FEMA OpenFEMA | `FimaNfipClaimsV3.parquet` | paid claims at county-day resolution |
| NOAA HURDAT2 | `hurdat2_atlantic.txt` | 6-hourly best tracks, central pressure |
| NOAA Storm Events | county-day hazard records | hazard-count / exposure-weighted triggers |
| CDC/ATSDR SVI 2020 | `svi2020_us_county.csv` | high-SVI equity coverage |
| OpenFEMA Policies | `FimaNfipPoliciesV3.parquet` | county TIV for exposure weights |

## Reproduction

```bash
python -m venv venv && source venv/bin/activate
pip install pandas numpy scipy matplotlib duckdb pyarrow statsmodels

mkdir -p data/raw data/intermediate data/clean
# download the sources above into data/raw/

python code/6e_HurdatParse.py        # HURDAT2 parsing
python code/6f_CascadeEvents.py      # landfall catalog (196 events)
python code/6t_TrackAttribution.py   # track-band attribution (R=500km, window [-1,+5]d)
python code/6u_TriggerEngine2.py     # 7 triggers + oracle: negBasis/IBRA/OOS/LOOCV/pricing
python code/6x_TiciGamma.py          # TICI exponent sweep (gamma = 1, 1.5, 2)
python code/6v_RunRobustness.py      # R = 300/800 km attribution variants
python code/6w_RobustnessEval.py     # robustness table
python code/6q2_MakeTables.py        # Tables 1--6 -> results/tables/
python code/6p2_Figures.py           # Figures 1--4 -> results/figures/
python code/6z_AppendixC.py          # top-20 event table (Appendix C)
```

All random numbers use seed `20261211`; all headline numbers come from
`results/tables/results_topic2_v2.json`, `robustness_v2.json`, and
`tici_gamma_v2.json`.

## Repository structure

```
paper/            LaTeX source, compiled PDF, BibTeX
code/             full analysis pipeline (numbered by stage)
results/tables/   Tables 1--6, Appendix C, headline-number JSONs
results/figures/  Figures 1--4
```

## Citation

```bibtex
@unpublished{wang2026catbond,
  author = {Wang, Qinzheng},
  title  = {Designing Parametric Catastrophe Bonds for Cascading
            Tropical-Cyclone Flood Losses: Track-Integrated Triggers,
            Basis Risk, and Equity under Equal Expected Loss},
  note   = {Working paper, University of International Business and Economics},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE). All data are public-domain government releases
(FEMA, NOAA, CDC); see the sources above for their terms.
