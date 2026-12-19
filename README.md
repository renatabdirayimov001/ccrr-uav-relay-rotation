# CCRR: Chance-Constrained, Chain-Coupled Relay Rotation for Multi-Hop UAV Relay Chains

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25406501.svg)](https://doi.org/10.5281/zenodo.25406501)

Research code and data for the paper

> R. Abdirayimov, *Chance-constrained, chain-coupled relay rotation for battery-limited multi-hop UAV relay chains in emergency communications under wind and battery uncertainty* (submitted to *Ad Hoc Networks*).

Part of the PhD research of **Renat Abdirayimov** (Tashkent University of Information Technologies named after Muhammad al-Khwarizmi).

Code: MIT licence. Data and figures: CC BY 4.0. Archived on Zenodo: [10.5281/zenodo.25406501](https://doi.org/10.5281/zenodo.25406501) (v1.0.0).

---

## Problem

A chain of small multirotor UAVs can restore the link between an emergency command post (A) and an incident site (B) when terrestrial infrastructure is damaged. Each relay hovers for less than an hour, so relays must be rotated with spare UAVs from a battery station at A. The chain is serial: if any position is empty, the whole link is down. Endurance is uncertain (battery-gauge bias, capacity spread, wind), and every rotation is also a routing event.

## CCRR in short

1. **Latest safe departure** of every relay as a chance constraint on landing energy (gauge, capacity, turbulence and return-wind uncertainty).
2. **Planning deadline** with a chain-level risk budget: the successor arrives before the safe departure with probability ≥ 1 − ε_chain/K.
3. **Joint pipeline projection**: idle spares, returning UAVs, station bays and energy-dependent service times are projected over two rotation rounds; a relay is rotated early only if this reduces the projected lateness of the whole chain.
4. **Announced make-before-break handover** with queue hand-off and an urgent-message store.

## Main results (10.4 km mountain chain, K = 4 relays, S = 4 spares, 3 h missions)

| Method | Continuity | UAV losses / 3 h | Longest gap (s) |
|---|---|---|---|
| ERDELJ-D (distance-aware reactive MBB) | 0.956 | 0.23 | 240 |
| RISK-IND (per-UAV chance constraint) | 0.955 | 0.13 | 214 |
| PHERR (deterministic resupply schedule) | 0.911 | 0.47 | 346 |
| CASCADE (cascade replacement) | 0.854 | 1.00 | 581 |
| **CCRR** | **0.975** | **0.00** | **165** |
| IDEAL (oracle) | 1.000 | 0.00 | 1 |

Paired Wilcoxon tests over 30 seeds (common random numbers): CCRR vs. ERDELJ-D p = 0.026, vs. RISK-IND p = 0.0004. With fewer spares or longer chains, CCRR's lead grows to 6.4–16.3 percentage points.

## Repository layout

```
sim/ccrr_sim.py          simulator (v0.3.1): terrain, channel, OLSR/ETX, energy and wind, all methods
notebooks/               Kaggle notebooks
  CCRR_sim_v03_kaggle.ipynb         tuning + experiments E1–E7 for all methods (v0.3)
  CCRR_v031_ccrr_only_kaggle.ipynb  CCRR and ablations rerun with the final planner (v0.3.1)
  CCRR_figures_kaggle.ipynb         paper figures (Fig. 1, 3–6)
  CCRR_fig2_v2_kaggle.ipynb         rotation timeline (Fig. 2)
results/
  v03_baselines/         per-seed results of all baselines, tuning, tuned parameters, scenario
  v031_ccrr/             per-seed results of CCRR and its ablations (final version)
  aggregated/            aggregated tables used for the figures
scripts/stats.py         reproduces the result tables and paired tests from the raw CSVs
scripts/figures.py       figure code
figures/                 paper figures (PDF and PNG)
```

**Versions.** Between v0.3 and v0.3.1 only the CCRR planner changed (early rotation is done only when it reduces the projected lateness). All environment processes (wind, turbulence, batteries, slow fading, traffic) use separate random streams per seed, so the baseline results of v0.3 are identical under v0.3.1 and are paired seed by seed with the v0.3.1 CCRR results.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/stats.py                     # tables and paired tests from the raw results
```

To rerun the simulations, import a notebook into Kaggle, enable Internet (the terrain is downloaded from the public Terrarium elevation tiles) and use *Save Version → Save & Run All*. The full experiment set takes about 3–4 h on 4 CPUs.

A single run from Python:

```python
import sys; sys.path.insert(0, "sim")
import ccrr_sim as P
cfg = dict(P.DEFAULTS, eps_chain=0.1, early_h=1e9, eps_crash=0.2)
sc = P.get_scenario(cfg)
print(P.Sim(cfg, sc, "CCRR", seed=0).run())
```

Methods: `THR30`, `THR50`, `ERDELJ`, `ERDELJ_D`, `CASCADE`, `PHERR`, `RISK_IND`, `IDEAL`, `CCRR`, and ablations `CCRR_noRisk`, `CCRR_noCouple`, `CCRR_noAnnounce`.

## Citation

See `CITATION.cff`. Software and data: R. Abdirayimov, *ccrr-uav-relay-rotation* (v1.0.0), Zenodo, 2026. doi:[10.5281/zenodo.25406501](https://doi.org/10.5281/zenodo.25406501).
