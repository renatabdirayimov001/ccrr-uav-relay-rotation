# Chain-coupled relay rotation (CCRR) for multi-hop UAV relay chains

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25406501.svg)](https://doi.org/10.5281/zenodo.25406501)

Simulator, Kaggle notebooks and raw per-seed results for the paper

> R. Abdirayimov, *Chain-coupled relay rotation for battery-limited multi-hop UAV relay chains in emergency communications: when does coordinating the spare pipeline pay off?*

Part of the PhD research of **Renat Abdirayimov**, Tashkent University of Information Technologies named after Muhammad al-Khwarizmi.
Code: MIT licence. Data and figures: CC BY 4.0.

## Problem

A chain of small multirotor UAVs can restore the link between a command post and an incident site. Every relay must be replaced several times per mission by spare UAVs, and one empty position breaks the whole link. When must these rotations be coordinated, and when is an independent rule with a fixed energy margin enough?

CCRR projects the shared pipeline (idle spares, returning UAVs, station bays) over two rotation rounds, rotates a relay early only if this reduces the lateness of the whole chain, and announces joins and departures. The departure deadlines use a chance constraint (CCRR) or a fixed margin (CCRR-M).

## Main results

Mean continuity, 50 unseen seeds per row. ERDELJ-D+A is the strongest uncoupled baseline and has the same network functions as CCRR.

| Setting | Pipeline load | ERDELJ-D+A | CCRR-M | CCRR |
|---|---|---|---|---|
| Nominal (K=4, S=4, 10.4 km, wind 4 m/s) | 0.77 | 0.997 | 0.998 | 0.996 |
| Wind 6 m/s | 0.82 | 0.953 | 0.960 | 0.842 |
| S=3 | 0.88 | 0.917 | 0.962 | 0.969 |
| 13 km, K=5 | 0.94 | 0.788 | 0.833 | 0.886 |
| 16 km, K=6 | 1.20 | 0.421 | 0.502 | 0.462 |
| Charging station, S=6 | 1.34 | 0.549 | 0.650 | 0.658 |
| Ugam, S=2 | 0.96 | 0.825 | 0.929 | 0.947 |
| Pskem, S=2 | 0.97 | 0.884 | 0.910 | 0.933 |
| Chimgan, S=2 | 0.99 | 0.827 | 0.881 | 0.919 |
| Kamchik, S=2 | 1.05 | 0.761 | 0.799 | 0.838 |

Coupling pays off when spares are scarce. With ample spares a tuned fixed margin is as good. In strong wind the chance constraint avoids UAV losses but costs continuity.

## Layout

```
sim/ccrr_sim.py        simulator v0.4
notebooks/             campaign1.ipynb (PART 1-4), campaign2.ipynb (PART 5-7), campaign3.ipynb
results/campaign1/     all methods, tuned once at the nominal setting (test seeds 1000+)
results/campaign2/     tuned separately for each setting (test seeds 2000-2049)
results/campaign3/     scarce spares in four other areas (test seeds 3000-3049)
scripts/stats.py       tables, paired tests and the pipeline load index from the raw results
figures/               figures of the paper
```

Method names in the data: `ERDELJ_D_A` = ERDELJ-D+A, `RISK_IND_A` = RISK-IND+A, `CCRR_noRisk` = CCRR-M, `CCRR_noCouple` = CCRR without coupling, `CCRR_noAnnounce` = CCRR without announcement, `ORACLE` = INFORMED.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/stats.py
```

To rerun the simulations, import a notebook into Kaggle, enable Internet (terrain comes from the public Terrarium elevation tiles) and use *Save Version, Save & Run All*. A part takes about 4 to 7 h on 4 CPUs.

```python
import sys; sys.path.insert(0, "sim")
import ccrr_sim as P
cfg = dict(P.DEFAULTS, eps_chain=0.2, eps_crash=0.2, early_h=1e9)
print(P.Sim(cfg, P.get_scenario(cfg), "CCRR", 1000).run())
```

## Versions

* **v2.0.0**: simulator v0.4 (air-speed limit, air density, lossy one-hop announcements, network functions for the baselines, shadowing per seed) and three new campaigns. These are the results of the paper.
* **v1.0.0**: simulator v0.3.1. Superseded; its results are not used in the paper.

## Citation

See `CITATION.cff`.
