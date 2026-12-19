"""Reproduce the result tables of the paper from the raw per-seed CSV files.

Baselines come from the v0.3 run (results/v03_baselines); CCRR and its ablations from the
v0.3.1 run (results/v031_ccrr). Only the CCRR planner changed between the two versions and all
environment processes use common random numbers, so the per-seed baseline results are identical
in both versions and can be paired seed by seed with CCRR.

usage: python scripts/stats.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
B = os.path.join(ROOT, "v03_baselines")
C = os.path.join(ROOT, "v031_ccrr")
KEY = ["continuity", "crashes", "max_gap_s", "n_gaps_60s", "urgent_ontime", "out_stale_s"]
BASE = ["THR30", "THR50", "ERDELJ", "ERDELJ_D", "CASCADE", "PHERR", "RISK_IND", "IDEAL"]


def merged(name):
    b = pd.read_csv(os.path.join(B, name + ".csv"))
    b = b[~b.method.str.startswith("CCRR")]
    c = pd.read_csv(os.path.join(C, name + "_ccrr.csv"))
    return pd.concat([b, c], ignore_index=True)


def boot(x, n=2000):
    x = np.asarray(x, float)
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def paired(df, by=None):
    rows = []
    groups = [(None, df)] if by is None else list(df.groupby(by))
    for key, g in groups:
        p = g.pivot_table(index="seed", columns="method", values="continuity")
        q = g.pivot_table(index="seed", columns="method", values="crashes")
        for m in p.columns:
            if m == "CCRR":
                continue
            d = (p["CCRR"] - p[m]).dropna()
            mu, lo, hi = boot(d)
            pv = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            rows.append({by or "exp": key, "vs": m, "d_cont": mu, "lo": lo, "hi": hi, "p": pv,
                         "d_losses": (q["CCRR"] - q[m]).mean()})
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    E1 = merged("E1_main")
    print("== Table: main comparison E1"); print(E1.groupby("method")[KEY].mean().round(3))
    print("== Table: paired CCRR - baseline (E1)"); print(paired(E1))
    for name, by in [("E2_wind", "wind_mean"), ("E3_spares", "S"), ("E4_K", "K"),
                     ("E5_uncert", "cap_sigma"), ("E6_charge", None)]:
        d = merged(name)
        print(f"== {name}")
        print(d.groupby(["method"] + ([by] if by else []))[["continuity", "crashes"]].mean().round(3))
        print(paired(d, by))
    E7 = pd.read_csv(os.path.join(C, "E7_pareto_ccrr.csv"))
    print("== E7 CCRR Pareto"); print(E7.groupby("eps_crash")[["continuity", "crashes"]].mean().round(3))
