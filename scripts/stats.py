"""Tables and paired tests of the paper from the raw per-seed results. Usage: python scripts/stats.py"""
import glob, json, math, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results"); sys.path.insert(0, os.path.join(ROOT, "sim"))
import ccrr_sim as P

def holm(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty(len(p)); c = 0
    for i, j in enumerate(o): c = max(c, min(1, (len(p) - i) * p[j])); r[j] = c
    return r

def summary(df, by):
    g = df.assign(missions_with_loss=df.crashes > 0).groupby(by, sort=False)
    t = g[["continuity", "max_gap_s", "sorties", "out_empty_s", "out_stale_s", "urgent_ontime"]].mean().round(3)
    t["missions_with_loss"] = g.missions_with_loss.sum(); t["n"] = g.size(); print(t.to_string())

def paired(df, pairs, title):
    c = df.pivot(index="seed", columns="method", values="continuity"); l = df.pivot(index="seed", columns="method", values="crashes") > 0
    rows = []
    for a, b in pairs:
        q = c[[a, b]].dropna(); d = (q[a] - q[b]).values; la, lb = l.loc[q.index, a].astype(bool), l.loc[q.index, b].astype(bool)
        bs = 100 * np.random.default_rng(0).choice(d, (4000, len(d))).mean(1); x, y = int((la & ~lb).sum()), int((~la & lb).sum())
        rows.append(dict(pair=f"{a} - {b}", n=len(d), points=100 * d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         p=wilcoxon(d).pvalue if (d != 0).any() else 1.0, p_loss_mcnemar=binomtest(x, x + y).pvalue if x + y else 1.0))
    t = pd.DataFrame(rows); t.insert(6, "p_holm", holm(t.p)); print(f"\n-- {title}"); print(t.round(4).to_string(index=False))

def pipeline_load(s, S=4, wind=4.0, charge=False):
    """Pipeline load index rho of the paper for a scenario summary (json)."""
    c = P.DEFAULTS; E = c["e_max_wh"] * 3600; K = len(s["slot_dist_km"]); N = 0
    for d, z, a in zip(s["slot_dist_km"], s["slot_msl_m"], s["slot_agl_m"]):
        w = wind * (a / 10) ** c["wind_p"]; h = (z + s["A_msl_m"]) / 2; e = tt = 0
        for th in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            wv = np.array([w * np.cos(th), w * np.sin(th)])
            for u in (np.array([1., 0.]), np.array([-1., 0.])):
                vg = P.ground_speed(u, wv, c); t = d * 1000 / vg
                e += P.p_forward(float(np.hypot(*(vg * u - wv))), c, h) * t / 72; tt += t / 72
        climb = max(z - s["A_msl_m"], 0) * c["mass"] * 9.81 / c["climb_eff"]
        on = (E * (1 - c["reserve"]) - e - climb) / P.p_hover_wind(w, c, z)
        ts = E * (1 - c["reserve"]) / c["p_charge"] if charge else c["t_swap"]
        N += (on + tt + ts) / on
    return N / (K + S)

if __name__ == "__main__":
    J = lambda f: json.load(open(os.path.join(RES, f))); C = lambda f: pd.read_csv(os.path.join(RES, f))
    main = J("campaign1/scenario.json")
    print("Pipeline load:", {k: round(v, 2) for k, v in dict(nominal=pipeline_load(main), wind6=pipeline_load(main, wind=6.), S3=pipeline_load(main, 3),
        km13=pipeline_load(J("campaign1/scenario_13km_K5.json")), km16=pipeline_load(J("campaign1/scenario_16km_K6.json")),
        charging=pipeline_load(main, 6, charge=True)).items()})
    for n, s in J("campaign3/sites.json").items(): print("  ", n, "S=4: %.2f" % pipeline_load(s), "S=2: %.2f" % pipeline_load(s, 2))
    print("\n===== Campaign 1"); E1 = pd.concat([C("campaign1/E1_main.csv"), C("campaign1/E1_main_extra.csv")]); summary(E1, ["method"])
    paired(E1, [("CCRR", m) for m in E1.method.unique() if m != "CCRR"], "nominal setting")
    for f, by in (("E2_wind", "wind_mean"), ("E3_spares", "S"), ("E4_long", "K"), ("E6_charge", None), ("E8_annloss", "ann_loss"), ("E9_sites", "site"), ("E10_windexp", "wind_p")):
        print("\n--", f); summary(C(f"campaign1/{f}.csv"), ([by] if by else []) + ["method"])
    print("\n-- E5_uncert"); summary(C("campaign1/E5_uncert.csv").fillna({"cap_sigma": -1, "plan_unc_scale": -1}), ["cap_sigma", "plan_unc_scale", "method"])
    print("\n-- E7_pareto"); summary(C("campaign1/E7_pareto.csv").fillna({"margin": -1, "eps_ind": -1, "eps_chain": -1}), ["method", "margin", "eps_ind", "eps_chain"])
    PAIRS = [("CCRR_noRisk", "ERDELJ_D_A"), ("CCRR", "CCRR_noCouple"), ("CCRR", "CCRR_noRisk"), ("CCRR", "ERDELJ_D_A")]
    print("\n===== Campaign 2")
    for f in sorted(glob.glob(os.path.join(RES, "campaign2", "C_test_*.csv"))):
        x = pd.read_csv(f); y = x[x.tuned_for != "nominal"]; n = os.path.basename(f)[7:-4]
        print("\n--", n); summary(x, ["tuned_for", "method"]); paired(y, [("CCRR", "RISK_IND_A")] + PAIRS, n + " (tuned for the setting)")
    print("\n===== Campaign 3")
    for f in sorted(glob.glob(os.path.join(RES, "campaign3", "D_test_*.csv"))):
        x = pd.read_csv(f); n = os.path.basename(f)[7:-4]; print("\n--", n); summary(x, ["method"]); paired(x, PAIRS, n)
