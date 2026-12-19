import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys, os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "sim"))
import ccrr_sim as P
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.1, "lines.markersize": 3.5, "savefig.dpi": 600, "axes.grid": True, "grid.alpha": 0.3})
W1, W2 = 3.5, 7.16          # IEEE single / double column width (in)
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig); print("saved", name)
M = ["THR30", "THR50", "ERDELJ", "ERDELJ_D", "CASCADE", "PHERR", "RISK_IND", "CCRR", "IDEAL"]
LAB = {"THR30": "THR-30", "THR50": "THR-50", "ERDELJ": "Erdelj", "ERDELJ_D": "Erdelj-D", "CASCADE": "Cascade",
       "PHERR": "PHERR", "RISK_IND": "Risk-Ind", "CCRR": "CCRR", "IDEAL": "Ideal"}
STY = {"THR30": ("#9e9e9e", "v", ":"), "THR50": ("#616161", "^", ":"), "ERDELJ": ("#1f77b4", "s", "--"),
       "ERDELJ_D": ("#17becf", "D", "--"), "CASCADE": ("#8c564b", "P", "-."), "PHERR": ("#ff7f0e", "X", "-."),
       "RISK_IND": ("#2ca02c", "o", "-"), "CCRR": ("#d62728", "*", "-"), "IDEAL": ("#000000", "", ":")}

def fig1(cfg=None):
    cfg = cfg or dict(P.DEFAULTS); sc = P.get_scenario(cfg, OUT); T = sc.ter; pts = np.array(sc.locs)
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    x0, x1 = pts[:, 0].min() - 1500, pts[:, 0].max() + 1500; y0, y1 = pts[:, 1].min() - 2500, pts[:, 1].max() + 2500
    ix = (T.xs >= x0) & (T.xs <= x1); iy = (T.ys >= y0) & (T.ys <= y1)
    cs = ax[0].contourf(T.xs[ix] / 1e3, T.ys[iy] / 1e3, T.z[np.ix_(iy, ix)], 24, cmap="terrain")
    ax[0].contour(T.xs[ix] / 1e3, T.ys[iy] / 1e3, T.z[np.ix_(iy, ix)], 12, colors="k", linewidths=0.2, alpha=0.4)
    cb = fig.colorbar(cs, ax=ax[0], fraction=0.04, pad=0.02); cb.set_label("Elevation (m)")
    ax[0].plot(pts[:, 0] / 1e3, pts[:, 1] / 1e3, "k-", lw=0.9)
    ax[0].plot(pts[1:-1, 0] / 1e3, pts[1:-1, 1] / 1e3, "o", mfc="w", mec="k", ms=4.5)
    ax[0].plot(pts[0, 0] / 1e3, pts[0, 1] / 1e3, "s", c="#1f77b4", ms=6); ax[0].plot(pts[-1, 0] / 1e3, pts[-1, 1] / 1e3, "^", c="#d62728", ms=6)
    ax[0].annotate("A (command post,\nbattery station)", (pts[0, 0] / 1e3, pts[0, 1] / 1e3), xytext=(2, -14), textcoords="offset points", fontsize=6.5)
    ax[0].annotate("B (incident site)", (pts[-1, 0] / 1e3, pts[-1, 1] / 1e3), xytext=(-40, 8), textcoords="offset points", fontsize=6.5)
    for i in range(1, len(pts) - 1): ax[0].annotate(f"R{i}", (pts[i, 0] / 1e3, pts[i, 1] / 1e3), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
    ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("y (km)"); ax[0].set_aspect("equal"); ax[0].grid(False); ax[0].set_title("(a)", fontsize=8)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    tt = np.linspace(0, 1, 300); prof, dd = [], []
    for i in range(len(pts) - 1):
        xs = pts[i, 0] + (pts[i + 1, 0] - pts[i, 0]) * tt; ys = pts[i, 1] + (pts[i + 1, 1] - pts[i, 1]) * tt
        prof += list(T.h(xs, ys)); dd += list(d[i] + (d[i + 1] - d[i]) * tt)
    prof = np.array(prof); dd = np.array(dd) / 1e3
    ax[1].fill_between(dd, prof, prof.min() - 80, color="#d9c7a3", lw=0); ax[1].plot(dd, prof, c="#8c6d3f", lw=0.7)
    ax[1].plot(d / 1e3, pts[:, 2], "k--", lw=0.8)
    ax[1].plot(d[1:-1] / 1e3, pts[1:-1, 2], "o", mfc="w", mec="k", ms=4.5)
    ax[1].plot(d[0] / 1e3, pts[0, 2], "s", c="#1f77b4", ms=6); ax[1].plot(d[-1] / 1e3, pts[-1, 2], "^", c="#d62728", ms=6)
    snr = sc.summary()["chain_snr_db"]
    for i in range(len(pts) - 1):
        ax[1].text((d[i] + d[i + 1]) / 2e3, max(pts[i, 2], pts[i + 1, 2]) + 40, f"{snr[i]:.0f} dB", ha="center", fontsize=6)
    ax[1].set_xlabel("Distance along the chain (km)"); ax[1].set_ylabel("Altitude (m a.s.l.)"); ax[1].set_title("(b)", fontsize=8)
    ax[1].set_ylim(prof.min() - 80, max(prof.max(), pts[:, 2].max()) + 150)
    fig.tight_layout(); save(fig, "fig1_scenario")
    json.dump(sc.summary(), open(os.path.join(OUT, "fig1_scenario.json"), "w"), indent=1)

class Trace(P.Sim):
    """CCRR run that records the state of the farthest relay position and uplink deliveries."""
    def __init__(self, cfg, *a, **k):
        self.kk = cfg["K"] - 1; self.log = []; self.ev = []; self.up = []; self.t_start = None
        super().__init__(cfg, *a, **k)
    def _launch(self, u, k, successor=False):
        if k == self.kk and self.t_start is not None and self.serving[k] is not None:
            v = self.uavs[self.serving[k]]
            self.ev.append(("launch", self.t, u.id, self.deadline(v, k, 0.0), self.deadline(v, k, self.z_chain), v.id))
        return super()._launch(u, k, successor)
    def _arrive(self, u):
        if u.slot == self.kk and self.t_start is not None: self.ev.append(("arrive", self.t, u.id))
        return super()._arrive(u)
    def _depart(self, u, announced, forced=False):
        if u.slot == self.kk and self.serving[u.slot] == u.id and self.t_start is not None:
            self.ev.append(("depart", self.t, u.id, forced))
        return super()._depart(u, announced, forced)
    def deliver(self, pkt, t_now):
        if pkt[1] == "tele" and self.t_start is not None: self.up.append(t_now)
        return super().deliver(pkt, t_now)
    def decide(self):
        super().decide()
        i = int(round(self.t / self.cfg["dt"]))
        if self.t_start is not None and i % 10 == 0:
            ids = [self.serving[self.kk], self.successor[self.kk]]
            row = {"t": self.t}
            for u in self.uavs:
                if u.state in (P.SERVING, P.WAITING, P.OUT) and u.slot == self.kk: row[u.id] = self.soc_rep(u)
            self.log.append(row)

def fig2(seed=0, method="CCRR", over=None, t_mission=6000.0):
    cfg = dict(P.DEFAULTS); cfg.update({"eps_chain": 0.1, "early_h": 1e9, "eps_crash": 0.2, "t_mission": t_mission}); cfg.update(over or {})
    sc = P.get_scenario(cfg, OUT)
    runs = {}
    for m in (method, method + "_noAnnounce"):
        s = Trace(cfg, sc, m, seed); s.run(); runs[m] = s
    s = runs[method]
    L = [e for e in s.ev if e[0] == "launch"]
    if not L: print("no rotation of the far relay in this window; increase t_mission"); return
    lead = s.lead(s.kk)
    normal = [e for e in L if e[4] - e[1] <= lead + 60 and e[1] > s.t_start + 600]   # deadline-driven, not early
    la = (normal or L)[0]; t_l, uid_new, Dsafe, Dplan, uid_old = la[1], la[2], la[3], la[4], la[5]
    arr = next(e for e in s.ev if e[0] == "arrive" and e[2] == uid_new)[1]
    dep = next(e for e in s.ev if e[0] == "depart" and e[1] >= arr)
    t0, t1 = max(t_l - 150, s.t_start + 30), max(dep[1], Dsafe) + 150
    df = pd.DataFrame(s.log); df = df[(df.t >= t0) & (df.t <= t1)]
    fig, ax = plt.subplots(2, 1, figsize=(W1, 3.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot((df.t - t_l) / 60, 100 * df[uid_old], c="#1f77b4", label="outgoing relay")
    ax[0].plot((df.t - t_l) / 60, 100 * df[uid_new], c="#d62728", label="incoming relay")
    for x, lab, ls in [(t_l, "successor\nlaunch", ":"), (arr, "arrival, announcement\nand departure (1 s)", "-")]:
        ax[0].axvline((x - t_l) / 60, c="k", ls=ls, lw=0.7); ax[0].text((x - t_l) / 60 + 0.15, 104, lab, fontsize=5.5, ha="left", va="top")
    ax[0].axvline((Dplan - t_l) / 60, c="#2ca02c", ls="-.", lw=0.8); ax[0].axvline((Dsafe - t_l) / 60, c="#ff7f0e", ls="-.", lw=0.8)
    ax[0].text((Dplan - t_l) / 60, 8, r"$D_{plan}$", color="#2ca02c", fontsize=6.5, ha="right")
    ax[0].text((Dsafe - t_l) / 60, 8, r"$D_{safe}$", color="#ff7f0e", fontsize=6.5, ha="left")
    h, l = ax[0].get_legend_handles_labels(); u = dict(zip(l, h)); ax[0].legend(u.values(), u.keys(), loc="lower left")
    ax[0].set_ylabel("Reported SoC (%)"); ax[0].set_ylim(0, 108)
    bins = np.arange(t0, t1 + 1, 10.0)
    for m, c, lab in [(method, "#d62728", "CCRR"), (method + "_noAnnounce", "#7f7f7f", "without announcement")]:
        h_, _ = np.histogram(runs[m].up, bins); ax[1].step((bins[:-1] - t_l) / 60, h_ / 10.0, where="post", c=c, label=lab, lw=0.8)
    ax[1].set_ylabel("Telemetry at A\n(pkt/s)"); ax[1].set_xlabel("Time from successor launch (min)"); ax[1].legend(loc="lower left")
    ax[1].set_ylim(0, 2.6)
    fig.tight_layout(); save(fig, "fig2_rotation_timeline")
    print({"launch": t_l, "arrive": arr, "depart": dep, "D_plan": Dplan, "D_safe": Dsafe})

def fig3():
    e = pd.read_csv("agg_E1.csv", index_col=0).reindex(M)
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    x = np.arange(len(M)); b = np.zeros(len(M))
    for col, c, lab in [("out_empty_s", "#4c72b0", "empty position"), ("out_stale_s", "#dd8452", "stale route"), ("out_channel_s", "#55a868", "channel")]:
        v = e[col].values / 60; ax.bar(x, v, 0.65, bottom=b, color=c, label=lab, edgecolor="k", lw=0.3); b += v
    ax.set_xticks(x); ax.set_xticklabels([LAB[m] for m in M], rotation=35, ha="right")
    ax.set_ylabel("Outage per 3 h mission (min)"); ax.legend(); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "fig3_outage_cause")

def _lines(ax, df, key, col, methods):
    for m in methods:
        g = df[df.method == m].sort_values(key); c, mk, ls = STY[m]
        ax.plot(g[key], g[col], ls=ls, marker=mk if mk else None, c=c, label=LAB[m], ms=5 if m == "CCRR" else 3.5)

def fig4():
    w = pd.read_csv("agg_wind.csv"); ms = ["ERDELJ", "ERDELJ_D", "CASCADE", "PHERR", "RISK_IND", "CCRR", "IDEAL"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    _lines(ax[0], w, "wind_mean", "continuity", ms); _lines(ax[1], w, "wind_mean", "crashes", ms)
    ax[0].set_ylabel("Continuity"); ax[1].set_ylabel("UAV losses per 3 h mission")
    for a, t in zip(ax, ["(a)", "(b)"]): a.set_xlabel(r"Mean wind speed at 10 m (m s$^{-1}$)"); a.set_xticks([2, 5, 8]); a.set_title(t, fontsize=8)
    ax[0].legend(ncol=2); fig.tight_layout(); save(fig, "fig4_wind")

def fig5():
    p = pd.read_csv("agg_pareto.csv"); fig, ax = plt.subplots(figsize=(W1, 2.5))
    for m in ["ERDELJ", "ERDELJ_D", "PHERR", "RISK_IND", "CCRR"]:
        g = p[p.method == m].sort_values("param", key=lambda x: x.str.split("=").str[-1].astype(float)); c, mk, ls = STY[m]
        ax.plot(g.crashes, g.continuity, ls=ls, marker=mk, c=c, label=LAB[m], ms=5 if m == "CCRR" else 3.5)
    ax.set_xlabel("UAV losses per 3 h mission"); ax.set_ylabel("Continuity"); ax.legend(loc="lower right")
    ax.annotate("better", xy=(0.05, 0.985), xytext=(0.6, 0.86), arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=7)
    fig.tight_layout(); save(fig, "fig5_pareto")

def fig6():
    s = pd.read_csv("agg_S.csv"); k = pd.read_csv("agg_K.csv"); ms = ["ERDELJ_D", "CASCADE", "PHERR", "RISK_IND", "CCRR"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    for a, d, key, xl, t in [(ax[0], s, "S", "Number of spare UAVs $S$", "(a) $K=4$"), (ax[1], k, "K", "Number of relays $K$", "(b) $S=4$")]:
        xs = sorted(d[key].unique()); x = np.arange(len(xs)); wd = 0.16
        for i, m in enumerate(ms):
            v = [d[(d.method == m) & (d[key] == q)].continuity.mean() for q in xs]
            a.bar(x + (i - 2) * wd, v, wd, color=STY[m][0], label=LAB[m], edgecolor="k", lw=0.3)
        a.set_xticks(x); a.set_xticklabels(xs); a.set_xlabel(xl); a.set_ylabel("Continuity"); a.set_ylim(0.5, 1.0); a.set_title(t, fontsize=8); a.grid(axis="x", visible=False)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(); save(fig, "fig6_spares_chain")
