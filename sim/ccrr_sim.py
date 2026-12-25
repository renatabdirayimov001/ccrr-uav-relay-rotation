"""
CCRR simulator v0.4
Chance-constrained, chain-coupled relay rotation for battery-limited multi-hop UAV relay
chains in emergency (FVV) communications, evaluated at packet level.

What is new compared with v0.1
  * energy uncertainty: per-UAV battery capacity spread, SoC-gauge bias, power noise (gusts)
  * stochastic wind: mission mean speed ~ Weibull(lambda, c) at 10 m, power-law height profile,
    von Mises prevailing direction, Ornstein-Uhlenbeck fluctuation of speed and direction
  * wind-dependent power: hover P = P_h0 (1 + a_w w^2); forward flight uses the rotary-wing
    power curve (Zeng et al. 2019, scaled) at the air speed |v_ground - w| -> head/tail wind
  * new baselines: THR30, THR50 (greedy SoC threshold, as in ICRA-2023 RRRP baselines),
    CASCADE (Noguchi & Komiya 2019 shift replacement), PHERR (Arribas et al. T-RO 2023,
    deterministic open-loop schedule), RISK_IND (per-UAV chance constraint, ICRA-2023 style)
  * proposed CCRR: quantile (chance-constrained) departure deadlines with a chain-level risk budget,
    EDF spare assignment with joint feasibility projection and early rotation, announced MBB,
    buffer hand-off, urgent store
  * station: parallel chargers/swap bays (station_cap)
  * incident site B optionally snapped to the lowest point within a radius (valley)
  * outage cause logging (empty slot / stale route / channel), multi-hop per-step forwarding with
    per-hop MAC latency (no dt-granularity in delays), routing table recomputed every 0.5 s
v0.3 changes: common random numbers (separate RNG streams for wind, batteries, channel, traffic),
fixed wind regimes (mean speed + OU fluctuation; Weibull draw optional), environmental turbulence per
location, CCRR forecast term for return-wind change over the planning horizon, stricter IDEAL oracle.
v0.4 changes (after internal review): air-speed limit with wind-dependent ground speed and flight time,
altitude-dependent air density and rotor parameters of a 6.5 kg platform, wind-direction uncertainty in the
return-energy risk term, announcements sent as lossy one-hop packets with a geometric initial link estimate,
optional network features (announcement, queue hand-off, urgent store) for any method (suffix _A), one
safety rule for all margin-based methods, per-seed shadowing, an oracle-informed planner with real flights,
mis-specified planner uncertainty, calibration counters (reserve violations, empty-position events).
"""
import math, random, os, time
import numpy as np

DEFAULTS = dict(
    # scenario
    terrain="real", lat_a=41.060, lon_a=70.380, lat_b=41.085, lon_b=70.500,
    K=4, S=4,
    h_ground_a=10.0, h_ground_b=2.0, agl_min=100.0, agl_max=400.0,
    place_along=600.0, place_lateral=1500.0,
    b_snap_radius=400.0, snr_ok=12.0,
    # radio
    f_hz=2.4e9, pt_dbm=27.0, g_dbi=3.0, noise_dbm=-101.0,   # thermal noise over 20 MHz
    bandwidth_mhz=20.0, phy_rate_mbps=6.0, pkt_bytes=256,
    shadow_sigma=3.0, slow_sigma=2.0, slow_tau=5.0, rician_k_db=7.0,
    snr50=8.0, pdr_slope=1.0, mac_tries=4, t_slot_ms=1.5,
    # UAV / energy
    e_max_wh=548.0, p_hover=700.0, p_fly=576.0, v_fly=15.0, mass=6.5, climb_eff=0.7,
    v_air_max=23.0,                  # maximum air speed of the platform (m/s)
    wind_limit=15.0,                 # wind-resistance limit; time above it is reported
    density_altitude=True,           # altitude-dependent air density in the power model
    induced_share=0.75,              # induced share of hover power (multirotor)
    v_induced=5.4,                   # mean induced velocity in hover at sea level (m/s): sqrt(W/(2 rho A)), 6.5 kg, A=0.893 m^2
    safety=0.05,
    plan_period=1.0,                 # period of rotation decisions (s)                     # extra reserve of the common safety rule of margin-based methods
    reserve=0.05,                    # fraction of nominal capacity kept on landing
    cap_sigma=0.05,                  # usable-capacity spread between batteries
    soc_bias_sigma=0.03,             # SoC gauge bias (fraction of nominal capacity)
    gust_cv=0.05, gust_tau=30.0,     # multiplicative power noise (turbulence)
    a_wind=0.0021,                   # hover power increase: +30 % at 12 m/s
    # wind
    wind_fixed=True, wind_mean=4.0, wind_lambda=5.0, wind_c=2.0, wind_href=10.0, wind_p=0.143,
    wind_cv=0.30, wind_tau=600.0, dir_sigma=0.4, dir_tau=900.0, wind_meas_sigma=1.0,
    # station
    station_mode="swap", t_swap=180.0, p_charge=550.0, station_cap=1,
    # networking
    dt=0.1, hello_T=1.0, hello_timeout=3.0, accept_hellos=2, route_period=0.5,
    tele_rate=2.0, cmd_rate=1.0, urgent_rate=0.2,
    urgent_deadline=2.0, ttl_default=2.0, ttl_store=60.0, queue_cap=300, tx_per_step=30,
    # mission
    t_mission=3 * 3600.0, gap_threshold=2.0,
    # method parameters
    erdelj_req=0.45, margin=0.05, cascade_ct=0.60, pherr_margin=0.05,
    eps_ind=0.05, eps_chain=0.10, eps_crash=0.05,
    plan_unc_scale=1.0,              # planner's assumed uncertainty / true uncertainty (mis-specification)
    ann_tries=3, ann_loss=0.0,       # announcement retransmissions and extra loss probability
    t_settle=10.0, t_guard=20.0, t_overlap=1.0, early_h=900.0, proj_rounds=2, early_rule="improve",
)

METHODS = ["THR30", "THR50", "ERDELJ", "ERDELJ_D", "ERDELJ_D_A", "CASCADE", "PHERR", "RISK_IND", "RISK_IND_A",
           "ORACLE", "IDEAL", "CCRR"]
ABLATIONS = ["CCRR_noRisk", "CCRR_noCouple", "CCRR_noAnnounce"]

def zq(eps):
    """Upper standard-normal quantile z such that P(Z > z) = eps."""
    from statistics import NormalDist
    return NormalDist().inv_cdf(1 - max(min(eps, 0.5), 1e-6))

# ----------------------------------------------------------------------------
# Terrain (unchanged from v0.1)
# ----------------------------------------------------------------------------
class Terrain:
    def __init__(self, cfg, seed=0, cache_dir="."):
        self.cfg = cfg
        lat0, lon0 = cfg["lat_a"], cfg["lon_a"]
        self.lat0, self.lon0 = lat0, lon0
        self.mx = 111320.0 * math.cos(math.radians(lat0)); self.my = 110540.0
        self.source = "synthetic"
        if cfg["terrain"] == "real":
            try:
                self._load_terrarium(cache_dir); self.source = "terrarium"
            except Exception as e:
                print("[terrain] real DEM unavailable (%s); using synthetic" % e)
                self._synthetic(seed)
        else:
            self._synthetic(seed)

    def ll2xy(self, lat, lon):
        return ((lon - self.lon0) * self.mx, (lat - self.lat0) * self.my)

    def _synthetic(self, seed):
        rng = np.random.default_rng(1234 + seed)
        xb, yb = self.ll2xy(self.cfg["lat_b"], self.cfg["lon_b"])
        L = max(abs(xb), abs(yb)) + 4000
        n = 600
        xs = np.linspace(-3000, L, n); ys = np.linspace(-3000 - abs(yb), L, n)
        X, Y = np.meshgrid(xs, ys)
        z = 1200 + 0.02 * X
        for _ in range(6):
            c = rng.uniform(1500, L - 1500); w = rng.uniform(300, 900); hgt = rng.uniform(200, 700)
            ang = rng.uniform(-0.6, 0.6)
            z += hgt * np.exp(-(((X - c) * math.cos(ang) + Y * math.sin(ang)) / w) ** 2)
        z += 40 * rng.standard_normal(z.shape)
        self.xs, self.ys, self.z = xs, ys, z

    def _load_terrarium(self, cache_dir):
        from PIL import Image
        import urllib.request
        lats = [self.cfg["lat_a"], self.cfg["lat_b"]]; lons = [self.cfg["lon_a"], self.cfg["lon_b"]]
        pad = 0.04
        lat_min, lat_max = min(lats) - pad, max(lats) + pad
        lon_min, lon_max = min(lons) - pad, max(lons) + pad
        zoom = 12
        def tile(lat, lon):
            n = 2 ** zoom
            return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
        x0, y0 = tile(lat_max, lon_min); x1, y1 = tile(lat_min, lon_max)
        tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y0), int(y1)
        W = (tx1 - tx0 + 1) * 256; H = (ty1 - ty0 + 1) * 256
        mosaic = np.zeros((H, W), dtype=np.float32)
        os.makedirs(os.path.join(cache_dir, "tiles"), exist_ok=True)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                fn = os.path.join(cache_dir, "tiles", "%d_%d_%d.png" % (zoom, tx, ty))
                if not os.path.exists(fn):
                    url = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/%d/%d/%d.png" % (zoom, tx, ty)
                    urllib.request.urlretrieve(url, fn)
                im = np.asarray(Image.open(fn).convert("RGB")).astype(np.float32)
                el = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
                mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = el
        n = 2 ** zoom
        px = tx0 + (np.arange(W) + 0.5) / 256; py = ty0 + (np.arange(H) + 0.5) / 256
        lon_px = px / n * 360 - 180
        lat_px = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * py / n))))
        xs = np.arange((lon_min - self.lon0) * self.mx, (lon_max - self.lon0) * self.mx, 30.0)
        ys = np.arange((lat_min - self.lat0) * self.my, (lat_max - self.lat0) * self.my, 30.0)
        lon_q = self.lon0 + xs / self.mx; lat_q = self.lat0 + ys / self.my
        ix = np.interp(lon_q, lon_px, np.arange(W))
        iy = np.interp(lat_q, lat_px[::-1], np.arange(H)[::-1])
        IX, IY = np.meshgrid(ix, iy)
        x0i = np.clip(np.floor(IX).astype(int), 0, W - 2); y0i = np.clip(np.floor(IY).astype(int), 0, H - 2)
        fx = IX - x0i; fy = IY - y0i
        z = (mosaic[y0i, x0i] * (1 - fx) * (1 - fy) + mosaic[y0i, x0i + 1] * fx * (1 - fy)
             + mosaic[y0i + 1, x0i] * (1 - fx) * fy + mosaic[y0i + 1, x0i + 1] * fx * fy)
        self.xs, self.ys, self.z = xs, ys, z

    def h(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        fx = np.interp(x, self.xs, np.arange(len(self.xs))); fy = np.interp(y, self.ys, np.arange(len(self.ys)))
        x0 = np.clip(np.floor(fx).astype(int), 0, len(self.xs) - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, len(self.ys) - 2)
        ax = fx - x0; ay = fy - y0; z = self.z
        return (z[y0, x0] * (1 - ax) * (1 - ay) + z[y0, x0 + 1] * ax * (1 - ay)
                + z[y0 + 1, x0] * (1 - ax) * ay + z[y0 + 1, x0 + 1] * ax * ay)

# ----------------------------------------------------------------------------
# Channel
# ----------------------------------------------------------------------------
def knife_edge_db(nu):
    if nu <= -0.78: return 0.0
    return 6.9 + 20 * math.log10(math.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)

def mean_snr(terrain, p, q, cfg, n_samp=64):
    d = max(float(np.linalg.norm(np.asarray(p) - np.asarray(q))), 1.0)
    lam = 3e8 / cfg["f_hz"]
    fspl = 20 * math.log10(4 * math.pi * d / lam)
    t = np.linspace(0.02, 0.98, n_samp)
    xs = p[0] + (q[0] - p[0]) * t; ys = p[1] + (q[1] - p[1]) * t
    los = p[2] + (q[2] - p[2]) * t
    hz = terrain.h(xs, ys)
    d1 = d * t; d2 = d * (1 - t)
    nu = (hz - los) * np.sqrt(2 * (d1 + d2) / (lam * d1 * d2))
    return cfg["pt_dbm"] + 2 * cfg["g_dbi"] - fspl - knife_edge_db(float(nu.max())) - cfg["noise_dbm"]

def pdr_of_snr(snr, cfg):
    return 1.0 / (1.0 + np.exp(-cfg["pdr_slope"] * (snr - cfg["snr50"])))

# ----------------------------------------------------------------------------
# Rotary-wing power (Zeng, Xu, Zhang 2019), scaled so that P(0) = p_hover
# ----------------------------------------------------------------------------
def air_density(h_msl):
    """ISA troposphere density (kg/m^3) at altitude h (m above sea level)."""
    return 1.225 * max(1.0 - 2.25577e-5 * h_msl, 0.1) ** 4.2559

def _rotor(V, rho, cfg):
    """Rotary-wing power curve in the form of Zeng, Xu and Zhang (2019), expressed relative to sea-level hover power.
    Multirotor hover is dominated by induced power, so the hover split is set to induced_share (momentum theory with
    a figure of merit of about 0.7) instead of Zeng's fixed-wing-rotor values; the parasite term keeps Zeng's
    drag constants relative to hover. Density dependence: blade-profile and parasite ~ rho, induced power and
    mean induced velocity ~ rho^-1/2."""
    U, d0, s_, A = 120.0, 0.6, 0.05, 0.503
    r = rho / 1.225; fi = cfg["induced_share"]
    P0 = (1 - fi) * r; Pi = fi / math.sqrt(r); v0 = cfg["v_induced"] / math.sqrt(r)
    return (P0 * (1 + 3 * V * V / U / U) + Pi * math.sqrt(math.sqrt(1 + V ** 4 / (4 * v0 ** 4)) - V * V / (2 * v0 * v0))
            + 0.5 * d0 * rho * s_ * A * V ** 3 / 168.49)

def p_forward(V, cfg, h_msl=0.0):
    rho = air_density(h_msl) if cfg["density_altitude"] else 1.225
    return cfg["p_hover"] * _rotor(V, rho, cfg) / _rotor(0.0, 1.225, cfg)

def p_hover_wind(w, cfg, h_msl=0.0):
    rho = air_density(h_msl) if cfg["density_altitude"] else 1.225
    return cfg["p_hover"] * _rotor(0.0, rho, cfg) / _rotor(0.0, 1.225, cfg) * (1 + cfg["a_wind"] * w * w)

def ground_speed(dirv, w, cfg):
    """Largest ground speed <= v_fly along unit vector dirv such that the air speed |v d - w| <= v_air_max."""
    dw = float(dirv[0] * w[0] + dirv[1] * w[1]); ww = float(w[0] * w[0] + w[1] * w[1])
    disc = dw * dw - ww + cfg["v_air_max"] ** 2
    if disc < 0: return 1.0                                   # cannot hold the track: crawl
    return max(1.0, min(cfg["v_fly"], dw + math.sqrt(disc)))

# ----------------------------------------------------------------------------
# Scenario
# ----------------------------------------------------------------------------
class Scenario:
    def __init__(self, cfg, seed=0, cache_dir="."):
        self.cfg = cfg
        self.ter = Terrain(cfg, seed, cache_dir)
        xb0, yb0 = self.ter.ll2xy(cfg["lat_b"], cfg["lon_b"])
        self.b_snapped = False
        cands = [(xb0, yb0)]
        R = cfg["b_snap_radius"]
        if R > 0:
            g = np.arange(-R, R + 1, 30.0)
            best, bz = None, 1e9
            for dx in g:
                for dy in g:
                    if dx * dx + dy * dy > R * R: continue
                    z = float(self.ter.h(xb0 + dx, yb0 + dy))
                    if z < bz: bz, best = z, (xb0 + dx, yb0 + dy)
            cands = [best, (xb0, yb0)]
        for i, (xb, yb) in enumerate(cands):
            self._place(xb, yb)
            if min(self.chain_snr()) >= cfg["snr_ok"] or i == len(cands) - 1:
                self.b_snapped = (R > 0 and i == 0)
                break
        L = len(self.locs)
        self.snr_mean = np.full((L, L), -50.0); self.snr_geo = np.full((L, L), -50.0)
        lam = 3e8 / cfg["f_hz"]
        for i in range(L):
            for j in range(i + 1, L):
                self.snr_mean[i, j] = self.snr_mean[j, i] = mean_snr(self.ter, self.locs[i], self.locs[j], cfg)
                d = max(float(np.linalg.norm(self.locs[i] - self.locs[j])), 1.0)
                g = cfg["pt_dbm"] + 2 * cfg["g_dbi"] - 20 * math.log10(4 * math.pi * d / lam) - cfg["noise_dbm"]
                self.snr_geo[i, j] = self.snr_geo[j, i] = g          # free-space (geometric) estimate
        self.snr0 = self.snr_mean
        self.dist_station = [float(np.linalg.norm(s[:2] - self.A[:2])) for s in self.slots]
        self.dir_station = [(s[:2] - self.A[:2]) / max(np.linalg.norm(s[:2] - self.A[:2]), 1.0) for s in self.slots]
        self.slot_agl = [float(s[2] - self.ter.h(s[0], s[1])) for s in self.slots]
        self.slot_msl = [float(s[2]) for s in self.slots]

    def _place(self, xb, yb):
        cfg = self.cfg
        xa, ya = 0.0, 0.0
        za = float(self.ter.h(xa, ya)) + cfg["h_ground_a"]
        zb = float(self.ter.h(xb, yb)) + cfg["h_ground_b"]
        self.A = np.array([xa, ya, za]); self.B = np.array([xb, yb, zb])
        K = cfg["K"]
        slots = []
        for k in range(1, K + 1):
            f = k / (K + 1); x = xa + f * (xb - xa); y = ya + f * (yb - ya)
            slots.append(np.array([x, y, float(self.ter.h(x, y)) + cfg["agl_min"]]))
        ux, uy = (xb - xa), (yb - ya); Lab = math.hypot(ux, uy); ux /= Lab; uy /= Lab
        nx, ny = -uy, ux
        base = [np.array(s_) for s_ in slots]
        along = np.arange(-cfg["place_along"], cfg["place_along"] + 1, 200.0)
        lat_ = np.arange(-cfg["place_lateral"], cfg["place_lateral"] + 1, 250.0)
        agls = np.arange(cfg["agl_min"], cfg["agl_max"] + 1, 50.0)
        for _ in range(3):
            for k in range(K):
                pts = [self.A] + slots + [self.B]
                best, bestv = None, -1e9
                for da in along:
                    for dl in lat_:
                        x = base[k][0] + da * ux + dl * nx; y = base[k][1] + da * uy + dl * ny
                        hz = float(self.ter.h(x, y))
                        for agl in agls:
                            p = np.array([x, y, hz + agl])
                            v = min(mean_snr(self.ter, pts[k], p, cfg, 32), mean_snr(self.ter, p, pts[k + 2], cfg, 32))
                            v -= 0.01 * agl
                            if v > bestv: bestv, best = v, p
                slots[k] = best
        self.slots = slots
        self.locs = [self.A] + slots + [self.B]

    def chain_snr(self):
        return [mean_snr(self.ter, self.locs[i], self.locs[i + 1], self.cfg) for i in range(len(self.locs) - 1)]

    def summary(self):
        K = self.cfg["K"]
        return {"terrain": self.ter.source, "B_snapped_to_valley": bool(self.b_snapped),
                "AB_km": float(np.linalg.norm(self.B[:2] - self.A[:2]) / 1000),
                "slot_agl_m": self.slot_agl,
                "slot_dist_km": [d / 1000 for d in self.dist_station],
                "chain_snr_db": [float(self.snr0[i, i + 1]) for i in range(K + 1)],
                "slot_msl_m": self.slot_msl, "A_msl_m": float(self.A[2]),
                "AB_direct_snr_db": float(self.snr0[0, K + 1])}

# ----------------------------------------------------------------------------
# Wind field (time-varying, height dependent)
# ----------------------------------------------------------------------------
class Wind:
    def __init__(self, cfg, rng):
        self.cfg = cfg; self.rng = rng
        if cfg["wind_fixed"]:
            self.mean = float(cfg["wind_mean"])                                # regime mean at h_ref
        else:
            self.mean = float(cfg["wind_lambda"] * rng.weibull(cfg["wind_c"]))   # random mission mean
        self.mu = float(rng.uniform(-math.pi, math.pi))                       # prevailing direction
        self.x = 0.0; self.y = 0.0

    def step(self, dt):
        c = self.cfg
        a = math.exp(-dt / c["wind_tau"]); self.x = a * self.x + self.rng.normal(0, c["wind_cv"] * math.sqrt(1 - a * a))
        b = math.exp(-dt / c["dir_tau"]); self.y = b * self.y + self.rng.normal(0, c["dir_sigma"] * math.sqrt(1 - b * b))

    def speed_ref(self):
        return max(0.0, self.mean * (1 + self.x))

    def vec(self, agl):
        s = self.speed_ref() * (max(agl, 1.0) / self.cfg["wind_href"]) ** self.cfg["wind_p"]
        th = self.mu + self.y
        return np.array([s * math.cos(th), s * math.sin(th)])

# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
STANDBY, SWAPQ, SWAPPING, OUT, WAITING, SERVING, RETURNING, CRASHED = range(8)

class UAV:
    __slots__ = ("id", "state", "E", "C", "bias", "slot", "t_arrive", "t_done", "uid", "leave_at",
                 "requested", "flight_J", "dirv", "agl", "gust", "p_meas", "dest", "plan_leave", "sorties",
                 "rem", "h_msl", "forced_dep")
    def __init__(self, i, C, bias):
        self.id = i; self.state = STANDBY; self.C = C; self.E = C; self.bias = bias
        self.slot = None; self.t_arrive = 0.0; self.t_done = 0.0; self.uid = None; self.leave_at = None
        self.requested = False; self.flight_J = 0.0; self.dirv = np.zeros(2); self.agl = 100.0
        self.gust = 0.0; self.p_meas = None; self.dest = None; self.plan_leave = None; self.sorties = 0
        self.rem = 0.0; self.h_msl = 0.0; self.forced_dep = False

class Sim:
    def __init__(self, cfg, scen, method, seed):
        self.cfg = cfg; self.sc = scen; self.method = method
        # common random numbers: every stochastic environment process has its own stream, so all methods
        # see exactly the same wind, turbulence, batteries, slow fading and traffic for a given seed
        ss = np.random.SeedSequence(seed)
        cw, cc, ct, cp, cb, csh = ss.spawn(6)
        self.rng_w = np.random.default_rng(cw); self.rng_c = np.random.default_rng(cc)
        self.rng_t = np.random.default_rng(ct); self.rng = np.random.default_rng(cp)
        self.prng = random.Random(seed)
        self.netA = method.endswith("_A")                      # baseline with CCRR's network features
        m0 = method[:-2] if self.netA else method
        self.base = "CCRR" if (m0.startswith("CCRR") or m0 == "ORACLE") else m0
        self.oracle = (m0 == "ORACLE")
        self.flags = dict(risk=True, couple=True, announce=True)
        if m0 == "CCRR_noRisk": self.flags["risk"] = False
        if m0 == "CCRR_noCouple": self.flags["couple"] = False
        if m0 == "CCRR_noAnnounce": self.flags["announce"] = False
        # network features: announced join/leave, queue hand-off, urgent store
        self.announce = (self.base == "CCRR" and self.flags["announce"]) or self.base == "IDEAL" or self.netA
        self.risk = (self.base == "RISK_IND") or (self.base == "CCRR" and self.flags["risk"] and not self.oracle)
        self.wind_aware = self.risk or self.oracle
        K, S = cfg["K"], cfg["S"]
        self.K = K
        self.Emax = cfg["e_max_wh"] * 3600.0
        self.wind = Wind(cfg, self.rng_w)
        rs = np.random.default_rng(csh)                     # per-seed shadowing realisation
        L = K + 2; sh = np.triu(rs.normal(0, cfg["shadow_sigma"], (L, L)), 1)
        self.snr0 = scen.snr_mean + sh + sh.T
        self.landings = 0; self.reserve_viol = 0; self.forced_landings = 0; self.forced_viol = 0
        self.empty_events = 0; self._was_empty = [False] * K; self.over_env_s = 0.0; self.cap_bind_s = 0.0
        self.air_s = 0.0; self.ann_sent = 0; self.ann_lost = 0
        self.us = cfg["plan_unc_scale"]
        self.plan_s = 0.0; self.plan_n = 0
        self.gust_env = np.zeros(K)                    # turbulence at each slot location (environmental)
        self.rng_b = [np.random.default_rng(x) for x in cb.spawn(K + S)]   # battery sequence of each UAV
        self.uavs = [UAV(i, self.Emax * (1 + self.rng_b[i].normal(0, cfg["cap_sigma"])),
                         self.rng_b[i].normal(0, cfg["soc_bias_sigma"])) for i in range(K + S)]
        self.serving = [None] * K; self.successor = [None] * K
        self.t = 0.0
        self.uid_ctr = 0
        self.last_heard = {}; self.node_loc = {"A": 0, "B": K + 1}; self.node_uav = {}; self.last_loc = {}
        self.heard_cnt = {}; self.dr = {}
        self.queues = {"A": [], "B": []}
        self.slow = np.zeros((K + 2, K + 2)); self.hello_phase = {}
        self.nh_cache = None; self.nh_time = -1e9
        self.gen = {"tele": 0, "urgent": 0, "cmd": 0}; self.dlv = {"tele": 0, "urgent": 0, "cmd": 0}
        self.urg_ontime = 0; self.delays = {"tele": [], "urgent": [], "cmd": []}
        self.drop_stale = 0; self.drop_noroute = 0; self.drop_mac = 0; self.drop_queue = 0
        self.last_up_dlv = None; self.outage = 0.0; self.gaps = []
        self.t_start = None; self.crashes = 0; self.handovers = 0; self.ctrl_msgs = 0
        self.forced = 0                      # break-before-make (safety) departures
        n = int(cfg["t_mission"] / cfg["dt"]) + 2
        self.empty_log = np.zeros(n, dtype=bool); self.stale_log = np.zeros(n, dtype=np.int16)
        self.cascade_active = False
        self.z_ind = zq(cfg["eps_ind"]); self.z_chain = zq(cfg["eps_chain"] / K); self.z_crash = zq(cfg["eps_crash"])
        # wind measurement noise (planner's estimate of the current wind vector)
        self.wind_est = None
        self.wind_noise = np.zeros(2)           # replaced by the measured-wind error process in run()
        for k in range(K):
            self._launch(self.uavs[k], k, successor=True)

    # ---------------- energy model (truth) ----------------
    def power_true(self, u):
        """True power and ground speed (ground speed 0 while hovering)."""
        c = self.cfg
        w = self.wind.vec(u.agl)
        if u.state in (OUT, RETURNING):
            vg = ground_speed(u.dirv, w, c)
            air = vg * u.dirv - w
            P = p_forward(float(np.hypot(air[0], air[1])), c, u.h_msl)
        else:
            vg = 0.0
            P = p_hover_wind(float(np.hypot(w[0], w[1])), c, u.h_msl)
        return P * (1 + u.gust), vg

    # ---------------- planner-side estimates ----------------
    def soc_rep(self, u):
        return u.E / u.C + u.bias                     # gauge in fraction of own capacity, plus bias

    def E_rep(self, u):
        return self.soc_rep(u) * self.Emax           # planner converts with nominal capacity

    def flight_time(self, k, back=False):
        """Planner estimate of the transit time between the station and slot k. Deterministic planners assume the
        nominal ground speed; wind-aware planners use the air-speed-limited ground speed at the estimated wind."""
        d = self.sc.dist_station[k]
        if not self.wind_aware: return d / self.cfg["v_fly"]
        w = self.wind.vec(self.sc.slot_agl[k]) if self.oracle else self.w_est(self.sc.slot_agl[k])
        dirv = -self.sc.dir_station[k] if back else self.sc.dir_station[k]
        return d / ground_speed(dirv, w, self.cfg)

    def climb_J(self, k):
        dz = self.sc.slots[k][2] - self.sc.A[2]
        return max(dz, 0.0) * self.cfg["mass"] * 9.81 / self.cfg["climb_eff"]

    def e_ret_nom(self, k):
        return self.cfg["p_fly"] * self.sc.dist_station[k] / self.cfg["v_fly"] + self.cfg["reserve"] * self.Emax

    def w_est(self, agl):
        w = self.wind.vec(agl)
        return w + self.wind_noise

    def e_ret_air(self, k, wscale=1.0, drot=0.0, truth=False):
        """Return-leg flight energy at the planner's wind estimate, speed scaled by wscale and direction rotated by
        drot (rad); the ground speed is limited by the maximum air speed, so a head wind also lengthens the leg."""
        c = self.cfg
        w = (self.wind.vec(self.sc.slot_agl[k]) if truth else self.w_est(self.sc.slot_agl[k])) * wscale
        if drot:
            cs, sn = math.cos(drot), math.sin(drot); w = np.array([cs * w[0] - sn * w[1], sn * w[0] + cs * w[1]])
        d = -self.sc.dir_station[k]
        vg = ground_speed(d, w, c); air = vg * d - w
        h = 0.5 * (self.sc.slot_msl[k] + self.sc.A[2])
        return p_forward(float(np.hypot(air[0], air[1])), c, h) * self.sc.dist_station[k] / vg

    def risk_terms(self, u, k):
        """Mean return energy and the energy std of each uncertainty source (planner view)."""
        c = self.cfg
        Erep = self.E_rep(u)
        Eret = self.e_ret_air(k)
        Tr = self.flight_time(k) / c["wind_tau"]                               # OU wind averaged over the return leg
        cv_r = c["wind_cv"] * math.sqrt(2 / Tr * (1 - (1 - math.exp(-Tr)) / Tr)) if Tr > 1e-6 else c["wind_cv"]
        cv_r *= self.us
        dsig = c["dir_sigma"] * self.us * math.sqrt(min(1.0, 2 * c["dir_tau"] / max(self.flight_time(k, True), 1.0)))
        s_speed = abs(self.e_ret_air(k, 1 + cv_r) - Eret)                     # wind-speed change on the way back
        s_dir = 0.5 * (abs(self.e_ret_air(k, 1.0, dsig) - Eret) + abs(self.e_ret_air(k, 1.0, -dsig) - Eret))
        sig_ret = math.sqrt(s_speed ** 2 + s_dir ** 2)                           # ... and direction change
        sigE = self.us * math.sqrt((c["soc_bias_sigma"] * self.Emax) ** 2 + (c["cap_sigma"] * Erep) ** 2)
        w = float(np.hypot(*self.w_est(self.sc.slot_agl[k])))
        aw = c["a_wind"] * w * w
        rcv = 2 * aw / (1 + aw) * c["wind_cv"] * self.us                      # hover-power sensitivity to wind
        return Erep, Eret, sig_ret, sigE, rcv

    def deadline(self, u, k, z=None):
        """Planning deadline for the relay at slot k (planner view).
        Deterministic planners: nominal power and a fixed margin.
        Risk-aware planners: D_safe is the latest departure with P(landing energy < reserve) <= eps_crash
        (battery-gauge, capacity and return-wind uncertainty combined); the successor must arrive before
        D_safe with probability >= 1-eps, so the planning deadline is D_safe - z * sigma_D, where sigma_D is
        the forecast error of D_safe caused by future wind/turbulence changes over the horizon."""
        c = self.cfg
        if self.oracle:                                     # true energy, true current wind, true power
            P, _ = self.power_true(u)
            Eret = self.e_ret_air(k, truth=True) * 1.10 + c["reserve"] * u.C
            return self.t + max(0.0, (u.E - Eret) / P)
        if not self.risk or z is None:
            Eret = self.e_ret_nom(k) + c["margin"] * self.Emax
            return self.t + max(0.0, (self.E_rep(u) - Eret) / c["p_hover"])
        Erep, Eret, sig_ret, sigE, rcv = self.risk_terms(u, k)
        r = u.p_meas or c["p_hover"]
        slack = Erep - Eret - c["reserve"] * self.Emax - self.z_crash * math.sqrt(sigE ** 2 + sig_ret ** 2)
        tau = max(slack / r, 0.0)
        avg = math.sqrt(min(1.0, 2 * c["wind_tau"] / max(tau, 1.0)))            # averaging of OU wind over tau
        # forecast error of D_safe over the horizon: hover-rate change (wind/turbulence) and the change of the
        # return-leg energy if the wind drifts before departure (OU: relative std cv*sqrt(1-exp(-2 tau/T_w)))
        cv_h = c["wind_cv"] * self.us * math.sqrt(1 - math.exp(-2 * tau / c["wind_tau"]))
        sig_rh = abs(self.e_ret_air(k, 1 + cv_h) - Eret)
        sig_E = math.sqrt((r * tau) ** 2 * ((rcv * avg) ** 2 + c["gust_cv"] ** 2 * min(1.0, 2 * c["gust_tau"] / max(tau, 1.0))) + sig_rh ** 2)
        return self.t + max(0.0, tau - z * sig_E / r)

    def must_leave(self, u, k):
        """Safety rule (break-before-make if no successor has arrived)."""
        c = self.cfg
        if self.oracle:
            return u.E <= self.e_ret_air(k, truth=True) * 1.10 + c["reserve"] * u.C
        if self.risk:
            Erep, Eret, sig_ret, sigE, rcv = self.risk_terms(u, k)
            return Erep - self.z_crash * math.sqrt(sigE ** 2 + sig_ret ** 2) <= Eret + c["reserve"] * self.Emax
        # one safety rule for all margin-based methods (independent of their tuned margin)
        return self.E_rep(u) <= self.e_ret_nom(k) + c["safety"] * self.Emax

    # ---------------- UAV actions ----------------
    def _new_uid(self, u, k):
        self.uid_ctr += 1; uid = "U%d" % self.uid_ctr
        u.uid = uid; self.node_loc[uid] = k + 1; self.node_uav[uid] = u.id; self.last_loc[uid] = k + 1
        self.queues[uid] = []; self.hello_phase[uid] = self.prng.random() * self.cfg["hello_T"]
        return uid

    def _launch(self, u, k, successor=False):
        u.state = OUT; u.slot = k; u.dest = k; u.sorties += 1
        u.rem = self.sc.dist_station[k]
        u.t_arrive = self.t + self.flight_time(k)
        u.dirv = self.sc.dir_station[k]; u.agl = self.sc.slot_agl[k]
        u.h_msl = 0.5 * (self.sc.slot_msl[k] + self.sc.A[2]); u.forced_dep = False
        u.E -= self.climb_J(k); u.flight_J += self.climb_J(k)
        u.requested = False; u.leave_at = None; u.plan_leave = None
        if successor: self.successor[k] = u.id

    def _move(self, u, k_from, k_to):
        """Cascade shift: fly from slot k_from to slot k_to."""
        p, q = self.sc.slots[k_from], self.sc.slots[k_to]
        d = float(np.linalg.norm(q[:2] - p[:2]))
        u.state = OUT; u.slot = k_to; u.dest = k_to
        u.rem = d; u.h_msl = 0.5 * (self.sc.slot_msl[k_from] + self.sc.slot_msl[k_to])
        u.t_arrive = self.t + d / self.cfg["v_fly"]
        u.dirv = (q[:2] - p[:2]) / max(d, 1.0); u.agl = 0.5 * (self.sc.slot_agl[k_from] + self.sc.slot_agl[k_to])
        u.requested = False; u.leave_at = None
        self.successor[k_to] = u.id

    def _arrive(self, u):
        k = u.slot; cur = self.serving[k]
        u.agl = self.sc.slot_agl[k]; u.h_msl = self.sc.slot_msl[k]
        if self.successor[k] == u.id and cur is None:
            self.successor[k] = None
        if cur is None:
            u.state = SERVING; self.serving[k] = u.id
            if self.successor[k] == u.id: self.successor[k] = None
            self._new_uid(u, k); self.handovers += 1
            if self.announce: self._announce_join(u.uid, k)
            self._plan_pherr(u, k)
        else:
            u.state = WAITING; self._new_uid(u, k)
            old = self.uavs[cur]
            if self.announce:
                self._announce_join(u.uid, k)
                old.leave_at = self.t + self.cfg["t_overlap"]
            else:
                old.leave_at = self.t   # clear-to-leave on arrival of the replacement

    def _plan_pherr(self, u, k):
        if self.base == "PHERR":   # open-loop deterministic plan made on arrival with nominal f
            Enom = self.Emax * (1 - self.cfg["pherr_margin"]) - self.climb_J(k) - self.cfg["p_fly"] * self.flight_time(k)
            u.plan_leave = self.t + max(0.0, (Enom - self.e_ret_nom(k)) / self.cfg["p_hover"])

    def _ann_delivered(self, src, dst):
        """One announcement packet from src to dst: up to ann_tries attempts over the real channel, each also lost
        with the extra probability ann_loss."""
        self.ann_sent += 1
        for _ in range(self.cfg["ann_tries"]):
            if self.rng.random() < self.link_pdr(src, dst) * (1 - self.cfg["ann_loss"]): return True
        self.ann_lost += 1
        return False

    def _announce_join(self, uid, k):
        """Join announcement heard only by one-hop neighbours (mean SNR > 0 dB) that receive it; the receivers
        accept the link at once and seed its quality with a free-space (geometric) estimate, refined by HELLOs."""
        self.ctrl_msgs += 1
        lu = self.node_loc[uid]
        for v in list(self.node_loc):
            if v == uid: continue
            lv = self.node_loc[v]
            if lv != lu and self.snr0[lv, lu] < 0: continue          # not a one-hop neighbour
            if lv != lu and not self._ann_delivered(uid, v): continue
            q = 1.0 if lv == lu else float(pdr_of_snr(self.sc.snr_geo[lv, lu], self.cfg))
            for a_, b_ in ((v, uid), (uid, v)):
                self.last_heard[a_, b_] = self.t; self.heard_cnt[a_, b_] = max(self.heard_cnt.get((a_, b_), 0), self.cfg["accept_hellos"])
                self.dr[a_, b_] = q
        self.nh_time = -1e9

    def _depart(self, u, announced, forced=False):
        k = u.slot; uid = u.uid
        if self.serving[k] == u.id:
            self.serving[k] = None
            succ = self.successor[k]
            if succ is not None and self.uavs[succ].state == WAITING:
                s = self.uavs[succ]
                s.state = SERVING; self.serving[k] = s.id; self.successor[k] = None
                if self.announce:                    # queue hand-off to the co-located successor
                    q = self.queues[uid]; ok = [p for p in q if self.rng.random() < self.link_pdr(uid, s.uid)]
                    self.drop_mac += len(q) - len(ok); self.queues[s.uid].extend(ok); self.queues[uid] = []
                self._plan_pherr(s, k)
            self.handovers += 1
            if forced and self.serving[k] is None: self.forced += 1
        self.drop_stale += len(self.queues.get(uid, [])); self.queues[uid] = []
        if announced:                                # leave announcement: neighbours that hear it drop the node
            self.ctrl_msgs += 1
            for v in list(self.node_loc):
                if v == uid: continue
                lv, lu = self.node_loc[v], self.node_loc[uid]
                if lv != lu and self.snr0[lv, lu] < 0: continue
                if lv == lu or self._ann_delivered(uid, v):
                    self.last_heard.pop((v, uid), None); self.last_heard.pop((uid, v), None)
            self.nh_time = -1e9
        self.node_loc.pop(uid, None)
        u.uid = None
        if self.base == "CASCADE" and not forced and k > 0 and self.cascade_active:
            self._move(u, k, k - 1)
            return
        if self.base == "CASCADE" and k == 0:
            self.cascade_active = False
        u.state = RETURNING; u.t_arrive = self.t + self.flight_time(k, True)
        u.dirv = -self.sc.dir_station[k]; u.agl = self.sc.slot_agl[k]; u.dest = None
        u.rem = self.sc.dist_station[k]; u.h_msl = 0.5 * (self.sc.slot_msl[k] + self.sc.A[2])
        u.forced_dep = forced

    # ---------------- per-step dynamics ----------------
    def step_uavs(self):
        c = self.cfg; dt = c["dt"]
        a = math.exp(-dt / c["gust_tau"]); sg = c["gust_cv"] * math.sqrt(1 - a * a)
        self.gust_env = a * self.gust_env + self.rng_w.normal(0, sg, self.K)
        busy = sum(1 for u in self.uavs if u.state == SWAPPING)
        for u in self.uavs:
            st = u.state
            if st in (OUT, RETURNING, SERVING, WAITING):
                u.gust = self.gust_env[u.slot if u.slot is not None else 0]
                P, vg = self.power_true(u)
                u.E -= P * dt
                wv = self.wind.vec(u.agl); wsp = float(np.hypot(wv[0], wv[1]))
                if self.t_start is not None:
                    self.air_s += dt
                    if wsp > c["wind_limit"]: self.over_env_s += dt
                if st in (OUT, RETURNING):
                    u.flight_J += P * dt
                    if vg < c["v_fly"] - 1e-6 and self.t_start is not None: self.cap_bind_s += dt
                    u.rem -= vg * dt; u.t_arrive = self.t + max(u.rem, 0.0) / max(vg, 1.0)
                # on-board power measurement (planner input), 60 s EWMA, 2 % noise
                pm = P * (1 + self.rng.normal(0, 0.02))
                if st in (SERVING, WAITING):
                    u.p_meas = pm if u.p_meas is None else u.p_meas + (pm - u.p_meas) * dt / 60.0
                if st in (OUT, RETURNING) and u.rem <= 0:
                    if st == OUT: self._arrive(u)
                    else:
                        if self.t_start is not None:
                            self.landings += 1; viol = u.E < c["reserve"] * u.C
                            self.reserve_viol += viol
                            if u.forced_dep: self.forced_landings += 1; self.forced_viol += viol
                        u.state = SWAPQ; u.slot = None
            elif st == SWAPQ and busy < c["station_cap"]:
                u.state = SWAPPING; busy += 1
                u.t_done = self.t + (c["t_swap"] if c["station_mode"] == "swap" else max(0.0, u.C - u.E) / c["p_charge"])
            elif st == SWAPPING and self.t >= u.t_done:
                u.C = self.Emax * (1 + self.rng_b[u.id].normal(0, c["cap_sigma"]))   # next battery of this UAV
                u.bias = self.rng_b[u.id].normal(0, c["soc_bias_sigma"])
                u.E = u.C; u.state = STANDBY; busy -= 1; u.p_meas = None
            if u.state in (OUT, RETURNING, SERVING, WAITING) and u.E <= 0:
                if u.state in (SERVING, WAITING): self._depart(u, announced=False, forced=True)
                if self.successor[u.slot] == u.id if u.slot is not None else False:
                    self.successor[u.slot] = None
                u.state = CRASHED; self.crashes += 1
                if self.base == "CASCADE": self.cascade_active = False

    def standby(self):
        return [u for u in self.uavs if u.state == STANDBY]

    def ready_time(self, u):
        c = self.cfg
        dur = c["t_swap"] if c["station_mode"] == "swap" else self.Emax * 0.8 / c["p_charge"]
        if u.state == STANDBY: return self.t
        if u.state == SWAPPING: return u.t_done
        if u.state == SWAPQ: return self.t + dur + dur * 0.5
        if u.state == RETURNING: return u.t_arrive + dur
        return float("inf")

    def lead(self, k):
        return self.flight_time(k) + self.cfg["t_settle"] + self.cfg["t_guard"]

    def decide(self):
        c = self.cfg; m = self.base
        for k in range(self.K):
            sid = self.serving[k]
            if sid is None:
                sc_ = self.successor[k]
                if sc_ is None or self.uavs[sc_].state not in (OUT, WAITING):
                    self.successor[k] = None
                    sb = self.standby()
                    if sb:
                        if m == "IDEAL":
                            u = sb[0]; u.slot = k; u.state = SERVING; u.agl = self.sc.slot_agl[k]; u.h_msl = self.sc.slot_msl[k]
                            self.serving[k] = u.id; self._new_uid(u, k); self._announce_join(u.uid, k)
                            self.handovers += 1; u.sorties += 1
                        else:
                            self._launch(sb[0], k, successor=True)
                continue
            u = self.uavs[sid]
            if u.state != SERVING: continue
            if u.leave_at is not None and self.t >= u.leave_at:
                self._depart(u, announced=self.announce); continue
            if m == "IDEAL":
                # oracle: true energy, instantaneous announced swap
                need = self.e_ret_air(k, truth=True) * 1.5 + c["reserve"] * self.Emax
                if u.E <= need:
                    sb = self.standby()
                    self._depart(u, True)
                    if sb and self.serving[k] is None:
                        n = sb[0]; n.slot = k; n.state = SERVING; n.agl = self.sc.slot_agl[k]; n.h_msl = self.sc.slot_msl[k]
                        self.serving[k] = n.id; self._new_uid(n, k); self._announce_join(n.uid, k); n.sorties += 1
                continue
            if self.must_leave(u, k):
                self._depart(u, announced=self.announce, forced=True); continue
            soc = self.soc_rep(u)
            if m in ("THR30", "THR50"):
                if soc <= (0.30 if m == "THR30" else 0.50): self._depart(u, False, forced=True)
            elif m == "ERDELJ":
                if soc <= c["erdelj_req"]: self._request(u, k)
            elif m == "ERDELJ_D":
                if self.t >= self.deadline(u, k) - self.lead(k): self._request(u, k)
            elif m == "PHERR":
                if u.plan_leave is not None and self.t >= u.plan_leave - self.lead(k): self._request(u, k)
                if u.plan_leave is not None and self.t >= u.plan_leave and self.successor[k] is None:
                    self._depart(u, False, forced=True)
            elif m == "RISK_IND":
                if self.t >= self.deadline(u, k, self.z_ind) - self.lead(k): self._request(u, k)
            elif m == "CASCADE":
                if k == self.K - 1 and not self.cascade_active and soc <= c["cascade_ct"]:
                    sb = self.standby()
                    if sb and self.successor[k] is None:
                        self._launch(sb[0], k, successor=True); self.cascade_active = True
        if m == "CCRR":
            self.ccrr_plan()

    def _request(self, u, k):
        if not u.requested and self.successor[k] is None:
            sb = self.standby()
            if sb:
                self._launch(sb[0], k, successor=True); u.requested = True

    # ---------------- proposed planner ----------------
    def t_dep(self, k):
        u = self.uavs[self.serving[k]]
        return self.deadline(u, k, self.z_chain if self.flags["risk"] else None)

    def ccrr_plan(self):
        c = self.cfg
        pend = [k for k in range(self.K) if self.serving[k] is not None and self.successor[k] is None
                and self.uavs[self.serving[k]].state == SERVING]
        if not pend: return
        D = {k: self.t_dep(k) for k in pend}
        pend.sort(key=lambda k: D[k])
        sb = self.standby()
        for k in pend:                                   # 1) EDF, launch on time
            if not sb: break
            if self.t >= D[k] - self.lead(k):
                self._launch(sb.pop(0), k, successor=True)
        if not self.flags["couple"] or not sb:
            return
        # 2) joint feasibility projection of the spare pipeline (quantile deadlines, station bays, recharge
        #    durations that depend on the energy each UAV brings back). Early rotation of the earliest slot is
        #    done only if it reduces the projected lateness of the whole chain.
        pend = [k for k in pend if self.successor[k] is None]
        if not pend: return
        if D[pend[0]] - self.lead(pend[0]) - self.t > c["early_h"]: return
        late_wait = self._project(pend, D, early=False)
        if late_wait <= 0: return
        if c["early_rule"] == "any" or self._project(pend, D, early=True) < late_wait - 1.0:
            self._launch(sb.pop(0), pend[0], successor=True)

    def _service_time(self, frac_left):
        c = self.cfg
        if c["station_mode"] == "swap": return c["t_swap"]
        return max(0.0, 1.0 - frac_left) * self.Emax / c["p_charge"]

    def _endurance(self, k):
        """Planner estimate of how long a fresh UAV can serve slot k (used for later rotation rounds)."""
        c = self.cfg
        cur = self.serving[k]
        p = (self.uavs[cur].p_meas if cur is not None and self.uavs[cur].p_meas else c["p_hover"])
        E = self.Emax * (1 - c["reserve"] - 0.10) - self.climb_J(k) - 2 * c["p_fly"] * self.flight_time(k)
        return max(E / p, 60.0)

    def _project(self, pend, D, early):
        """Projected total lateness (s) of successor arrivals over the next two rotation rounds of the chain
        (pending slots and slots whose successor is already on the way), including station bays and recharge
        durations that depend on the energy each UAV brings back."""
        import heapq
        c = self.cfg; t = self.t
        bays = sorted([u.t_done for u in self.uavs if u.state == SWAPPING] + [t] * c["station_cap"])[:c["station_cap"]]
        incoming = []
        for u in self.uavs:
            if u.state == SWAPQ: incoming.append((t, max(self.soc_rep(u), 0.0)))
            elif u.state == RETURNING:
                rem = max(u.t_arrive - t, 0.0)
                incoming.append((u.t_arrive, max(self.soc_rep(u) - c["p_fly"] * rem / self.Emax, 0.0)))
        incoming.sort()
        avail = [t] * len(self.standby())
        def through_station(arr, frac):
            bays.sort(); st = max(arr, bays[0]); bays[0] = st + self._service_time(frac); return bays[0]
        for arr, frac in incoming: avail.append(through_station(arr, frac))
        avail.sort()
        f_min = c["reserve"] + 0.05
        ev = []                                    # (deadline, slot, round, power estimate)
        for k in pend:
            u = self.uavs[self.serving[k]]
            heapq.heappush(ev, (D[k], k, 0, u.p_meas or c["p_hover"]))
        for k in range(self.K):                    # successors already flying: their own next deadline
            sid = self.successor[k]
            if c["proj_rounds"] > 1 and sid is not None and self.uavs[sid].state in (OUT, WAITING) and k not in pend:
                heapq.heappush(ev, (self.uavs[sid].t_arrive + self._endurance(k), k, 1, c["p_hover"]))
        late = 0.0; first = True
        while ev:
            Dk, k, rnd, p = heapq.heappop(ev)
            if not avail: late += 1e4; continue
            a = avail.pop(0)
            launch = max(a, t) if (early and first) else max(a, Dk - self.lead(k))
            first = False
            arrive = launch + self.lead(k) - c["t_guard"]
            late += max(0.0, arrive - Dk)
            depart = min(arrive, Dk)
            frac = f_min + max(0.0, Dk - depart) * p / self.Emax
            avail.append(through_station(depart + self.flight_time(k), frac)); avail.sort()
            if rnd + 1 < c["proj_rounds"]:
                heapq.heappush(ev, (arrive + self._endurance(k), k, rnd + 1, p))
        return late

    # ---------------- networking ----------------
    def link_pdr(self, u, v):
        lu, lv = self.node_loc[u], self.node_loc[v]
        if lu == lv: return 1.0
        snr = self.snr0[lu, lv] + self.slow[lu, lv]
        Kr = 10 ** (self.cfg["rician_k_db"] / 10)
        s = math.sqrt(Kr / (Kr + 1)); sg = math.sqrt(1 / (2 * (Kr + 1)))
        h = complex(s + self.rng.normal(0, sg), self.rng.normal(0, sg))
        snr += 10 * math.log10(max(abs(h) ** 2, 1e-6))
        return float(pdr_of_snr(snr, self.cfg))

    def step_channel(self):
        c = self.cfg
        rho = math.exp(-c["dt"] / c["slow_tau"]); n = self.slow.shape[0]
        w = self.rng_c.normal(0, c["slow_sigma"] * math.sqrt(1 - rho ** 2), (n, n))
        w = np.triu(w, 1); self.slow = rho * self.slow + w + w.T

    def step_hello(self):
        c = self.cfg; nodes = list(self.node_loc)
        for u in nodes:
            ph = self.hello_phase.get(u, 0.0)
            if ((self.t - ph) % c["hello_T"]) < c["dt"]:
                for v in nodes:
                    if v == u: continue
                    ok = self.rng.random() < self.link_pdr(u, v)
                    self.dr[(v, u)] = 0.85 * self.dr.get((v, u), 0.5) + 0.15 * ok
                    if ok:
                        self.last_heard[(v, u)] = self.t
                        self.heard_cnt[(v, u)] = self.heard_cnt.get((v, u), 0) + 1

    def routes(self):
        c = self.cfg
        if self.t - self.nh_time < c["route_period"] and self.nh_cache is not None:
            return self.nh_cache
        g = {}
        for (v, u), tt in self.last_heard.items():
            if self.t - tt <= c["hello_timeout"] and self.heard_cnt.get((v, u), 0) >= c["accept_hellos"]:
                g.setdefault(v, []).append(u)
        self.nh_cache = {"A": self.next_hops(g, "A"), "B": self.next_hops(g, "B")}
        self.nh_time = self.t
        return self.nh_cache

    def next_hops(self, g, dst):
        import heapq
        dist = {dst: 0.0}; nh = {}; pq = [(0.0, dst)]; rev = {}
        for v, nbrs in g.items():
            for u in nbrs: rev.setdefault(u, []).append(v)
        while pq:
            d, x = heapq.heappop(pq)
            if d > dist.get(x, 1e18): continue
            for v in rev.get(x, []):
                lx = self.node_loc.get(x, self.last_loc.get(x)); lv = self.node_loc.get(v, self.last_loc.get(v))
                if lx is None or lv is None: continue
                p = 1.0 if lx == lv else self.dr.get((v, x), 0.5) * self.dr.get((x, v), 0.5)
                nd = d + 1.0 / max(p, 0.01)
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; nh[v] = x; heapq.heappush(pq, (nd, v))
        return nh

    def gen_traffic(self):
        c = self.cfg; dt = c["dt"]; t = self.t
        def add(q, kind, dst):
            off = self.prng.random() * dt
            if len(self.queues[q]) < c["queue_cap"]: self.queues[q].append([t + off, kind, dst, off])
            else: self.drop_queue += 1
            self.gen[kind] += 1
        i = int(round(t / dt))
        if i % max(1, int(round(1 / (c["tele_rate"] * dt)))) == 0: add("B", "tele", "A")
        if self.rng_t.random() < c["urgent_rate"] * dt: add("B", "urgent", "A")
        if i % max(1, int(round(1 / (c["cmd_rate"] * dt)))) == 0: add("A", "cmd", "B")

    def step_forward(self):
        c = self.cfg; t = self.t; dt = c["dt"]
        nh_to = self.routes()
        new_q = {}
        for u in list(self.node_loc):
            q = self.queues.get(u)
            if not q: continue
            keep = []; sent = 0
            for pkt in q:
                gen_t, kind, dst, off = pkt
                ttl = c["ttl_store"] if (kind == "urgent" and self.announce and self.base != "IDEAL") else c["ttl_default"]
                cur = u
                while True:
                    nxt = nh_to[dst].get(cur)
                    if nxt is None or (cur == u and sent >= c["tx_per_step"]):
                        if t - gen_t > ttl:
                            if nxt is None: self.drop_noroute += 1
                            else: self.drop_queue += 1
                        else:
                            pkt[3] = 0.0
                            (keep if cur == u else new_q.setdefault(cur, [])).append(pkt)
                        break
                    if cur == u: sent += 1
                    if nxt not in self.node_loc:
                        self.drop_stale += 1; self.stale_log[int(round(t / dt))] += 1; break
                    p = self.link_pdr(cur, nxt)
                    tries = 0; ok = False
                    while tries < c["mac_tries"]:
                        tries += 1
                        if self.rng.random() < p: ok = True; break
                    off += tries * c["t_slot_ms"] / 1000.0 + self.prng.random() * 0.002
                    if not ok: self.drop_mac += 1; break
                    pkt[3] = off
                    if nxt == dst:
                        self.deliver(pkt, t + off); break
                    cur = nxt
                    if off >= dt:   # hop budget for this step exhausted
                        pkt[3] = 0.0; new_q.setdefault(cur, []).append(pkt); break
            self.queues[u] = keep
        for v, pk in new_q.items():
            if v in self.queues: self.queues[v].extend(pk)

    def deliver(self, pkt, t_now):
        gen_t, kind, dst, _ = pkt
        if self.t_start is None or gen_t < self.t_start: return
        d = max(t_now - gen_t, 1e-4)
        self.dlv[kind] += 1; self.delays[kind].append(d)
        if kind == "urgent" and d <= self.cfg["urgent_deadline"]: self.urg_ontime += 1
        if dst == "A":
            if self.last_up_dlv is not None:
                gap = t_now - self.last_up_dlv
                if gap > self.cfg["gap_threshold"]:
                    self.gaps.append((self.last_up_dlv, t_now)); self.outage += gap
            self.last_up_dlv = max(self.last_up_dlv or 0.0, t_now)

    # ---------------- main loop ----------------
    def run(self):
        c = self.cfg; dt = c["dt"]
        n = int(c["t_mission"] / dt)
        plan_every = max(1, int(round(c["plan_period"] / dt)))
        self.wind_noise = self.rng_w.normal(0, c["wind_meas_sigma"], 2)
        for i in range(n):
            self.t = i * dt
            if self.t_start is None and all(s is not None for s in self.serving):
                self.t_start = self.t; self.last_up_dlv = self.t
                self.gen = {k: 0 for k in self.gen}
                self.drop_stale = self.drop_noroute = self.drop_mac = self.drop_queue = 0
            self.wind.step(dt)
            if i % 100 == 0: self.wind_noise = 0.8 * self.wind_noise + self.rng_w.normal(0, c["wind_meas_sigma"] * 0.6, 2)
            self.step_uavs()
            if i % plan_every == 0:                  # rotation decisions at 1 Hz
                _t0 = time.perf_counter(); self.decide(); self.plan_s += time.perf_counter() - _t0; self.plan_n += 1
            if self.t_start is not None:
                self.empty_log[i] = any(s is None for s in self.serving)
                for k in range(self.K):
                    e = self.serving[k] is None
                    if e and not self._was_empty[k]: self.empty_events += 1
                    self._was_empty[k] = e
            self.step_channel(); self.step_hello()
            if self.t_start is not None: self.gen_traffic()
            else: self.rng_t.random()
            self.step_forward()
        if self.last_up_dlv is not None and self.t - self.last_up_dlv > c["gap_threshold"]:
            self.gaps.append((self.last_up_dlv, self.t)); self.outage += self.t - self.last_up_dlv
        return self.results()

    def results(self):
        c = self.cfg; dt = c["dt"]
        T = self.t - (self.t_start or self.t)
        g = self.gen; d = self.dlv
        pct = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")
        cause = {"empty": 0.0, "stale": 0.0, "channel": 0.0}
        for (a, b) in self.gaps:
            i0, i1 = int(a / dt), max(int(a / dt) + 1, int(b / dt))
            if self.empty_log[i0:i1].mean() > 0.5: cause["empty"] += b - a
            elif self.stale_log[i0:i1].sum() > 0: cause["stale"] += b - a
            else: cause["channel"] += b - a
        glen = [b - a for a, b in self.gaps]
        i_s = int((self.t_start or 0) / dt)
        return dict(
            method=self.method, T_s=T, wind_mean_ref=self.wind.mean,
            pdr_tele=d["tele"] / max(g["tele"], 1), pdr_urgent=d["urgent"] / max(g["urgent"], 1),
            urgent_ontime=self.urg_ontime / max(g["urgent"], 1), pdr_cmd=d["cmd"] / max(g["cmd"], 1),
            p50_urgent_ms=1000 * pct(self.delays["urgent"], 50), p95_urgent_ms=1000 * pct(self.delays["urgent"], 95),
            p95_tele_ms=1000 * pct(self.delays["tele"], 95),
            continuity=1 - self.outage / max(T, 1), outage_s=self.outage,
            n_gaps=len(glen), max_gap_s=max(glen) if glen else 0.0,
            n_gaps_10s=sum(1 for x in glen if x > 10), n_gaps_60s=sum(1 for x in glen if x > 60),
            slot_empty_frac=float(self.empty_log[i_s:int(self.t / dt)].mean()) if self.t_start else 1.0,
            out_empty_s=cause["empty"], out_stale_s=cause["stale"], out_channel_s=cause["channel"],
            handovers=self.handovers, forced_bbm=self.forced, crashes=self.crashes,
            sorties=sum(u.sorties for u in self.uavs),
            drop_stale=self.drop_stale, drop_noroute=self.drop_noroute, drop_mac=self.drop_mac, drop_queue=self.drop_queue,
            flight_energy_MJ=float(sum(u.flight_J for u in self.uavs) / 1e6), ctrl_msgs=self.ctrl_msgs,
            landings=self.landings, reserve_viol=self.reserve_viol, forced_landings=self.forced_landings,
            forced_viol=self.forced_viol, empty_events=self.empty_events,
            over_envelope_frac=self.over_env_s / max(self.air_s, 1.0), cap_binding_s=self.cap_bind_s,
            ann_sent=self.ann_sent, ann_lost=self.ann_lost, plan_ms=1000 * self.plan_s / max(self.plan_n, 1),
        )

_SC_CACHE = {}
SCEN_KEYS = ("terrain", "lat_a", "lon_a", "lat_b", "lon_b", "K", "h_ground_a", "h_ground_b", "agl_min", "agl_max",
             "f_hz", "pt_dbm", "g_dbi", "noise_dbm", "shadow_sigma", "place_along", "place_lateral",
             "b_snap_radius", "snr_ok")

def get_scenario(cfg, cache_dir="."):
    key = tuple(cfg[k] for k in SCEN_KEYS)
    if key not in _SC_CACHE:
        _SC_CACHE[key] = Scenario(cfg, seed=0, cache_dir=cache_dir)
    return _SC_CACHE[key]

def run_one(args):
    """Worker entry: (cfg_overrides, method, seed, cache_dir) -> result dict."""
    over, method, seed, cache_dir = args
    cfg = dict(DEFAULTS); cfg.update(over)
    sc = get_scenario(cfg, cache_dir)
    r = Sim(cfg, sc, method, seed).run()
    r.update({k: v for k, v in over.items() if not isinstance(v, (list, dict))})
    r["seed"] = seed
    return r
