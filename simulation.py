"""
RECAST core: cluster environment (real PlanetLab workload, real CarbonCast carbon
intensity, real Boavizta LCA server parameters) and a compact numpy DQN scheduler.
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
PROC = os.path.join(HERE, "..", "data", "processed")
RNG = np.random.default_rng(7)

# ---------- real inputs ----------
U_INT = np.load(os.path.join(PROC, "interactive_util_14d.npy"))      # (300,336) fraction of 1 core
SPEC = json.load(open(os.path.join(PROC, "specpower_tables.json")))
SHAPE = np.array(SPEC["IBM_x3550M3_X5670"]) / SPEC["IBM_x3550M3_X5670"][-1]   # measured proportionality shape
LCA = pd.read_csv(os.path.join(PROC, "server_lca.csv")).set_index("name")

def shape_at(u):
    """Normalized power fraction at utilization u in [0,1] (linear interp of SPECpower table)."""
    u = np.clip(u, 0, 1)
    return np.interp(u, np.linspace(0, 1, 11), SHAPE)

# Server generations: capacity (cores), Pmax calibrated so that power at 30 percent
# utilization equals the average power implied by the manufacturer yearly TEC value.
AVG_W = {"PowerEdge R240": LCA.loc["PowerEdge R240", "yearly_tec"] * 1000 / 8760,
         "PowerEdge R640": LCA.loc["PowerEdge R640", "yearly_tec"] * 1000 / 8760,
         "PowerEdge R740": LCA.loc["PowerEdge R740", "yearly_tec"] * 1000 / 8760}
S30 = float(shape_at(0.30))
GENS = ["G1", "G2", "G3"]
CAT = {
    "G1": dict(model="PowerEdge R240", cores=8,  pmax=AVG_W["PowerEdge R240"] / S30,
               embodied=float(LCA.loc["PowerEdge R240", "embodied_kg"]), price=2500.0),
    "G2": dict(model="PowerEdge R640", cores=32, pmax=AVG_W["PowerEdge R640"] / S30,
               embodied=float(LCA.loc["PowerEdge R640", "embodied_kg"]), price=8000.0),
    "G3": dict(model="PowerEdge R740", cores=40, pmax=AVG_W["PowerEdge R740"] / S30,
               embodied=float(LCA.loc["PowerEdge R740", "embodied_kg"]), price=11000.0),
}
LIFETIME_H = 4 * 8760.0        # Boavizta reports assume 4 year lifetime
VM_CORES = 4.0                 # each PlanetLab trace scaled to a 4 core VM
AFR = 0.03                     # annual failure rate (literature)

# Share of measured SPECpower active idle power drawn by a powered on server that
# receives no load in a given hour. IDLE_FRAC = 0 models perfect power gating, which
# was the implicit assumption of the first version of this study. IDLE_FRAC = 1
# models a fleet that is never gated. Section 8 reports both.
IDLE_FRAC = 0.0

# Workload replication factor used by the scale study of Section 8. VM_SCALE = k
# replicates the measured interactive trace set k times and scales the batch
# arrival rate by k, so the whole problem is enlarged without changing its shape.
VM_SCALE = 1

def load_region(region):
    df = pd.read_csv(os.path.join(PROC, f"ci_{region}_2021Q3.csv"))
    return df["carbon_intensity"].to_numpy(float)   # gCO2e per kWh, hourly

# ---------- batch job generator ----------
def gen_batch(T, lam=6.0, rng=None):
    rng = rng or RNG
    jobs = []
    for t in range(T):
        for _ in range(rng.poisson(lam)):
            size = float(np.clip(rng.lognormal(mean=3.0, sigma=0.8), 2, 200))  # core hours
            width = float(rng.choice([2, 4, 8, 16]))
            window = int(rng.integers(12, 49))                                 # deadline slack hours
            jobs.append(dict(arr=t, rem=size, w=width, dl=t + window))
    return jobs

# ---------- environment ----------
class ClusterEnv:
    """Hourly carbon aware scheduling environment.
    Action index a maps to voluntary batch service fraction a/4 in {0,0.25,0.5,0.75,1}."""
    F = 10  # state features
    A = 5   # actions

    def __init__(self, ci, fleet=(6, 6, 8), spares=0, week_start=0, batch_lam=6.0,
                 disrupt=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.ci_full = ci
        self.fleet0 = dict(zip(GENS, fleet))
        self.spares0 = spares
        self.week_start = week_start
        self.batch_lam = batch_lam
        self.disrupt = disrupt or dict(active=False, lead=2 * 168, afr_mult=1.0)
        self.T = 168
        self.reset()

    def reset(self):
        self.t = 0
        h0 = self.week_start
        self.ci = self.ci_full[h0:h0 + self.T + 12]
        off = int((self.week_start // 168) % 7) * 24
        _U = U_INT if VM_SCALE == 1 else np.tile(U_INT, (VM_SCALE, 1))
        self.uint = _U[:, off:off + self.T]
        self.jobs = gen_batch(self.T, self.batch_lam * VM_SCALE, np.random.default_rng(1000 + self.week_start))
        self.ci_ref = float(np.mean(self.ci[:self.T]))
        self.active = dict(self.fleet0)
        self.spares = self.spares0
        self.repair = []            # list of (return_time, gen)
        self.stats = dict(energy=0.0, carbon=0.0, unserved=0.0, delay=[], done_jobs=0,
                          served_batch=0.0, deferred_ch=0.0)
        return self._state()

    # fleet dynamics -------------------------------------------------
    def _failures(self):
        lead = self.disrupt["lead"] if self.disrupt["active"] else 2 * 168
        mult = self.disrupt["afr_mult"] if self.disrupt["active"] else 1.0
        p = AFR * mult / 8760.0
        for g in GENS:
            f = self.rng.binomial(self.active[g], p)
            for _ in range(f):
                self.active[g] -= 1
                if self.spares > 0:
                    self.spares -= 1
                    self.active[g] += 1            # hot spare swaps in
                    self.repair.append((self.t + lead, None))   # spare restock
                else:
                    self.repair.append((self.t + lead, g))
        for (rt, g) in list(self.repair):
            if rt <= self.t:
                self.repair.remove((rt, g))
                if g is None:
                    self.spares += 1
                else:
                    self.active[g] += 1

    # energy model ---------------------------------------------------
    def _serve(self, demand):
        """Pack demand (cores) onto servers in efficiency order; return (energy_kWh, unserved)."""
        order = sorted(GENS, key=lambda g: -(CAT[g]["cores"] / CAT[g]["pmax"]))
        e, left = 0.0, demand
        idle_w = 0.0
        for g in order:
            c, pm, n = CAT[g]["cores"], CAT[g]["pmax"], self.active[g]
            full = int(min(n, left // c))
            e += full * pm * shape_at(1.0)
            left -= full * c
            used = full
            if left > 0 and full < n:
                e += pm * float(shape_at(left / c))
                left = 0.0
                used = full + 1
            idle_w += max(0, n - used) * pm * float(shape_at(0.0))
        e += IDLE_FRAC * idle_w
        return e / 1000.0, max(0.0, left)

    def capacity(self):
        return sum(self.active[g] * CAT[g]["cores"] for g in GENS)

    # state ----------------------------------------------------------
    def _queue(self):
        q = [j for j in self.jobs if j["arr"] <= self.t and j["rem"] > 1e-9]
        q.sort(key=lambda j: j["dl"])
        return q

    def _state(self):
        q = self._queue()
        B = sum(j["rem"] for j in q)
        slack = min((j["dl"] - self.t for j in q), default=24)
        w = self.ci[self.t + 1:self.t + 13]
        fut6 = w[:6].mean() if len(w) >= 6 else self.ci[self.t]
        fut12min = w.min() if len(w) else self.ci[self.t]
        back = self.ci[max(0, self.t - 24):self.t + 1]
        pctl = float((back <= self.ci[self.t]).mean())
        dint = float(self.uint[:, min(self.t, self.T - 1)].sum() * VM_CORES)
        cap = self.capacity()
        return np.array([self.ci[self.t] / 600.0, fut6 / 600.0, fut12min / 600.0, pctl,
                         min(B, 800) / 800.0, min(slack, 24) / 24.0,
                         np.clip((cap - dint) / max(cap, 1), 0, 1),
                         np.sin(2 * np.pi * (self.t % 24) / 24), np.cos(2 * np.pi * (self.t % 24) / 24),
                         cap / 800.0], dtype=np.float32)

    # step -----------------------------------------------------------
    def step(self, a):
        self._failures()
        dint = float(self.uint[:, self.t].sum() * VM_CORES)
        cap = self.capacity()
        head = max(0.0, cap - dint)
        q = self._queue()
        # forced work under earliest deadline first
        run = np.zeros(len(q))
        for i, j in enumerate(q):
            need = max(0.0, j["rem"] - j["w"] * max(0, j["dl"] - self.t - 1))
            run[i] = min(j["w"], need)
        forced = run.sum()
        head_v = max(0.0, head - forced)
        frac = a / 4.0
        for i, j in enumerate(q):                      # voluntary EDF fill
            if head_v <= 0:
                break
            extra = min(j["w"] - run[i], j["rem"] - run[i], head_v) * frac
            run[i] += extra
            head_v -= extra
        served = run.sum()
        over = max(0.0, (dint + min(served, head + forced)) - cap)
        unserved = max(0.0, forced - head) + over
        for i, j in enumerate(q):
            j["rem"] -= run[i]
            if j["rem"] <= 1e-9:
                self.stats["delay"].append(self.t - j["arr"])
                self.stats["done_jobs"] += 1
        e_kwh, un2 = self._serve(dint + served)
        unserved += un2
        carbon = e_kwh * self.ci[self.t] / 1000.0      # kgCO2e, full fleet accounting
        percore_kwh = CAT["G3"]["pmax"] / CAT["G3"]["cores"] / 1000.0 * float(shape_at(1.0))
        batch_carbon = served * percore_kwh * self.ci[self.t] / 1000.0   # controllable share
        B = sum(j["rem"] for j in self._queue())
        r = -(e_kwh * (self.ci[self.t] - self.ci_ref) / 1000.0
              + 5.0 * unserved / 100.0 + 0.002 * B / 100.0)
        self.stats["energy"] += e_kwh
        self.stats["carbon"] += carbon
        self.stats["unserved"] += unserved
        self.stats["served_batch"] += served
        self.t += 1
        done = self.t >= self.T
        if done:
            # unfinished backlog is valued at the weekly mean carbon intensity, which equals
            # the shaping reference, so deferral past the horizon carries no reward advantage;
            # reported carbon still charges the leftover at the mean intensity
            leftover = sum(j["rem"] for j in self.jobs if j["arr"] < self.T and j["rem"] > 1e-9)
            self.stats["carbon_terminal"] = leftover * percore_kwh * self.ci_ref / 1000.0
        return (self._state() if not done else np.zeros(self.F, np.float32)), r, done

# ---------- numpy DQN ----------
class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(s) for s in sizes[1:]]
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.step_n = 0

    def forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return acts

    def adam(self, grads, lr=1e-3, b1=.9, b2=.999, eps=1e-8):
        self.step_n += 1
        gW, gb = grads
        for i in range(len(self.W)):
            for (g, m, v, p) in [(gW[i], self.mW[i], self.vW[i], self.W[i]),
                                 (gb[i], self.mb[i], self.vb[i], self.b[i])]:
                m[:] = b1 * m + (1 - b1) * g
                v[:] = b2 * v + (1 - b2) * g * g
                mh = m / (1 - b1 ** self.step_n); vh = v / (1 - b2 ** self.step_n)
                p -= lr * mh / (np.sqrt(vh) + eps)

    def backward(self, acts, dOut):
        gW, gb = [], []
        d = dOut
        for i in reversed(range(len(self.W))):
            gW.insert(0, acts[i].T @ d / len(d))
            gb.insert(0, d.mean(0))
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return gW, gb

    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]; self.b = [b.copy() for b in o.b]

def train_dqn(region, fleet=(6, 6, 8), episodes=260, seed=1, gamma=0.97):
    ci = load_region(region)
    rng = np.random.default_rng(seed)
    q = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], rng); qt = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], rng)
    qt.copy_from(q)
    buf, cap = [], 40000
    eps, eps_min, eps_dec = 1.0, 0.05, 0.995
    hist = []
    train_weeks = list(range(0, 8))
    for ep in range(episodes):
        wk = int(rng.choice(train_weeks))
        env = ClusterEnv(ci, fleet=fleet, week_start=wk * 168, seed=int(rng.integers(1e6)))
        s = env.reset(); R = 0.0
        for _ in range(env.T):
            a = int(rng.integers(ClusterEnv.A)) if rng.random() < eps else int(np.argmax(q.forward(s[None])[-1]))
            s2, r, done = env.step(a)
            buf.append((s, a, r, s2, done))
            if len(buf) > cap: buf.pop(0)
            s = s2; R += r
            if len(buf) >= 512:
                idx = rng.integers(0, len(buf), 64)
                S = np.array([buf[i][0] for i in idx]); A = np.array([buf[i][1] for i in idx])
                Rw = np.array([buf[i][2] for i in idx]); S2 = np.array([buf[i][3] for i in idx])
                D = np.array([buf[i][4] for i in idx], float)
                tgt = Rw + gamma * (1 - D) * qt.forward(S2)[-1].max(1)
                acts = q.forward(S); Q = acts[-1]
                dOut = np.zeros_like(Q); dOut[np.arange(64), A] = (Q[np.arange(64), A] - tgt)
                q.adam(q.backward(acts, dOut))
            if done: break
        eps = max(eps_min, eps * eps_dec)
        if ep % 10 == 0: qt.copy_from(q)
        hist.append(R)
    return q, hist

def policy_of(q):
    return lambda s: int(np.argmax(q.forward(s[None])[-1]))

def run_policy(ci, pol, fleet=(6, 6, 8), spares=0, weeks=(9, 10, 11, 12), disrupt=None, seed=100):
    agg = dict(energy=0., carbon=0., unserved=0., delay=0., served=0.)
    n = 0
    for k, wk in enumerate(weeks):
        env = ClusterEnv(ci, fleet=fleet, spares=spares, week_start=wk * 168,
                         disrupt=disrupt, seed=seed + k)
        s = env.reset()
        for _ in range(env.T):
            s, _, done = env.step(pol(s))
            if done: break
        st = env.stats
        agg["energy"] += st["energy"]; agg["carbon"] += st["carbon"] + st.get("carbon_terminal", 0.0)
        agg["unserved"] += st["unserved"]; agg["served"] += st["served_batch"]
        agg["delay"] += float(np.mean(st["delay"])) if st["delay"] else 0.0
        n += 1
    for k in agg: agg[k] /= n
    return agg   # weekly averages

# baselines
POL_IMMEDIATE = lambda s: 4
def POL_THRESH(s):
    """Carbon threshold heuristic: serve fully in the cheapest trailing quartile of carbon
    intensity, defer in the most expensive quartile, scale in between, unless slack is tight."""
    ci_now, fut6, fut12min, pctl, B, slack = s[0], s[1], s[2], s[3], s[4], s[5]
    if slack < 0.15 or B > 0.85: return 4
    if pctl <= 0.25: return 4
    if pctl >= 0.75: return 0
    return 2
