"""RECAST upper level, revised (revision items 2, 3, 4, 9, 11).

Changes with respect to the first version:

1. The one year availability model is reformulated as a discrete event simulation.
   Hourly binomial failure draws with a very small per hour probability are replaced
   by an equivalent Poisson event process with thinning, so the capacity trajectory
   is exact between events and the cost of a scenario no longer scales with the
   8760 hour horizon. This makes a large scenario count affordable.
2. The scenario count rises from 20 to 400 and common random numbers are used, so
   scenario m presents the same disruption indicator, the same replacement lead
   time, and the same incident times to every candidate fleet. The Monte Carlo
   noise that produced non monotone risk values is removed without changing the
   risk functional of Equation 12.
3. The surrogate design is enlarged and split three ways. The conformal factor is
   fitted on a calibration block and coverage is measured on a disjoint test block,
   which the first version did not do.
4. Idle power of powered on but unloaded servers is exposed as a parameter so the
   perfect power gating idealization can be tested rather than assumed.
5. The whole analysis can be repeated at larger fleet and workload scale.
"""
import os, sys, json, time, pickle
import numpy as np
import pandas as pd
from simulation import (load_region, ClusterEnv, CAT, GENS, LIFETIME_H, policy_of, MLP)
import simulation as _sim

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
REG = "CISO"
CI = load_region(REG)
P_DISRUPT = 0.30
ELEC_PRICE = 0.10
N_MC = 400                      # was 20
LEAD_RANGE = (26.0, 52.0)
AFR_MULT = 2.0
AFR_GEN = {"G1": 0.06, "G2": 0.04, "G3": 0.025}
INC_PER_YEAR = 1.5
INC_FRAC = 0.15
HORIZON_H = 8760

models = pickle.load(open(os.path.join(RES, "dqn_models.pkl"), "rb"))
_q = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], np.random.default_rng(0))
_q.W = [np.array(w) for w in models[REG]["W"]]
_q.b = [np.array(b) for b in models[REG]["b"]]
POL = policy_of(_q)

DEMAND_SCALE = 1.0
_BATCH_AVG_BASE = 27000.0 / 168.0


def demand_profile():
    return (_sim.U_INT[:, :168].sum(0) * 4.0 + _BATCH_AVG_BASE) * DEMAND_SCALE


# ---------------------------------------------------------------- shortfall cache
_CUM = {}


def _cum_for(cap, need_tiled):
    key = round(float(cap), 3)
    c = _CUM.get(key)
    if c is None:
        if len(_CUM) > 4000:
            _CUM.clear()
        c = np.concatenate([[0.0], np.cumsum(np.maximum(0.0, need_tiled - cap))])
        _CUM[key] = c
    return c


# ------------------------------------------------------- common random scenarios
def scenario_table(n_mc=N_MC, p_disrupt=P_DISRUPT, lead_range=LEAD_RANGE, seed=90210):
    """Draw the scenario level randomness once so that every candidate fleet is
    evaluated on an identical set of disruption scenarios (common random numbers)."""
    rng = np.random.default_rng(seed)
    disrupted = rng.random(n_mc) < p_disrupt
    lead = np.where(disrupted, rng.uniform(*lead_range, n_mc) * 168.0, 2 * 168.0)
    inc_times = []
    for m in range(n_mc):
        rate = INC_PER_YEAR * (1.5 if disrupted[m] else 1.0)
        k = rng.poisson(rate)
        inc_times.append(np.sort(rng.uniform(0, HORIZON_H, k)))
    return dict(disrupted=disrupted, lead=lead, inc_times=inc_times,
                fail_seeds=rng.integers(0, 2 ** 31 - 1, n_mc))


SCEN = scenario_table()


def availability_risk(x, scen=None, n_mc=None):
    """Risk adjusted annual unserved work in weekly equivalent core hours.

    Implements Equation 12 unchanged: the mean plus one half of the ninety fifth
    percentile of the annual shortfall distribution. Only the estimator improves.
    """
    scen = scen or SCEN
    n_mc = n_mc or len(scen["disrupted"])
    n1, n2, n3, sp = [int(round(v)) for v in x]
    n0 = {"G1": n1, "G2": n2, "G3": n3}
    cores = {g: CAT[g]["cores"] for g in GENS}
    need_tiled = np.resize(demand_profile(), HORIZON_H)
    ann = np.empty(n_mc)

    for m in range(n_mc):
        rng = np.random.default_rng(int(scen["fail_seeds"][m]))
        mult = AFR_MULT if scen["disrupted"][m] else 1.0
        lead = float(scen["lead"][m])

        # candidate independent failure events, drawn at the initial rate and
        # thinned at processing time by the surviving share of that generation
        events = []
        for g in GENS:
            if n0[g] <= 0:
                continue
            k = rng.poisson(n0[g] * AFR_GEN[g] * mult)
            for tt in rng.uniform(0, HORIZON_H, k):
                events.append((float(tt), g, rng.random()))
        for tt in scen["inc_times"][m]:
            events.append((float(tt), "_INC", rng.random()))
        events.sort(key=lambda e: e[0])

        active = dict(n0)
        spares = sp
        repair = []          # (return_time, gen or None)
        cap = sum(active[g] * cores[g] for g in GENS)
        cum = _cum_for(cap, need_tiled)
        last = 0.0
        unserved = 0.0

        def close(t_end, cap_now, cum_now, t_start):
            a, b = int(np.ceil(t_start)), int(np.ceil(min(t_end, HORIZON_H)))
            if b > a:
                return cum_now[b] - cum_now[a]
            return 0.0

        for (tt, kind, u) in events:
            # process completed repairs and restocks up to tt
            while repair and repair[0][0] <= tt:
                rt, g = repair.pop(0)
                unserved += close(rt, cap, cum, last)
                last = rt
                if g is None:
                    spares += 1
                else:
                    active[g] += 1
                    cap = sum(active[q] * cores[q] for q in GENS)
                    cum = _cum_for(cap, need_tiled)
            unserved += close(tt, cap, cum, last)
            last = tt
            if kind == "_INC":
                tot = sum(active.values())
                if tot <= 0:
                    continue
                k = max(1, int(round(INC_FRAC * tot)))
                for _ in range(k):
                    pool = [g for g in GENS if active[g] > 0]
                    if not pool:
                        break
                    g = pool[int(rng.integers(len(pool)))]
                    active[g] -= 1
                    if spares > 0:
                        spares -= 1
                        active[g] += 1
                        repair.append((tt + lead, None))
                    else:
                        repair.append((tt + lead, g))
            else:
                g = kind
                if active[g] <= 0 or u > active[g] / max(n0[g], 1):
                    continue          # thinning: rate tracks the surviving fleet
                active[g] -= 1
                if spares > 0:
                    spares -= 1
                    active[g] += 1
                    repair.append((tt + lead, None))
                else:
                    repair.append((tt + lead, g))
            repair.sort(key=lambda r: r[0])
            cap = sum(active[q] * cores[q] for q in GENS)
            cum = _cum_for(cap, need_tiled)

        while repair:
            rt, g = repair.pop(0)
            if rt >= HORIZON_H:
                break
            unserved += close(rt, cap, cum, last)
            last = rt
            if g is None:
                spares += 1
            else:
                active[g] += 1
            cap = sum(active[q] * cores[q] for q in GENS)
            cum = _cum_for(cap, need_tiled)
        unserved += close(HORIZON_H, cap, cum, last)
        ann[m] = unserved

    ann = ann / 52.0
    return dict(f2=float(ann.mean() + 0.5 * np.quantile(ann, 0.95)),
                mean=float(ann.mean()), q95=float(np.quantile(ann, 0.95)),
                cvar90=float(ann[ann >= np.quantile(ann, 0.90)].mean()) if n_mc >= 10 else float(ann.max()),
                p_short=float((ann > 1.0).mean()))


def evaluate_true(x, seed=0, idle=0.0, weeks=(9, 10, 11, 12)):
    n1, n2, n3, sp = [int(round(v)) for v in x]
    _sim.IDLE_FRAC = idle
    carb, en, un_op = [], [], []
    for k, wk in enumerate(weeks):
        env = ClusterEnv(CI, fleet=(n1, n2, n3), spares=sp, week_start=wk * 168,
                         disrupt=None, seed=1000 + seed + k)
        s = env.reset()
        for _ in range(env.T):
            s, _, done = env.step(POL(s))
            if done:
                break
        carb.append(env.stats["carbon"] + env.stats.get("carbon_terminal", 0.0))
        en.append(env.stats["energy"])
        un_op.append(env.stats["unserved"])
    _sim.IDLE_FRAC = 0.0
    carb, en, un_op = map(np.array, (carb, en, un_op))
    rk = availability_risk(x)
    owned = dict(zip(GENS, (n1, n2, n3)))
    emb = sum(owned[g] * CAT[g]["embodied"] for g in GENS) + sp * CAT["G3"]["embodied"]
    capex = sum(owned[g] * CAT[g]["price"] for g in GENS) + sp * CAT["G3"]["price"]
    f1 = float(carb.mean() + emb * 168 / LIFETIME_H)
    f3 = float(capex * 168 / LIFETIME_H + en.mean() * ELEC_PRICE)
    return dict(n1=n1, n2=n2, n3=n3, sp=sp, f1=round(f1, 3),
                f2=round(rk["f2"] + float(np.mean(un_op)), 3), f3=round(f3, 3),
                op_carbon=round(float(carb.mean()), 3),
                emb_carbon=round(emb * 168 / LIFETIME_H, 3),
                risk_mean=round(rk["mean"], 3), risk_q95=round(rk["q95"], 3),
                risk_cvar90=round(rk["cvar90"], 3), p_short=round(rk["p_short"], 4),
                unserved_op=round(float(np.mean(un_op)), 3),
                energy=round(float(en.mean()), 2))


BOUNDS = np.array([[0, 24], [0, 16], [0, 16], [0, 6]], float)
CAP_MIN = 360.0


def lhs(n, seed):
    rng = np.random.default_rng(seed)
    u = (rng.permuted(np.tile(np.arange(n), (4, 1)), axis=1).T + rng.random((n, 4))) / n
    return BOUNDS[:, 0] + u * (BOUNDS[:, 1] - BOUNDS[:, 0])


def phase_sample(tag, seed, n=70, idle=0.0):
    X = lhs(n, seed)
    rows, t0 = [], time.time()
    for i, x in enumerate(X):
        if sum(int(round(v)) * CAT[g]["cores"] for v, g in zip(x[:3], GENS)) < 160:
            x = x.copy(); x[2] = max(x[2], 6)
        rows.append(evaluate_true(x, seed=1000 + i, idle=idle))
        if i % 20 == 0:
            print(tag, i, "%.1fs" % (time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df["eval_s"] = (time.time() - t0) / len(X)
    df.to_csv(os.path.join(RES, f"rev_samples_{tag}.csv"), index=False)
    print(tag, "avg true eval %.2f s" % df.eval_s.iloc[0], flush=True)


def phase_fit_opt(tags=("a", "b", "c"), idle=0.0, label="rev"):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import r2_score, mean_squared_error
    df = pd.concat([pd.read_csv(os.path.join(RES, f"rev_samples_{t}.csv")) for t in tags],
                   ignore_index=True)
    X = df[["n1", "n2", "n3", "sp"]].to_numpy(float)
    rng = np.random.default_rng(3)
    idx = rng.permutation(len(df))
    n = len(df)
    n_tr, n_cal = int(0.62 * n), int(0.19 * n)
    tr, cal, te = idx[:n_tr], idx[n_tr:n_tr + n_cal], idx[n_tr + n_cal:]
    sur, metrics = {}, {}
    t0 = time.time()
    for f in ("f1", "f2", "f3"):
        y = df[f].to_numpy(float)
        ens = []
        for k in range(5):
            bi = rng.integers(0, len(tr), len(tr))
            g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                          subsample=0.9, random_state=k)
            g.fit(X[tr][bi], y[tr][bi])
            ens.append(g)
        sur[f] = ens

        def pred(ix):
            P = np.stack([g.predict(X[ix]) for g in ens])
            return P.mean(0), P.std(0)

        # conformal factor fitted on the calibration block only
        mu_c, sd_c = pred(cal)
        lam = float(np.quantile(np.abs(y[cal] - mu_c) / np.maximum(sd_c, 1e-9), 0.95) / 1.96)
        # coverage reported on a disjoint test block
        mu_t, sd_t = pred(te)
        raw = float(np.mean(np.abs(y[te] - mu_t) <= 1.96 * np.maximum(sd_t, 1e-9)))
        cal_cov = float(np.mean(np.abs(y[te] - mu_t) <= 1.96 * lam * np.maximum(sd_t, 1e-9)))
        metrics[f] = dict(r2=round(float(r2_score(y[te], mu_t)), 4),
                          rmse=round(float(np.sqrt(mean_squared_error(y[te], mu_t))), 4),
                          mean_std=round(float(sd_t.mean()), 4),
                          coverage95_raw=round(raw, 3), conformal_lambda=round(lam, 3),
                          coverage95_cal=round(cal_cov, 3),
                          n_train=len(tr), n_cal=len(cal), n_test=len(te))
    fit_s = time.time() - t0
    t0 = time.time(); _ = [g.predict(X[:8]) for g in sur["f1"]]
    sur_eval_s = (time.time() - t0) / 8

    from pymoo.core.problem import Problem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair

    class Fleet(Problem):
        def __init__(self):
            super().__init__(n_var=4, n_obj=3, n_ieq_constr=1,
                             xl=BOUNDS[:, 0], xu=BOUNDS[:, 1], vtype=int)

        def _evaluate(self, Xa, out, **kw):
            F = np.zeros((len(Xa), 3))
            for j, f in enumerate(("f1", "f2", "f3")):
                F[:, j] = np.mean([g.predict(Xa) for g in sur[f]], axis=0)
            cap = Xa[:, 0] * 8 + Xa[:, 1] * 32 + Xa[:, 2] * 40
            out["F"] = F
            out["G"] = (CAP_MIN - cap)[:, None]

    alg = NSGA2(pop_size=64, sampling=IntegerRandomSampling(),
                crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair()),
                mutation=PM(eta=20, repair=RoundingRepair()))
    t0 = time.time()
    r = minimize(Fleet(), alg, ("n_gen", 60), seed=5, verbose=False)
    opt_s = time.time() - t0
    Xp = np.unique(r.X.astype(int), axis=0)
    true_rows = [evaluate_true(x, seed=7000 + i, idle=idle) for i, x in enumerate(Xp)]
    pt = pd.DataFrame(true_rows)
    F = pt[["f1", "f2", "f3"]].to_numpy()
    nd = np.ones(len(F), bool)
    for i in range(len(F)):
        for j in range(len(F)):
            if i != j and np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                nd[i] = False
                break
    pt["nondom"] = nd
    pt.to_csv(os.path.join(RES, f"pareto_true_{label}.csv"), index=False)
    true_eval_s = float(df.eval_s.iloc[0])
    n_evals = 64 * 60
    speed = dict(true_eval_s=round(true_eval_s, 3), surrogate_eval_s=round(sur_eval_s, 5),
                 nsga_evals=n_evals, nsga_time_surrogate_s=round(opt_s, 1),
                 nsga_time_true_est_s=round(n_evals * true_eval_s, 0),
                 speedup=round(n_evals * true_eval_s / (opt_s + fit_s + len(df) * true_eval_s), 1),
                 fit_s=round(fit_s, 1), n_design=len(df))
    json.dump(dict(metrics=metrics, speed=speed),
              open(os.path.join(RES, f"surrogate_metrics_{label}.json"), "w"), indent=1)
    print(json.dumps(metrics, indent=1))
    print(speed)
    print(pt[pt.nondom].sort_values("f1")[
        ["n1", "n2", "n3", "sp", "f1", "op_carbon", "emb_carbon", "f2", "f3"]].to_string())


if __name__ == "__main__":
    ph = sys.argv[1]
    if ph.startswith("sample"):
        tag = ph.split("_")[1]
        seed = {"a": 21, "b": 22, "c": 23}[tag]
        phase_sample(tag, seed)
    elif ph == "fit_opt":
        phase_fit_opt()
