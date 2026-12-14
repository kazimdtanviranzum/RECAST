"""Perfect foresight bound for batch scheduling (Tables 7 and 8).

For each held out week the bound solves one linear program with complete knowledge
of the hourly carbon intensity of that week. Every batch job j that arrives in the
week is served at most w(j) core hours per hour, only in hours a(j) <= t < d'(j),
where d'(j) = max(d(j), a(j) + ceil(size/w(j))) is the earliest feasible deadline,
and the batch work of hour t may not exceed the headroom left by the interactive
load on the reference fleet (6, 6, 8). Work whose window extends beyond the week is
charged at the weekly mean intensity, as reported carbon is in the simulator.
Batch energy is priced at the full load energy per core hour of generation 3.

The bound on total weekly carbon is
    oracle_total = immediate_total - (batch_asap - batch_oracle),
where batch_asap is the same batch accounting applied to immediate dispatch.
Writes results/oracle_bounds.json.
"""
import os, json, math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from simulation import (ClusterEnv, CAT, VM_CORES, load_region, shape_at, POL_IMMEDIATE)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RES, exist_ok=True)
WEEKS = (9, 10, 11, 12)
PK = CAT["G3"]["pmax"] / CAT["G3"]["cores"] / 1000.0 * float(shape_at(1.0))   # kWh per core hour


def immediate_week(ci_full, wk):
    env = ClusterEnv(ci_full, fleet=(6, 6, 8), week_start=wk * 168, seed=500)
    s = env.reset(); batch = 0.0
    while True:
        pre = env.stats["served_batch"]; t = env.t
        s, _, done = env.step(POL_IMMEDIATE(s))
        batch += (env.stats["served_batch"] - pre) * PK * env.ci[t] / 1000.0
        if done:
            break
    term = env.stats["carbon_terminal"]
    return env.stats["carbon"] + term, batch + term


def oracle_week(ci_full, wk):
    env = ClusterEnv(ci_full, fleet=(6, 6, 8), week_start=wk * 168, seed=500)
    env.reset()
    T, ci, ref, cap = env.T, env.ci, env.ci_ref, env.capacity()
    head = np.array([max(0.0, cap - float(env.uint[:, t].sum() * VM_CORES)) for t in range(T)])
    jobs = [j for j in env.jobs if j["arr"] < T]
    cost, ub, er, ec, ur, uc, beq = [], [], [], [], [], [], []
    n = 0
    for k, j in enumerate(jobs):
        dl = max(j["dl"], j["arr"] + int(math.ceil(j["rem"] / j["w"] - 1e-9)))
        for t in range(j["arr"], min(dl, T)):
            cost.append(PK * ci[t] / 1000.0); ub.append(j["w"])
            er.append(k); ec.append(n); ur.append(t); uc.append(n); n += 1
        if dl > T:                                   # remainder beyond the week
            cost.append(PK * ref / 1000.0); ub.append(None)
            er.append(k); ec.append(n); n += 1
        beq.append(j["rem"])
    r = linprog(cost,
                A_ub=coo_matrix((np.ones(len(ur)), (ur, uc)), shape=(T, n)), b_ub=head,
                A_eq=coo_matrix((np.ones(len(er)), (er, ec)), shape=(len(jobs), n)), b_eq=beq,
                bounds=[(0, u) for u in ub], method="highs")
    assert r.status == 0, r.message
    return float(r.fun)


out = {}
for reg in ("CISO", "ERCO", "DE", "SE"):
    ci = load_region(reg)
    imm, asap, orc = [], [], []
    for wk in WEEKS:
        tot, b = immediate_week(ci, wk); imm.append(tot); asap.append(b)
        orc.append(oracle_week(ci, wk))
    imm, asap, orc = map(lambda a: float(np.mean(a)), (imm, asap, orc))
    total = imm - (asap - orc)
    out[reg] = dict(immediate_kg=round(imm, 3), batch_asap_kg=round(asap, 3),
                    batch_oracle_kg=round(orc, 3), oracle_total_kg=round(total, 2),
                    oracle_red_pct=round(100 * (imm - total) / imm, 2))
    print(reg, out[reg], flush=True)
json.dump(out, open(os.path.join(RES, "oracle_bounds.json"), "w"), indent=1)
