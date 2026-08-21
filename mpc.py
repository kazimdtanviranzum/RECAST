"""Receding horizon model predictive control baseline (revision item 7).

At every hour the controller solves a linear program over a rolling horizon of H
hours using the same carbon intensity lookahead that the learned policy observes.
The program allocates the remaining work of every queued job across the horizon so
that total carbon weighted core hours are minimized subject to job width limits,
deadline feasibility, and hourly fleet headroom. Only the first hour of the
solution is applied, after which the program is resolved. This is the natural
optimization based competitor to the learned scheduler: the dynamics are known,
the action is a scalar service rate, and short horizon intensity forecasts are
available, so a reviewer will expect the comparison.

The controller is restricted to the same five level action grid as the learned
policy so that the comparison isolates the decision rule and not the action space.
"""
import os, json
import numpy as np
from scipy.optimize import linprog
from simulation import ClusterEnv, CAT, GENS, VM_CORES, load_region, shape_at

ACTIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def _headroom_forecast(env, H):
    """Interactive demand is a deterministic weekly profile in this model, so the
    controller is given the same profile the simulator uses. Capacity is taken as
    the currently active fleet, which the controller cannot forecast failures for."""
    cap = env.capacity()
    hs = []
    for k in range(H):
        tt = min(env.t + k, env.T - 1)
        dint = float(env.uint[:, tt].sum() * VM_CORES)
        hs.append(max(0.0, cap - dint))
    return np.array(hs)


def mpc_action(env, H=12):
    """Solve the horizon LP and return the action index closest to its first move."""
    q = [j for j in env.jobs if j["arr"] <= env.t and j["rem"] > 1e-9]
    if not q:
        return 4
    H = int(min(H, env.T - env.t))
    if H <= 0:
        return 4
    ci = env.ci[env.t:env.t + H]
    if len(ci) < H:
        ci = np.concatenate([ci, np.full(H - len(ci), ci[-1] if len(ci) else 0.0)])
    head = _headroom_forecast(env, H)
    n = len(q)

    # decision vector x[j, k] = core hours of job j served in horizon slot k
    c = np.tile(ci, n)                      # carbon weight per core hour
    A_ub, b_ub = [], []
    # hourly headroom coupling
    for k in range(H):
        row = np.zeros(n * H)
        row[k::H] = 1.0
        A_ub.append(row)
        b_ub.append(head[k])
    A_eq, b_eq = [], []
    bounds = []
    for i, j in enumerate(q):
        slots = np.arange(env.t, env.t + H)
        feasible = slots < j["dl"]
        reachable = float(j["w"]) * feasible.sum()
        target = min(j["rem"], reachable)
        row = np.zeros(n * H)
        row[i * H:(i + 1) * H] = 1.0
        if j["dl"] <= env.t + H:
            # deadline falls inside the horizon: the work must be finished
            A_eq.append(row)
            b_eq.append(target)
        else:
            # deadline beyond the horizon: serve at least the amount needed to stay
            # feasible once the horizon closes
            must = max(0.0, j["rem"] - float(j["w"]) * (j["dl"] - env.t - H))
            A_ub.append(-row)
            b_ub.append(-min(must, target))
        for k in range(H):
            bounds.append((0.0, float(j["w"]) if feasible[k] else 0.0))

    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=np.array(A_eq) if A_eq else None,
                b_eq=np.array(b_eq) if b_eq else None,
                bounds=bounds, method="highs")
    if not r.success:
        return 4
    X = r.x.reshape(n, H)
    want = float(X[:, 0].sum())

    # translate the desired first hour volume into the shared action grid
    run = np.zeros(n)
    for i, j in enumerate(q):
        need = max(0.0, j["rem"] - j["w"] * max(0, j["dl"] - env.t - 1))
        run[i] = min(j["w"], need)
    forced = run.sum()
    cap = env.capacity()
    dint = float(env.uint[:, env.t].sum() * VM_CORES)
    head_v = max(0.0, cap - dint - forced)
    if head_v <= 1e-9:
        return 0
    frac = np.clip((want - forced) / head_v, 0.0, 1.0)
    return int(np.argmin(np.abs(ACTIONS - frac)))


def run_mpc(ci, H=12, fleet=(6, 6, 8), spares=0, weeks=(9, 10, 11, 12), seed=500):
    agg = dict(energy=0., carbon=0., unserved=0., delay=0., served=0.)
    for k, wk in enumerate(weeks):
        env = ClusterEnv(ci, fleet=fleet, spares=spares, week_start=wk * 168, seed=seed + k)
        env.reset()
        for _ in range(env.T):
            _, _, done = env.step(mpc_action(env, H=H))
            if done:
                break
        st = env.stats
        agg["energy"] += st["energy"]
        agg["carbon"] += st["carbon"] + st.get("carbon_terminal", 0.0)
        agg["unserved"] += st["unserved"]
        agg["served"] += st["served_batch"]
        agg["delay"] += float(np.mean(st["delay"])) if st["delay"] else 0.0
    for k in agg:
        agg[k] /= len(weeks)
    return agg


if __name__ == "__main__":
    RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    out = {}
    for reg in ("CISO", "ERCO", "DE", "SE"):
        ci = load_region(reg)
        out[reg] = {}
        for H in (6, 12, 24):
            m = run_mpc(ci, H=H)
            out[reg]["H%d" % H] = {k: round(float(v), 3) for k, v in m.items()}
            print(reg, "H=%d" % H, {k: round(float(v), 2) for k, v in m.items()}, flush=True)
        json.dump(out, open(os.path.join(RES, "mpc_baseline.json"), "w"), indent=1)
