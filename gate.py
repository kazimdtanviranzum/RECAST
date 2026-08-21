"""Validation gated policy selection: the deployed RECAST policy is the candidate
(learned DQN or dispatch heuristic) with lowest carbon on the validation week."""
import os, json, pickle
import numpy as np
from simulation import (load_region, ClusterEnv, MLP, policy_of, run_policy,
                        POL_IMMEDIATE, POL_THRESH)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
models = pickle.load(open(os.path.join(RES, "dqn_models.pkl"), "rb"))
res = json.load(open(os.path.join(RES, "lower_level_results.json")))
gate = {}
for reg in ("CISO", "ERCO", "DE", "SE"):
    ci = load_region(reg)
    q = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], np.random.default_rng(0))
    q.W = [np.array(w) for w in models[reg]["W"]]; q.b = [np.array(b) for b in models[reg]["b"]]
    cands = {"DQN": policy_of(q), "Immediate": POL_IMMEDIATE, "CI_Threshold": POL_THRESH}
    val = {n: run_policy(ci, p, fleet=(6, 6, 8), weeks=(7, 8), seed=400)["carbon"] for n, p in cands.items()}
    sel = min(val, key=val.get)
    m = run_policy(ci, cands[sel], fleet=(6, 6, 8), weeks=(9, 10, 11, 12), seed=500)
    res[reg]["RECAST_Gated"] = {k: round(float(v), 3) for k, v in m.items()}
    gate[reg] = dict(selected=sel, validation={k: round(v, 3) for k, v in val.items()})
    print(reg, "->", sel, "| eval carbon", round(m["carbon"], 2))
json.dump(res, open(os.path.join(RES, "lower_level_results.json"), "w"), indent=1)
json.dump(gate, open(os.path.join(RES, "gate_selection.json"), "w"), indent=1)
red = {reg: {n: round(100 * (v["Immediate"]["carbon"] - m["carbon"]) / v["Immediate"]["carbon"], 2)
             for n, m in v.items()} for reg, v in res.items()}
json.dump(red, open(os.path.join(RES, "carbon_reduction_pct.json"), "w"), indent=1)
print(json.dumps(red, indent=1))
