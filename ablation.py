"""Reward design ablation (Table 18).

Variant A prices total hourly carbon e(t) CI(t) and ignores work left at the end of
the episode, so deferring past the horizon is free in the reward.
Variant B prices only the timing advantage of the batch work served in hour t,
served(t) * e_core * (CI(t) - weekly mean), and is blind to fleet energy overheads.
Variant C is the final reward of Equation (18): full fleet energy at the deviation of
intensity from the weekly mean (simulation.py). Variant C is reported from
results/seed_sweep.json (seeds.py); A and B are trained here with the deployed seed.
All variants keep the same unserved work and backlog penalties, the same network,
the same 400 episodes, and are scored by the simulator's reported carbon.
Writes results/ablation.json.
"""
import os, json
import numpy as np
import simulation as sim
from simulation import (ClusterEnv, CAT, shape_at, load_region, train_dqn, policy_of,
                        run_policy, POL_IMMEDIATE)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PK = CAT["G3"]["pmax"] / CAT["G3"]["cores"] / 1000.0 * float(shape_at(1.0))
SEED = 11


def make_env(variant):
    class Env(ClusterEnv):
        def step(self, a):
            t = self.t; ci_t = self.ci[t]
            e0, s0, u0 = self.stats["energy"], self.stats["served_batch"], self.stats["unserved"]
            s, _, done = super().step(a)
            e = self.stats["energy"] - e0; served = self.stats["served_batch"] - s0
            un = self.stats["unserved"] - u0
            B = sum(j["rem"] for j in self.jobs if j["arr"] <= self.t and j["rem"] > 1e-9)
            pen = 5.0 * un / 100.0 + 0.002 * B / 100.0
            if variant == "A":
                r = -(e * ci_t / 1000.0 + pen)
            else:
                r = -(served * PK * (ci_t - self.ci_ref) / 1000.0 + pen)
            return s, r, done
    return Env


out = {}
sweep = json.load(open(os.path.join(RES, "seed_sweep.json")))
for reg in ("CISO", "ERCO"):
    ci = load_region(reg)
    imm = run_policy(ci, POL_IMMEDIATE, weeks=(9, 10, 11, 12), seed=500)["carbon"]
    out[reg] = {}
    for v in ("A", "B"):
        sim.ClusterEnv = make_env(v)                 # training environment only
        q, _ = train_dqn(reg, fleet=(6, 6, 8), episodes=400, seed=SEED)
        sim.ClusterEnv = ClusterEnv                  # evaluation with the standard simulator
        m = run_policy(ci, policy_of(q), weeks=(9, 10, 11, 12), seed=500)
        out[reg][v] = dict(carbon=round(float(m["carbon"]), 3),
                           red_pct=round(100 * (imm - m["carbon"]) / imm, 2),
                           served=round(float(m["served"]), 1))
        print(reg, v, out[reg][v], flush=True)
    S = sweep[reg]["seeds"]
    raw = np.mean([S[k]["test"] for k in S]); gat = np.mean([S[k]["gated_test"] for k in S])
    out[reg]["C"] = dict(raw_red_pct=round(100 * (imm - raw) / imm, 2),
                         gated_red_pct=round(100 * (imm - gat) / imm, 2), n_seeds=len(S))
json.dump(out, open(os.path.join(RES, "ablation.json"), "w"), indent=1)
