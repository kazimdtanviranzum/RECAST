"""Lower level training: deployed controller weights and held out evaluation.

Trains the deep Q network of Section 5 once per grid with the deployed seed (11, the
first seed of seeds.py), evaluates it with the two heuristics on the held out weeks
10 to 13, and writes
  results/dqn_models.pkl          network weights per grid (read by gate.py,
                                  upper_rev.py, postrev.py, scale_study.py, explain.py)
  results/training_curves.json    episode returns per grid (Figure 5)
  results/lower_level_results.json  held out weekly metrics per grid and controller
The California network trained here is the controller simulated inside every fleet
evaluation of the planning level; it reproduces results/rev_samples_a.csv exactly.
"""
import os, json, pickle
import numpy as np
from simulation import (load_region, train_dqn, policy_of, run_policy,
                        POL_IMMEDIATE, POL_THRESH)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RES, exist_ok=True)
DEPLOYED_SEED = 11
TEST_WEEKS = (9, 10, 11, 12)

models, curves, res = {}, {}, {}
for reg in ("CISO", "ERCO", "DE", "SE"):
    ci = load_region(reg)
    q, hist = train_dqn(reg, fleet=(6, 6, 8), episodes=400, seed=DEPLOYED_SEED)
    models[reg] = dict(W=[w.tolist() for w in q.W], b=[b.tolist() for b in q.b], seed=DEPLOYED_SEED)
    curves[reg] = [float(h) for h in hist]
    res[reg] = {}
    for name, pol in (("Immediate", POL_IMMEDIATE), ("CI_Threshold", POL_THRESH),
                      ("RECAST_DQN", policy_of(q))):
        m = run_policy(ci, pol, fleet=(6, 6, 8), weeks=TEST_WEEKS, seed=500)
        res[reg][name] = {k: round(float(v), 3) for k, v in m.items()}
    print(reg, {k: v["carbon"] for k, v in res[reg].items()}, flush=True)

pickle.dump(models, open(os.path.join(RES, "dqn_models.pkl"), "wb"))
json.dump(curves, open(os.path.join(RES, "training_curves.json"), "w"))
json.dump(res, open(os.path.join(RES, "lower_level_results.json"), "w"), indent=1)
