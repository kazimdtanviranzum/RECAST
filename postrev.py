"""Post revision analyses on the corrected availability model.

Produces (a) the representative fleet table from the re evaluated Pareto set,
(b) the disruption sensitivity table, now monotone because 400 common random
number scenarios replace 20 independent ones, and (c) the scale study requested
as revision item 11, which repeats the frontier at larger fleet and workload
scale to test whether the resilience premium is a property of the small
reference cluster or of the structure of the problem.
"""
import os, json
import numpy as np
import pandas as pd
import upper_rev as U
from upper_rev import availability_risk, evaluate_true, scenario_table

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# ---------------------------------------------------------------- representatives
pt = pd.read_csv(os.path.join(RES, "pareto_true_rev.csv"))
nd = pt[pt.nondom].sort_values("f1").reset_index(drop=True)
min_c = nd.iloc[0]
min_r = nd.sort_values(["f2", "f1"]).iloc[0]
# balanced: knee point by normalized distance to the utopia corner
Fn = nd[["f1", "f2", "f3"]].to_numpy(float)
Fn = (Fn - Fn.min(0)) / np.maximum(Fn.max(0) - Fn.min(0), 1e-9)
bal = nd.iloc[int(np.argmin(np.linalg.norm(Fn, axis=1)))]

reps = {}
for name, row in (("Min carbon", min_c), ("Balanced", bal), ("Min risk", min_r)):
    reps[name] = {k: (float(row[k]) if k not in ("n1", "n2", "n3", "sp") else int(row[k]))
                  for k in ("n1", "n2", "n3", "sp", "f1", "f2", "f3", "op_carbon",
                            "emb_carbon", "risk_mean", "risk_q95", "risk_cvar90", "energy")}
reps["premium_pct"] = round(100 * (min_r.f1 / min_c.f1 - 1), 2)
reps["cost_premium_pct"] = round(100 * (min_r.f3 / min_c.f3 - 1), 2)
reps["emb_delta"] = round(float(min_r.emb_carbon - min_c.emb_carbon), 2)
reps["op_delta"] = round(float(min_r.op_carbon - min_c.op_carbon), 2)
reps["n_nondom"] = int(len(nd))
json.dump(reps, open(os.path.join(RES, "representative_fleets_rev.json"), "w"), indent=1)
print("representatives:", json.dumps({k: v for k, v in reps.items() if not isinstance(v, dict)}, indent=1))

# ---------------------------------------------------------------- sensitivity
fleets = {n: (int(reps[n]["n1"]), int(reps[n]["n2"]), int(reps[n]["n3"]), int(reps[n]["sp"]))
          for n in ("Min carbon", "Balanced", "Min risk")}
sens = {"probability": {}, "lead": {}}
for p in (0.1, 0.3, 0.5, 0.7):
    sc = scenario_table(p_disrupt=p, seed=90210)
    sens["probability"]["p=%.1f" % p] = {n: round(availability_risk(x, scen=sc)["f2"], 1)
                                        for n, x in fleets.items()}
for lo, hi, tag in ((4, 8, "4 to 8"), (26, 52, "26 to 52"), (52, 78, "52 to 78")):
    sc = scenario_table(lead_range=(float(lo), float(hi)), seed=90210)
    sens["lead"][tag] = {n: round(availability_risk(x, scen=sc)["f2"], 1)
                         for n, x in fleets.items()}
json.dump(sens, open(os.path.join(RES, "sensitivity_rev.json"), "w"), indent=1)
print("\nsensitivity:", json.dumps(sens, indent=1))

# ---------------------------------------------------------------- scale study
scale_rows = []
base_bounds = U.BOUNDS.copy()
for k in (1, 4, 16):
    U.DEMAND_SCALE = float(k)
    U.BOUNDS = base_bounds * k
    U.CAP_MIN = 360.0 * k
    U._CUM.clear()
    xs_min = tuple(int(round(v)) * k for v in (fleets["Min carbon"]))
    xs_res = tuple(int(round(v)) * k for v in (fleets["Min risk"]))
    r_min = availability_risk(xs_min)
    r_res = availability_risk(xs_res)
    emb = lambda x: (x[0] * U.CAT["G1"]["embodied"] + x[1] * U.CAT["G2"]["embodied"]
                     + x[2] * U.CAT["G3"]["embodied"] + x[3] * U.CAT["G3"]["embodied"]) * 168 / U.LIFETIME_H
    scale_rows.append(dict(scale=k, fleet_min=str(xs_min), fleet_res=str(xs_res),
                           risk_min=round(r_min["f2"], 1), risk_res=round(r_res["f2"], 1),
                           emb_min=round(emb(xs_min), 1), emb_res=round(emb(xs_res), 1),
                           emb_premium_pct=round(100 * (emb(xs_res) / emb(xs_min) - 1), 1)))
    print("scale", k, scale_rows[-1], flush=True)
U.DEMAND_SCALE = 1.0
U.BOUNDS = base_bounds
U.CAP_MIN = 360.0
pd.DataFrame(scale_rows).to_csv(os.path.join(RES, "scale_study.csv"), index=False)
print("\nscale study written")
