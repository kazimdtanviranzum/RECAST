"""Power gating sensitivity (Table 14, Figure 7c).

Re evaluates the minimum carbon, balanced and minimum risk plans of
results/representative_fleets_rev.json with the true simulator at the gating
fractions IDLE_FRAC = 0, 0.5 and 1 (Section 8.6) and writes
results/idle_sensitivity.csv with one row per fraction and plan.
"""
import os, json
import pandas as pd
from upper_rev import evaluate_true

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
reps = json.load(open(os.path.join(RES, "representative_fleets_rev.json")))
rows = []
for idle in (0.0, 0.5, 1.0):
    for name in ("Min carbon", "Balanced", "Min risk"):
        r = reps[name]
        e = evaluate_true((r["n1"], r["n2"], r["n3"], r["sp"]), seed=0, idle=idle)
        rows.append(dict(idle=idle, fleet=name, f1=e["f1"], op=e["op_carbon"],
                         emb=e["emb_carbon"], f3=e["f3"], energy=e["energy"]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, "idle_sensitivity.csv"), index=False)
