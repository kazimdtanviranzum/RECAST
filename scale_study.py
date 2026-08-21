"""Scale study (revision item 11): re optimize the frontier at larger scale.

The reference cluster of the first version holds twenty servers. This script
replicates the measured workload k times, scales the decision bounds and the
capacity constraint by k, and repeats the full surrogate assisted search. The
resilience premium is then a re optimized quantity at each scale rather than a
proportional rescaling of one solution.
"""
import os, sys, json, time
import numpy as np, pandas as pd
import simulation as sim
import upper_rev as U

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
base = U.BOUNDS.copy()

sim.VM_SCALE = K
U.DEMAND_SCALE = float(K)
U.BOUNDS = base * K
U.CAP_MIN = 360.0 * K
U._CUM.clear()

t0 = time.time()
X = U.lhs(90, 31)
rows = []
for i, x in enumerate(X):
    if sum(int(round(v)) * U.CAT[g]["cores"] for v, g in zip(x[:3], U.GENS)) < U.CAP_MIN * 0.45:
        x = x.copy(); x[2] = max(x[2], 6 * K)
    rows.append(U.evaluate_true(x, seed=2000 + i))
    if i % 30 == 0:
        print("design", i, "%.0fs" % (time.time() - t0), flush=True)
df = pd.DataFrame(rows)
df["eval_s"] = (time.time() - t0) / len(X)
df.to_csv(os.path.join(RES, f"scale{K}_samples.csv"), index=False)

F = df[["f1", "f2", "f3"]].to_numpy()
nd = np.ones(len(F), bool)
for i in range(len(F)):
    for j in range(len(F)):
        if i != j and np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
            nd[i] = False; break
front = df[nd].sort_values("f1")
mn = front.iloc[0]
mr = front.sort_values(["f2", "f1"]).iloc[0]
out = dict(scale=K, n_design=len(df), n_nondom=int(nd.sum()),
           min_carbon=dict(fleet=[int(mn.n1), int(mn.n2), int(mn.n3), int(mn.sp)],
                           f1=float(mn.f1), op=float(mn.op_carbon), emb=float(mn.emb_carbon),
                           f2=float(mn.f2)),
           min_risk=dict(fleet=[int(mr.n1), int(mr.n2), int(mr.n3), int(mr.sp)],
                         f1=float(mr.f1), op=float(mr.op_carbon), emb=float(mr.emb_carbon),
                         f2=float(mr.f2)),
           premium_pct=round(100 * (mr.f1 / mn.f1 - 1), 2),
           spare_share_pct=round(100 * mr.sp / max(mr.n1 + mr.n2 + mr.n3, 1), 2))
json.dump(out, open(os.path.join(RES, f"scale{K}_front.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
