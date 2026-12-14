"""Resumable multi seed replication of the operational level (revision item 1).

Each invocation trains for at most BUDGET seconds and appends its results, so the
sweep can be completed across several short sessions. Seed selection uses the
validation weeks only. The deployed policy per seed is chosen by the same
validation gate that the manuscript describes, so the gate is evaluated as a
procedure across independent training runs and not on a single lucky draw.
"""
import os, sys, json, time
import numpy as np
from simulation import (load_region, train_dqn, policy_of, run_policy,
                        POL_IMMEDIATE, POL_THRESH)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
STORE = os.path.join(RES, "seed_sweep.json")
SEEDS = [11, 29, 47, 63, 88, 101, 137]
# Seeds trained per grid for the published tables (Table 8): the sweep was stopped
# after the first 2 seeds on Texas and the first 3 on Sweden, where the gate never
# deployed the learned policy. Raise a count to extend the sweep.
SEED_COUNT = {"CISO": 7, "ERCO": 2, "DE": 7, "SE": 3}
VAL_WEEKS, TEST_WEEKS = (7, 8), (9, 10, 11, 12)
GRIDS = ("ERCO", "CISO", "DE", "SE")
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 480.0

def load():
    return json.load(open(STORE)) if os.path.exists(STORE) else {}

def save(d):
    json.dump(d, open(STORE, "w"), indent=1)

def baselines(ci):
    out = {}
    for name, pol in (("Immediate", POL_IMMEDIATE), ("CI_Threshold", POL_THRESH)):
        v = run_policy(ci, pol, weeks=VAL_WEEKS, seed=400)
        e = run_policy(ci, pol, weeks=TEST_WEEKS, seed=500)
        out[name] = dict(val=float(v["carbon"]), test=float(e["carbon"]),
                         energy=float(e["energy"]), delay=float(e["delay"]),
                         unserved=float(e["unserved"]), served=float(e["served"]))
    return out

def main():
    d = load(); t_start = time.time()
    for reg in GRIDS:
        ci = load_region(reg)
        d.setdefault(reg, {})
        if "baselines" not in d[reg]:
            d[reg]["baselines"] = baselines(ci); save(d)
        d[reg].setdefault("seeds", {})
        for sd in SEEDS[:SEED_COUNT[reg]]:
            if str(sd) in d[reg]["seeds"]:
                continue
            if time.time() - t_start > BUDGET:
                rem = sum(SEED_COUNT[g] - len(d[g].get("seeds", {})) for g in GRIDS if g in d)
                rem += sum(SEED_COUNT[g] for g in GRIDS if g not in d)
                print("budget reached; %d runs remain" % rem, flush=True); save(d); return
            t0 = time.time()
            q, hist = train_dqn(reg, fleet=(6, 6, 8), episodes=400, seed=sd)
            pol = policy_of(q)
            v = run_policy(ci, pol, weeks=VAL_WEEKS, seed=400)
            e = run_policy(ci, pol, weeks=TEST_WEEKS, seed=500)
            b = d[reg]["baselines"]
            cands = {"DQN": v["carbon"], "Immediate": b["Immediate"]["val"],
                     "CI_Threshold": b["CI_Threshold"]["val"]}
            sel = min(cands, key=cands.get)
            gated = e["carbon"] if sel == "DQN" else b[sel]["test"]
            d[reg]["seeds"][str(sd)] = dict(
                val=float(v["carbon"]), test=float(e["carbon"]), energy=float(e["energy"]),
                delay=float(e["delay"]), unserved=float(e["unserved"]),
                served=float(e["served"]), gate=sel, gated_test=float(gated),
                ret_tail=float(np.mean(hist[-50:])), train_s=round(time.time() - t0, 1))
            save(d)
            print("%s %d val %.2f test %.2f gate %s (%.0fs)"
                  % (reg, sd, v["carbon"], e["carbon"], sel, time.time() - t0), flush=True)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
