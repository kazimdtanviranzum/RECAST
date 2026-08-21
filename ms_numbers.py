"""Consolidate every number the revised manuscript quotes into one JSON file."""
import os, json
import numpy as np, pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
R = lambda f: json.load(open(os.path.join(RES, f)))
N = {}

# ---- operational level: multi seed statistics
sw = R("seed_sweep.json"); mpc = R("mpc_baseline.json"); orc = R("oracle_bounds.json")
N["op"] = {}
for g in ("CISO", "ERCO", "DE", "SE"):
    b = sw[g]["baselines"]; S = sw[g]["seeds"]
    imm = b["Immediate"]["test"]; thr = b["CI_Threshold"]["test"]
    raw = np.array([S[k]["test"] for k in S]); gat = np.array([S[k]["gated_test"] for k in S])
    gates = [S[k]["gate"] for k in S]
    red = lambda a: 100 * (imm - a) / imm
    N["op"][g] = dict(
        n_seeds=len(S), immediate=round(imm, 2), threshold=round(thr, 2),
        raw_mean=round(float(raw.mean()), 2), raw_sd=round(float(raw.std(ddof=1)), 2),
        raw_red_mean=round(float(red(raw).mean()), 2), raw_red_sd=round(float(red(raw).std(ddof=1)), 2),
        gated_mean=round(float(gat.mean()), 2), gated_sd=round(float(gat.std(ddof=1)), 2),
        gated_red_mean=round(float(red(gat).mean()), 2), gated_red_sd=round(float(red(gat).std(ddof=1)), 2),
        gate_dqn=gates.count("DQN"), gate_thr=gates.count("CI_Threshold"),
        gate_imm=gates.count("Immediate"),
        n_neg=int((red(gat) < 0).sum()),
        mpc6=round(mpc[g]["H6"]["carbon"], 2), mpc12=round(mpc[g]["H12"]["carbon"], 2),
        mpc24=round(mpc[g]["H24"]["carbon"], 2),
        mpc6_red=round(100 * (imm - mpc[g]["H6"]["carbon"]) / imm, 2),
        mpc12_red=round(100 * (imm - mpc[g]["H12"]["carbon"]) / imm, 2),
        mpc24_red=round(100 * (imm - mpc[g]["H24"]["carbon"]) / imm, 2),
        mpc24_delay=round(mpc[g]["H24"]["delay"], 1),
        mpc24_energy=round(mpc[g]["H24"]["energy"], 1),
        imm_energy=round(b["Immediate"]["energy"], 1), imm_delay=round(b["Immediate"]["delay"], 1),
        oracle_red=orc[g]["oracle_red_pct"], oracle_total=orc[g]["oracle_total_kg"],
        batch_asap=orc[g]["batch_asap_kg"], batch_oracle=orc[g]["batch_oracle_kg"])
    o = N["op"][g]
    o["mpc24_share"] = round(100 * max(o["mpc24_red"], 0) / o["oracle_red"], 1)
    o["dqn_share"] = round(100 * max(o["gated_red_mean"], 0) / o["oracle_red"], 1)

# ---- planning level
reps = R("representative_fleets_rev.json"); N["fleet"] = reps
sm = R("surrogate_metrics_rev.json"); N["surro"] = sm
N["sens"] = R("sensitivity_rev.json")
idle = pd.read_csv(os.path.join(RES, "idle_sensitivity.csv"))
N["idle"] = []
for f in (0.0, 0.5, 1.0):
    d = idle[idle.idle == f].set_index("fleet")
    lo, hi = d.index[0], d.index[-1]
    N["idle"].append(dict(idle=f, premium=round(100 * (d.loc[hi, "f1"] / d.loc[lo, "f1"] - 1), 1),
                          op_lo=round(d.loc[lo, "op"], 1), op_hi=round(d.loc[hi, "op"], 1),
                          emb_lo=round(d.loc[lo, "emb"], 1), emb_hi=round(d.loc[hi, "emb"], 1),
                          f1_lo=round(d.loc[lo, "f1"], 1), f1_hi=round(d.loc[hi, "f1"], 1)))
pt = pd.read_csv(os.path.join(RES, "pareto_true_rev.csv"))
nd = pt[pt.nondom].sort_values("f1")
N["front"] = nd[["n1","n2","n3","sp","f1","op_carbon","emb_carbon","f2","f3","energy"]].round(3).to_dict("records")
N["xai"] = dict(fid=R("xai_fidelity.json"), imp=R("xai_importance.json"),
                simp=R("xai_surrogate_importance.json"))
sc = R("scale4_front.json")
N["scale"] = dict(spare_share_1x=round(100 * reps["Min risk"]["sp"] /
                  (reps["Min risk"]["n1"] + reps["Min risk"]["n2"] + reps["Min risk"]["n3"]), 1),
                  spare_share_4x=sc["spare_share_pct"],
                  risk_min_1x=reps["Min carbon"]["f2"], risk_min_4x=sc["min_carbon"]["f2"])
ci = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                 "data", "processed", "ci_summary.json")))
N["ci"] = {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in ci.items()}
for k, v in N["ci"].items():
    v["cv"] = round(100 * ci[k]["std"] / ci[k]["mean"], 1)
json.dump(N, open(os.path.join(RES, "ms_numbers.json"), "w"), indent=1)

print("OPERATIONAL (mean +- sd over seeds, reduction vs immediate dispatch)")
for g, o in N["op"].items():
    print(" %-5s n=%d imm=%7.2f | raw %6.2f%%+-%.2f | gated %6.2f%%+-%.2f | gates D/T/I %d/%d/%d | MPC24 %6.2f%% | oracle %5.2f%%"
          % (g, o["n_seeds"], o["immediate"], o["raw_red_mean"], o["raw_red_sd"],
             o["gated_red_mean"], o["gated_red_sd"], o["gate_dqn"], o["gate_thr"],
             o["gate_imm"], o["mpc24_red"], o["oracle_red"]))
print("\nFLEET premium %.2f%% cost %.2f%% | emb delta %+.1f op delta %+.1f | nondom %d"
      % (reps["premium_pct"], reps["cost_premium_pct"], reps["emb_delta"], reps["op_delta"], reps["n_nondom"]))
print("IDLE:", [(d["idle"], d["premium"]) for d in N["idle"]])
print("SPARE SHARE 1x %.1f%% -> 4x %.1f%%" % (N["scale"]["spare_share_1x"], N["scale"]["spare_share_4x"]))
