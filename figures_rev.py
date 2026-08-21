"""Regenerate the figures whose underlying results changed in revision."""
import os, json, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 400,
                     "axes.spines.top": False, "axes.spines.right": False})
HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
N = json.load(open(os.path.join(RES, "ms_numbers.json")))
G = ["CISO", "ERCO", "DE", "SE"]
LBL = {"CISO": "California", "ERCO": "Texas", "DE": "Germany", "SE": "Sweden"}
NAMES = ["Min carbon", "Balanced", "Min risk"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", dpi=400)
    plt.close(fig)
    print("saved", name)


# ---- Figure 6: operational comparison including MPC and seed variability
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
x = np.arange(len(G))
w = 0.24
imm = np.array([N["op"][g]["immediate"] for g in G], float)
series = [("threshold", "Threshold heuristic"), ("gated_mean", "Gated learned"),
          ("mpc24", "MPC (H=24)")]
for i, (key, lab) in enumerate(series):
    v = np.array([N["op"][g][key] for g in G], float) / imm * 100
    err = np.array([N["op"][g]["gated_sd"] / N["op"][g]["immediate"] * 100
                    if key == "gated_mean" else 0.0 for g in G])
    ax[0].bar(x + (i - 1) * w, v, w, yerr=err, capsize=2, label=lab)
ax[0].axhline(100, color="k", lw=0.8, ls="--", label="Immediate dispatch")
ax[0].plot(x, [100 - N["op"][g]["oracle_red"] for g in G], "kv", ms=4, label="Oracle bound")
ax[0].set_xticks(x)
ax[0].set_xticklabels([LBL[g] for g in G])
ax[0].set_ylabel("Weekly carbon (% of immediate)")
ax[0].set_ylim(86, 104)
ax[0].legend(fontsize=6, ncol=2)
ax[0].set_title("(a) Policy comparison across grids", fontsize=8)

sh = np.array([[N["op"][g]["dqn_share"], N["op"][g]["mpc24_share"]] for g in G], float)
ax[1].bar(x - 0.17, sh[:, 0], 0.34, label="Gated learned")
ax[1].bar(x + 0.17, sh[:, 1], 0.34, label="MPC (H=24)")
ax[1].set_xticks(x)
ax[1].set_xticklabels([LBL[g] for g in G])
ax[1].set_ylabel("Share of oracle bound (%)")
ax[1].legend(fontsize=6)
ax[1].set_title("(b) Fraction of achievable gain recovered", fontsize=8)
fig.tight_layout()
save(fig, "fig6_operational.png")

# ---- Figure 7: Pareto front, carbon decomposition, power gating sensitivity
fr = pd.DataFrame(N["front"])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
s = ax[0].scatter(fr.f1, fr.f2, c=fr.f3, s=22, cmap="viridis")
plt.colorbar(s, ax=ax[0], label="Cost (USD/week)")
ax[0].set_xlabel("Total carbon (kgCO2e/week)")
ax[0].set_ylabel("Resilience risk (core h/week)")
ax[0].set_yscale("symlog", linthresh=1)
ax[0].set_title("(a) Re-evaluated Pareto set", fontsize=8)

R = N["fleet"]
op = [R[n]["op_carbon"] for n in NAMES]
em = [R[n]["emb_carbon"] for n in NAMES]
ax[1].bar(NAMES, op, label="Operational")
ax[1].bar(NAMES, em, bottom=op, label="Embodied")
ax[1].set_ylabel("Carbon (kgCO2e/week)")
ax[1].legend(fontsize=6)
ax[1].tick_params(axis="x", labelsize=6)
ax[1].set_title("(b) Where the premium is paid", fontsize=8)

idl = N["idle"]
f = [d["idle"] for d in idl]
ax[2].plot(f, [d["premium"] for d in idl], "o-", label="Total premium")
ax[2].plot(f, [100 * (d["op_hi"] / d["op_lo"] - 1) for d in idl], "s--", label="Operational term")
ax[2].axhline(0, color="k", lw=0.7)
ax[2].set_xlabel("Idle power fraction")
ax[2].set_ylabel("Change (%)")
ax[2].legend(fontsize=6)
ax[2].set_title("(c) Sensitivity to power gating", fontsize=8)
fig.tight_layout()
save(fig, "fig7_pareto.png")

# ---- Figure 8: interval coverage measured on a disjoint test block
m = N["surro"]["metrics"]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
for a, k, t in zip(ax, ("f1", "f2", "f3"), ("Carbon f1", "Risk f2", "Cost f3")):
    a.bar(["Raw", "Calibrated"],
          [100 * m[k]["coverage95_raw"], 100 * m[k]["coverage95_cal"]], color=["0.7", "0.3"])
    a.axhline(95, color="k", ls="--", lw=0.8)
    a.set_ylim(0, 108)
    a.set_ylabel("Coverage (%)")
    a.set_title("%s (R2=%.2f, lambda=%.2f)" % (t, m[k]["r2"], m[k]["conformal_lambda"]),
                fontsize=7)
fig.tight_layout()
save(fig, "fig8_surrogate.png")

# ---- Figure 9: disruption sensitivity, now monotone
S = N["sens"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
ps = list(S["probability"].keys())
for n in NAMES:
    ax[0].plot([float(p.split("=")[1]) for p in ps], [S["probability"][p][n] for p in ps],
               "o-", label=n)
ax[0].set_xlabel("Disruption probability")
ax[0].set_ylabel("Risk (core h/week)")
ax[0].set_yscale("symlog", linthresh=1)
ax[0].legend(fontsize=6)
ax[0].set_title("(a) Sensitivity to disruption probability", fontsize=8)

ls = list(S["lead"].keys())
xx = np.arange(len(ls))
for i, n in enumerate(NAMES):
    ax[1].bar(xx + (i - 1) * 0.27, [S["lead"][l][n] for l in ls], 0.27, label=n)
ax[1].set_xticks(xx)
ax[1].set_xticklabels([l + " wk" for l in ls])
ax[1].set_yscale("symlog", linthresh=1)
ax[1].set_ylabel("Risk (core h/week)")
ax[1].legend(fontsize=6)
ax[1].set_title("(b) Sensitivity to replacement lead time", fontsize=8)
fig.tight_layout()
save(fig, "fig9_sensitivity.png")

# ---- Figure 10: explanation layer, renamed so file order matches manuscript order
src = os.path.join(FIG, "fig9_xai.png")
if os.path.exists(src):
    shutil.copy(src, os.path.join(FIG, "fig10_xai.png"))
    os.remove(src)
old = os.path.join(FIG, "fig10_sensitivity.png")
if os.path.exists(old):
    os.remove(old)
print("figure numbering aligned with manuscript order")
