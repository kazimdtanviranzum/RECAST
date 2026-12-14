"""RECAST figure generation. All panels are drawn from the real processed datasets
and the actual experiment outputs in results/."""
import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 400})
C = plt.get_cmap("tab10").colors

def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", dpi=400)
    plt.close(fig)
    print("saved", name)

# ---------------- Figure 1: framework architecture ----------------
fig, ax = plt.subplots(figsize=(8.2, 5.2)); ax.axis("off")
def box(x, y, w, h, text, fc, fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="k", lw=1.1, alpha=0.92))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
def arrow(x1, y1, x2, y2, text="", col="k"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.5, color=col))
    if text:
        ax.text((x1 + x2) / 2 + 0.012, (y1 + y2) / 2, text, fontsize=7.4, color=col, ha="left")
box(0.02, 0.80, 0.29, 0.16, "PlanetLab traces\n300 VM hourly utilization\n(real measurements)", "#cfe8ff")
box(0.355, 0.80, 0.29, 0.16, "CarbonCast hourly grid\ncarbon intensity\nCISO ERCO DE SE", "#d3f2d3")
box(0.69, 0.80, 0.29, 0.16, "Boavizta LCA and\nSPECpower tables\n(embodied carbon, power)", "#ffe3c2")
box(0.06, 0.44, 0.40, 0.24, "Lower level: operational scheduling\nDQN agent (10 features, 5 actions)\nEDF forced execution guard\nvalidation gated deployment", "#e6d5f5")
box(0.54, 0.44, 0.42, 0.24, "Upper level: fleet composition\nNSGA-II over (n1, n2, n3, spares)\nMonte Carlo disruption scenarios\nconformal calibrated surrogate", "#f5d5d5")
box(0.06, 0.10, 0.40, 0.20, "Explanation layer\npermutation importance\ncounterfactual flip points\ndecision tree distillation", "#fff2b3")
box(0.54, 0.10, 0.42, 0.20, "Pareto set of fleet plans\ntotal carbon vs resilience risk\nvs amortized cost", "#d9f2f2")
arrow(0.165, 0.80, 0.22, 0.68); arrow(0.50, 0.80, 0.30, 0.68)
arrow(0.50, 0.80, 0.70, 0.68); arrow(0.835, 0.80, 0.78, 0.68)
arrow(0.46, 0.56, 0.54, 0.56, "policy in the loop", C[3])
arrow(0.54, 0.50, 0.46, 0.50, "fleet and scarcity signal", C[0])
arrow(0.26, 0.44, 0.26, 0.30); arrow(0.75, 0.44, 0.75, 0.30)
arrow(0.46, 0.20, 0.54, 0.20, "explains both levels", C[2])
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
save(fig, "fig1_framework.png")

# ---------------- Figure 2: carbon intensity ----------------
regions = ["CISO", "ERCO", "DE", "SE"]
ci = {r: pd.read_csv(os.path.join(PROC, f"ci_{r}_2021Q3.csv")) for r in regions}
fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), gridspec_kw=dict(height_ratios=[2, 1.2]))
for i, r in enumerate(regions):
    d = ci[r].iloc[9 * 168:11 * 168]
    axes[0].plot(np.arange(len(d)) / 24.0, d.carbon_intensity, lw=1.1, color=C[i], label=r)
axes[0].set_xlabel("Day (evaluation weeks 10 and 11)"); axes[0].set_ylabel("Lifecycle carbon intensity (gCO$_2$e/kWh)")
axes[0].legend(ncol=4, fontsize=8); axes[0].set_title("(a) Hourly grid carbon intensity, CarbonCast dataset", fontsize=9)
bp = axes[1].boxplot([ci[r].carbon_intensity for r in regions], tick_labels=regions,
                     patch_artist=True, showfliers=False)
for p, i in zip(bp["boxes"], range(4)): p.set_facecolor(C[i]); p.set_alpha(0.6)
axes[1].set_ylabel("gCO$_2$e/kWh"); axes[1].set_title("(b) Distribution, July to September 2021", fontsize=9)
fig.tight_layout(); save(fig, "fig2_carbon_intensity.png")

# ---------------- Figure 3: workload ----------------
U = np.load(os.path.join(PROC, "interactive_util_14d.npy"))
fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), gridspec_kw=dict(height_ratios=[1.6, 1]))
im = axes[0].imshow(U[:60, :168] * 100, aspect="auto", cmap="viridis", interpolation="nearest")
axes[0].set_ylabel("VM index (first 60)"); axes[0].set_xlabel("Hour of week")
axes[0].set_title("(a) PlanetLab CPU utilization heatmap (percent of one core)", fontsize=9)
plt.colorbar(im, ax=axes[0], pad=0.01, label="CPU (%)")
tot = U.sum(0) * 4.0
axes[1].plot(np.arange(336) / 24.0, tot, color=C[0], lw=1.3)
axes[1].axhline(tot.mean(), color=C[3], ls="--", lw=1, label=f"mean {tot.mean():.0f} cores")
axes[1].set_xlabel("Day"); axes[1].set_ylabel("Interactive demand (cores)")
axes[1].set_title("(b) Aggregate interactive core demand, 300 VMs at 4 cores each", fontsize=9)
axes[1].legend(fontsize=8)
fig.tight_layout(); save(fig, "fig3_workload.png")

# ---------------- Figure 4: power and carbon models ----------------
spec = json.load(open(os.path.join(PROC, "specpower_tables.json")))
lca = pd.read_csv(os.path.join(PROC, "server_lca.csv"))
shape = np.array(spec["IBM_x3550M3_X5670"]) / spec["IBM_x3550M3_X5670"][-1]
u = np.linspace(0, 1, 11)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
for i, (k, v) in enumerate(spec.items()):
    axes[0].plot(u * 100, v, "o-", ms=4, color=C[i], label=k.replace("_", " "))
axes[0].set_xlabel("Utilization (%)"); axes[0].set_ylabel("Measured power (W)")
axes[0].set_title("(a) SPECpower ssj2008 measurements", fontsize=9); axes[0].legend(fontsize=6.6)
gen_info = {"G1 (R240)": ("PowerEdge R240", C[0]), "G2 (R640)": ("PowerEdge R640", C[1]),
            "G3 (R740)": ("PowerEdge R740", C[2])}
s30 = np.interp(0.30, u, shape)
for gname, (model, col) in gen_info.items():
    row = lca[lca.name == model].iloc[0]
    avg_w = row.yearly_tec * 1000 / 8760
    pmax = avg_w / s30
    axes[1].plot(u * 100, pmax * shape, "-", color=col, lw=1.6, label=gname)
axes[1].set_xlabel("Utilization (%)"); axes[1].set_ylabel("Derived power (W)")
axes[1].set_title("(b) Generation power curves (TEC calibrated)", fontsize=9); axes[1].legend(fontsize=7)
cores = {"G1 (R240)": 8, "G2 (R640)": 32, "G3 (R740)": 40}
names = list(gen_info)
emb = [float(lca[lca.name == gen_info[g][0]].iloc[0].embodied_kg) for g in names]
eff = [cores[g] / (float(lca[lca.name == gen_info[g][0]].iloc[0].yearly_tec) * 1000 / 8760 / s30) for g in names]
ax2 = axes[2]; ax3 = ax2.twinx()
b1 = ax2.bar(np.arange(3) - 0.18, emb, 0.34, color=C[4], label="Embodied kgCO$_2$e")
b2 = ax3.bar(np.arange(3) + 0.18, eff, 0.34, color=C[5], label="Cores per peak W")
ax2.set_xticks(range(3)); ax2.set_xticklabels(names, fontsize=7.5)
ax2.set_ylabel("Embodied carbon (kgCO$_2$e)"); ax3.set_ylabel("Cores per peak watt"); ax3.grid(False)
ax2.set_title("(c) Embodied carbon and efficiency", fontsize=9)
ax2.legend(handles=[b1, b2], fontsize=7, loc="upper left")
fig.tight_layout(); save(fig, "fig4_power_models.png")

# ---------------- Figure 5: training curves ----------------
curves = json.load(open(os.path.join(RES, "training_curves.json")))
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, r in enumerate(regions):
    h = np.array(curves[r]); k = 15
    roll = np.convolve(h, np.ones(k) / k, mode="valid")
    ax.plot(np.arange(len(roll)) + k, roll, color=C[i], lw=1.5, label=r)
ax.set_xlabel("Training episode"); ax.set_ylabel("Episode return (rolling mean of 15)")
ax.set_title("DQN training convergence per region (selected seed)", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout(); save(fig, "fig5_training.png")

# Figures 6 to 10 of the revised manuscript are produced by fig6_operational_rev.py and
# figures_rev.py from the revised results; the first version panels below read files of the
# first version (pareto_true.csv) and are kept for reference only.
import sys
if not os.path.exists(os.path.join(RES, "pareto_true.csv")):
    print("Figures 1 to 5 written; Figures 6 to 10 come from figures_rev.py and fig6_operational_rev.py")
    sys.exit(0)
# ---------------- Figure 6: operational results ----------------
low = json.load(open(os.path.join(RES, "lower_level_results.json")))
orc = json.load(open(os.path.join(RES, "oracle_bounds.json")))
pols = ["Immediate", "CI_Threshold", "RECAST_DQN", "RECAST_Gated"]
labels = ["Immediate", "CI threshold", "RECAST DQN", "RECAST gated"]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
w = 0.18
for j, p in enumerate(pols):
    vals = [low[r][p]["carbon"] for r in regions]
    axes[0].bar(np.arange(4) + (j - 1.5) * w, vals, w, color=C[j], label=labels[j])
axes[0].plot(np.arange(4), [orc[r]["oracle_total_kg"] for r in regions], "kv", ms=7,
             label="Offline oracle bound", zorder=5)
axes[0].set_xticks(range(4)); axes[0].set_xticklabels(regions)
axes[0].set_ylabel("Weekly operational carbon (kgCO$_2$e)")
axes[0].set_title("(a) Policy comparison on held out weeks", fontsize=9)
axes[0].legend(fontsize=7)
# panel b: shifting behavior in CISO
import sys; sys.path.insert(0, HERE)
from simulation import load_region, ClusterEnv, MLP, policy_of
models = pickle.load(open(os.path.join(RES, "dqn_models.pkl"), "rb"))
q = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], np.random.default_rng(0))
q.W = [np.array(x) for x in models["CISO"]["W"]]; q.b = [np.array(x) for x in models["CISO"]["b"]]
pol = policy_of(q)
cci = load_region("CISO")
env = ClusterEnv(cci, week_start=9 * 168, seed=500); s = env.reset()
served, civ = [], []
for t in range(168):
    pre = env.stats["served_batch"]
    s, _, d = env.step(pol(s))
    served.append(env.stats["served_batch"] - pre); civ.append(env.ci[t])
ax1 = axes[1]; ax2 = ax1.twinx()
ax1.fill_between(np.arange(168) / 24, served, color=C[2], alpha=0.5, label="Batch served (core h)")
ax2.plot(np.arange(168) / 24, civ, color=C[3], lw=1.4, label="Carbon intensity")
ax1.set_xlabel("Day (evaluation week 10, CISO)"); ax1.set_ylabel("Batch core hours served")
ax2.set_ylabel("gCO$_2$e/kWh"); ax2.grid(False)
ax1.set_title("(b) Learned temporal shifting toward low carbon hours", fontsize=9)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
fig.tight_layout(); save(fig, "fig6_operational.png")

# ---------------- Figure 7: Pareto front and decomposition ----------------
pt = pd.read_csv(os.path.join(RES, "pareto_true.csv"))
nd = pt[pt.nondom].sort_values("f1").reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
sc = axes[0].scatter(nd.f1, nd.f2, c=nd.f3, cmap="plasma", s=60, ec="k", lw=0.6, zorder=3)
plt.colorbar(sc, ax=axes[0], label="Amortized cost (USD/week)")
picks = {"Min carbon": nd.iloc[0],
         "Balanced": nd.iloc[(np.argmin((nd.f1 / nd.f1.max()) ** 2 + (nd.f2 / max(nd.f2.max(), 1)) ** 2))],
         "Zero risk": nd[nd.f2 == 0].sort_values("f1").iloc[0]}
for (lbl, row), dx in zip(picks.items(), [(8, 10), (8, -14), (-62, 12)]):
    axes[0].annotate(f"{lbl}\n({int(row.n1)},{int(row.n2)},{int(row.n3)},{int(row.sp)})",
                     (row.f1, row.f2), textcoords="offset points", xytext=dx, fontsize=7.5,
                     arrowprops=dict(arrowstyle="->", lw=0.8))
axes[0].set_xlabel("f$_1$ total weekly carbon (kgCO$_2$e)")
axes[0].set_ylabel("f$_2$ resilience risk (core hours)")
axes[0].set_title("(a) True re evaluated Pareto set", fontsize=9)
names = list(picks)
ops = [picks[k].op_carbon for k in names]; embs = [picks[k].emb_carbon for k in names]
axes[1].bar(names, ops, 0.5, color=C[0], label="Operational")
axes[1].bar(names, embs, 0.5, bottom=ops, color=C[1], label="Embodied (amortized)")
for i, k in enumerate(names):
    axes[1].text(i, ops[i] + embs[i] + 2, f"{ops[i] + embs[i]:.0f}", ha="center", fontsize=8)
axes[1].set_ylabel("Weekly carbon (kgCO$_2$e)"); axes[1].legend(fontsize=8)
axes[1].set_title("(b) Carbon decomposition of representative fleets", fontsize=9)
fig.tight_layout(); save(fig, "fig7_pareto.png")
json.dump({k: {c: (float(v[c]) if not isinstance(v[c], str) else v[c]) for c in
               ["n1", "n2", "n3", "sp", "f1", "f2", "f3", "op_carbon", "emb_carbon",
                "unserved_op", "energy"]} for k, v in picks.items()},
          open(os.path.join(RES, "representative_fleets.json"), "w"), indent=1)

# ---------------- Figure 8: surrogate validation ----------------
sur = pickle.load(open(os.path.join(RES, "surrogate.pkl"), "rb"))
met = json.load(open(os.path.join(RES, "surrogate_metrics.json")))
df = pd.concat([pd.read_csv(os.path.join(RES, f"upper_samples_{t}.csv")) for t in ("a", "b")], ignore_index=True)
X = df[["n1", "n2", "n3", "sp"]].to_numpy(float)
rng = np.random.default_rng(3); idx = rng.permutation(len(df)); te = idx[115:]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
titles = ["f$_1$ carbon (kg)", "f$_2$ risk (core h)", "f$_3$ cost (USD)"]
for k, f in enumerate(("f1", "f2", "f3")):
    y = df[f].to_numpy(float)[te]
    P = np.stack([g.predict(X[te]) for g in sur[f]]); mu, sd = P.mean(0), P.std(0)
    lam = met["metrics"][f]["conformal_lambda"]
    axes[k].errorbar(y, mu, yerr=1.96 * lam * sd, fmt="o", ms=4, color=C[k],
                     ecolor="gray", elinewidth=0.9, capsize=2)
    lim = [min(y.min(), mu.min()), max(y.max(), mu.max())]
    axes[k].plot(lim, lim, "k--", lw=1)
    axes[k].set_xlabel("True value"); axes[k].set_ylabel("Surrogate prediction")
    axes[k].set_title(f"{titles[k]}  R$^2$={met['metrics'][f]['r2']:.2f}, cov={met['metrics'][f]['coverage95_cal']:.0%}",
                      fontsize=8.6)
fig.tight_layout(); save(fig, "fig8_surrogate.png")

# ---------------- Figure 9: explainability ----------------
imp = json.load(open(os.path.join(RES, "xai_importance.json")))
cf = pd.read_csv(os.path.join(RES, "xai_counterfactuals.csv"))
simp = json.load(open(os.path.join(RES, "xai_surrogate_importance.json")))
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
ks = sorted(imp, key=imp.get)
axes[0].barh(ks, [imp[k] for k in ks], color=C[0])
axes[0].set_xlabel("Action agreement drop"); axes[0].set_title("(a) DQN permutation importance", fontsize=9)
axes[1].hist(cf.flip_pctl, bins=14, color=C[2], ec="k", alpha=0.85)
axes[1].axvline(cf.flip_pctl.median(), color=C[3], ls="--", lw=1.4,
                label=f"median {cf.flip_pctl.median():.2f}")
axes[1].set_xlabel("Counterfactual flip percentile of carbon intensity")
axes[1].set_ylabel("Deferral decisions"); axes[1].legend(fontsize=8)
axes[1].set_title("(b) Counterfactual flip points", fontsize=9)
vars_ = ["n1", "n2", "n3", "spares"]; x = np.arange(4); w = 0.25
for j, f in enumerate(("f1", "f2", "f3")):
    axes[2].bar(x + (j - 1) * w, [simp[f][v] for v in vars_], w, color=C[j + 4],
                label=["f1 carbon", "f2 risk", "f3 cost"][j])
axes[2].set_xticks(x); axes[2].set_xticklabels(["R240", "R640", "R740", "spares"])
axes[2].set_ylabel("Normalized permutation effect"); axes[2].legend(fontsize=7.5)
axes[2].set_title("(c) Fleet surrogate importance", fontsize=9)
fig.tight_layout(); save(fig, "fig9_xai.png")
print("figures 1 to 9 done")
