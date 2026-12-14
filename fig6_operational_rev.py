"""Figure 6 of the revised manuscript (600 dpi): operational results on the held out
weeks, read from results/ms_numbers.json."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
N = json.load(open(os.path.join(RES, "ms_numbers.json")))
G = ["CISO", "ERCO", "DE", "SE"]
LBL = ["California", "Texas", "Germany", "Sweden"]
C_THR, C_DQN, C_MPC = "#808080", "#1f5fa8", "#d9730d"
O = [N["op"][g] for g in G]
imm = np.array([o["immediate"] for o in O])

fig, ax = plt.subplots(1, 2, figsize=(7.67, 3.09), gridspec_kw=dict(width_ratios=[1.45, 1]))
x = np.arange(4); w = 0.24
thr = np.array([o["threshold"] for o in O]) / imm * 100
gat = np.array([o["gated_mean"] for o in O]) / imm * 100
gsd = np.array([o["gated_sd"] for o in O]) / imm * 100
mpc = np.array([o["mpc24"] for o in O]) / imm * 100
ax[0].bar(x - w, thr, w, color=C_THR, label="Threshold heuristic")
ax[0].bar(x, gat, w, color=C_DQN, yerr=gsd, capsize=3, label="Gated learned (DQN)")
ax[0].bar(x + w, mpc, w, color=C_MPC, label="MPC, H = 24")
ax[0].axhline(100, color="k", lw=0.9, ls="--", label="Immediate dispatch")
ax[0].plot(x, [100 - o["oracle_red"] for o in O], "kv", ms=6, label="Perfect foresight bound")
ax[0].set_xticks(x); ax[0].set_xticklabels(LBL)
ax[0].set_ylim(86, 104); ax[0].set_ylabel("Weekly carbon (% of immediate)")
ax[0].set_title("(a) Controllers relative to immediate dispatch")
ax[0].grid(axis="y", alpha=0.3)
h, l = ax[0].get_legend_handles_labels()
order = [l.index(s) for s in ("Perfect foresight bound", "Immediate dispatch", "Threshold heuristic",
                              "Gated learned (DQN)", "MPC, H = 24")]
ax[0].legend([h[i] for i in order], [l[i] for i in order], fontsize=7, ncol=3, frameon=False,
             loc="upper center", bbox_to_anchor=(0.5, -0.12))

sh = np.array([[o["dqn_share"], o["mpc24_share"]] for o in O])
b1 = ax[1].bar(x - 0.17, sh[:, 0], 0.34, color=C_DQN, label="Gated learned (DQN)")
b2 = ax[1].bar(x + 0.17, sh[:, 1], 0.34, color=C_MPC, label="MPC, H = 24")
for bars in (b1, b2):
    for b in bars:
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, "%.1f" % b.get_height(),
                   ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(x); ax[1].set_xticklabels(LBL)
ax[1].set_ylim(0, 35); ax[1].set_ylabel("Share of perfect foresight bound (%)")
ax[1].set_title("(b) Share of achievable reduction recovered")
ax[1].grid(axis="y", alpha=0.3)
ax[1].legend(fontsize=7, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_operational.png"), dpi=600, bbox_inches="tight")
print("saved fig6_operational.png at 600 dpi")
