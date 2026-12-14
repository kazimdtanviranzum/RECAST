# -*- coding: utf-8 -*-
"""Regenerate Figure 1 with non overlapping arrow labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 400})
C = plt.get_cmap("tab10").colors

fig, ax = plt.subplots(figsize=(8.2, 5.2)); ax.axis("off")

def box(x, y, w, h, text, fc, fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="k", lw=1.1, alpha=0.92))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2, col="k"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, lw=1.4, color=col))

def hlabel(x, y, text, col):
    ax.text(x, y, text, fontsize=7.0, color=col, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.8))

box(0.02, 0.80, 0.29, 0.16, "PlanetLab traces\n300 VM hourly utilization\n(real measurements)", "#cfe8ff")
box(0.355, 0.80, 0.29, 0.16, "CarbonCast hourly grid\ncarbon intensity\nCISO ERCO DE SE", "#d3f2d3")
box(0.69, 0.80, 0.29, 0.16, "Boavizta LCA and\nSPECpower tables\n(embodied carbon, power)", "#ffe3c2")

box(0.02, 0.42, 0.38, 0.26, "Lower level: operational scheduling\nDQN agent (10 features, 5 actions)\nEDF forced execution guard\nvalidation gated deployment", "#e6d5f5")
box(0.60, 0.42, 0.38, 0.26, "Upper level: fleet composition\nNSGA-II over (n1, n2, n3, spares)\nMonte Carlo disruption scenarios\nconformal calibrated surrogate", "#f5d5d5")

box(0.02, 0.08, 0.38, 0.22, "Explanation layer\npermutation importance\ncounterfactual flip points\ndecision tree distillation", "#fff2b3")
box(0.60, 0.08, 0.38, 0.22, "Pareto set of fleet plans\ntotal carbon vs resilience risk\nvs amortized cost", "#d9f2f2")

# data layers into the two levels
arrow(0.145, 0.80, 0.18, 0.68); arrow(0.47, 0.80, 0.26, 0.68)
arrow(0.53, 0.80, 0.74, 0.68); arrow(0.845, 0.80, 0.82, 0.68)

# level coupling
arrow(0.40, 0.60, 0.60, 0.60, C[3]); hlabel(0.50, 0.635, "policy in the loop", C[3])
arrow(0.60, 0.50, 0.40, 0.50, C[0]); hlabel(0.50, 0.465, "fleet and scarcity signal", C[0])

# downstream
arrow(0.21, 0.42, 0.21, 0.30); arrow(0.79, 0.42, 0.79, 0.30)
arrow(0.40, 0.19, 0.60, 0.19, C[2]); hlabel(0.50, 0.225, "explains both levels", C[2])

ax.set_xlim(0, 1); ax.set_ylim(0.04, 1)
import os
_FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(_FIG, exist_ok=True)
fig.savefig(os.path.join(_FIG, "fig1_framework.png"), bbox_inches="tight", dpi=600)
print("saved")
