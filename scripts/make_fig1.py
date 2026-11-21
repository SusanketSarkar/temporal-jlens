"""Figure 1 — experimental architecture diagram.

Shows the pipeline: source residual activation -> lag-specific Jacobians
K_{ell,tau} -> (horizon / frequency) aggregation -> J-lens matrix -> SVD ->
right-singular directions -> lens readout. Saved as a PNG.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("/data/susanket/text/jlens/results/figures/fig1_architecture.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

C = {
    "src":   "#d6e8f5", "src_e": "#2b6cb0",
    "lag":   "#fde9d9", "lag_e": "#c05621",
    "agg":   "#e6f4ea", "agg_e": "#2f855a",
    "lens":  "#e8e6f7", "lens_e": "#5a4fcf",
    "svd":   "#fff5d7", "svd_e": "#b7791f",
    "out":   "#fde2e2", "out_e": "#c53030",
}


def box(ax, x, y, w, h, text, face, edge, fs=8.5, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=face, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2 + (0.06 if sub else 0), text, ha="center",
            va="center", fontsize=fs, color="#1a202c", weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.10, sub, ha="center", va="center",
                fontsize=fs - 1.5, color="#4a5568")


def arrow(ax, x1, y1, x2, y2, label="", color="#4a5568", curve=0.0):
    ar = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                         color=color, lw=1.3,
                         connectionstyle=f"arc3,rad={curve}")
    ax.add_patch(ar)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.10, label, ha="center",
                fontsize=7.5, color=color, style="italic")


fig, ax = plt.subplots(figsize=(13, 7.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis("off")

# Row 1: source activation
box(ax, 0.4, 5.4, 2.4, 1.2, "source activation", C["src"], C["src_e"],
    sub="h_{\\ell,t}  (residual stream)")

# Row 2: lag-specific Jacobians
box(ax, 0.4, 3.0, 2.4, 1.5, "lag Jacobians", C["lag"], C["lag_e"],
    sub="K_{\\ell,\\tau} = \\partial h_{L,t+\\tau}/\\partial h_{\\ell,t}")

# Row 3: two aggregation paths
box(ax, 3.9, 4.15, 3.0, 1.05, "horizon aggregation", C["agg"], C["agg_e"],
    sub="J_{\\ell,H} = (1/H) \\sum_{\\tau<H} w_\\tau \\, K_{\\ell,\\tau}")
box(ax, 3.9, 2.05, 3.0, 1.05, "frequency aggregation", C["agg"], C["agg_e"],
    sub="J_{\\ell,H}(\\omega) = \\sum_\\tau w_\\tau e^{-i\\omega\\tau} K_{\\ell,\\tau}")

# Row 4: SVD
box(ax, 7.6, 3.0, 2.2, 1.5, "complex / real SVD", C["svd"], C["svd_e"],
    sub="J = U \\Sigma V^*")

# Row 5: right singular directions + readout
box(ax, 10.4, 4.15, 2.2, 1.05, "right directions", C["lens"], C["lens_e"],
    sub="V = [v_1, ... , v_d]")
box(ax, 10.4, 2.05, 2.2, 1.05, "lens readout", C["out"], C["out_e"],
    sub="W_U @ (J v)  vs logit lens")

# Arrows
arrow(ax, 2.8, 5.9, 2.8, 4.5, "differentiate", C["lag_e"])
arrow(ax, 2.8, 3.75, 3.9, 4.65, "H sweep", C["agg_e"])
arrow(ax, 2.8, 3.75, 3.9, 2.6, "\\omega sweep", C["agg_e"])
arrow(ax, 6.9, 4.65, 7.6, 4.0)
arrow(ax, 6.9, 2.6, 7.6, 3.5)
arrow(ax, 9.8, 4.0, 10.4, 4.65)
arrow(ax, 9.8, 3.5, 10.4, 2.6)
arrow(ax, 11.5, 4.15, 11.5, 3.1, "transport", C["out_e"])

# Bottom note
ax.text(6.5, 0.95,
        "All Jacobians: E_{x,t}[...] over prompts & source positions, FP32, causal (t' < t => 0).\n"
        "v_i = input directions read by downstream computation; u_i = output directions; sigma_i = transport strength.",
        ha="center", fontsize=8, color="#4a5568")
ax.text(6.5, 6.95, "Figure 1 — Temporal J-lens pipeline: lag Jacobians -> horizon/frequency aggregation -> SVD -> readout",
        ha="center", fontsize=11, weight="bold", color="#1a202c")

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved ->", OUT)
