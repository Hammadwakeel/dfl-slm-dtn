"""Figures for the LaTeX paper. Numbers are the committed results (docs/evidence, interleaved-2026-12 and adapt-2026-12)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GRAY, ORANGE = "#0072B2", "#9E9E9E", "#E69F00"

M = ["SLM Agent", "Complete", "MAESTRO LLM", "Hyperband", "Rand. search", "TPE", "Ring", "MAESTRO rules", "FedProx"]
acc = [90.83, 89.57, 89.14, 87.04, 83.74, 83.96, 83.02, 82.71, 81.30]
sd = [0.34, 0.17, 0.21, 1.63, 1.42, 2.04, 0.80, 0.93, 0.26]
gb = [0.145, 0.221, 0.222, 0.129, 0.081, 0.087, 0.070, 0.063, 0.040]
mins = [17.7, 22.6, 27.6, 28.8, 21.6, 22.9, 23.1, 21.9, 32.3]

# Fig: accuracy alpha=0.5
fig, ax = plt.subplots(figsize=(3.45, 2.1))
ax.bar(range(9), acc, yerr=sd, capsize=2, color=[BLUE] + [GRAY] * 8, width=0.7, error_kw={"lw": 0.7})
for i, v in enumerate(acc):
    ax.text(i, v + sd[i] + 0.3, f"{v:.1f}", ha="center", fontsize=6)
ax.set_xticks(range(9)); ax.set_xticklabels(M, rotation=40, ha="right", fontsize=6.5)
ax.set_ylim(75, 93); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", lw=0.3, alpha=0.5)
fig.savefig(OUT / "accuracy_a05.pdf", bbox_inches="tight")

# Fig: accuracy vs data (two panels: data, wall-clock)
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
for ax, x, lab in ((axs[0], gb, "Data sent per run (GB)"), (axs[1], mins, "Wall-clock per run (min)")):
    ax.scatter(x[1:], acc[1:], s=14, color=GRAY, zorder=2)
    ax.scatter(x[:1], acc[:1], s=30, color=BLUE, marker="*", zorder=3)
    ax.set_xlabel(lab); ax.grid(lw=0.3, alpha=0.5)
    ax.annotate("SLM Agent", (x[0], acc[0]), fontsize=5.5, xytext=(3, 3), textcoords="offset points")
    ax.annotate("Complete, MAESTRO LLM", (x[1], acc[1]), fontsize=5.5, xytext=(-8, -9), textcoords="offset points", ha="right" if lab.startswith("Data") else "left")
axs[0].set_ylabel("Test accuracy (%)")
fig.tight_layout(); fig.savefig(OUT / "cost_a05.pdf", bbox_inches="tight"); fig.savefig(OUT.parent / "_check_cost.png", dpi=200, bbox_inches="tight")

# Fig: component ablation
comp = ["Mesh → ring", "Large → small model", "int8 → float32", "Tuned → base lr/batch"]
loss = [5.60, 2.34, -0.11, -0.22]; lo = [3.96, 1.29, -0.28, -0.49]; hi = [7.03, 3.38, 0.05, 0.03]
fig, ax = plt.subplots(figsize=(3.45, 1.5))
y = range(4)
ax.barh(y, loss, xerr=[[l - a for l, a in zip(loss, lo)], [b - l for l, b in zip(loss, hi)]], color=[BLUE, BLUE, GRAY, GRAY],
        height=0.55, capsize=2, error_kw={"lw": 0.7})
ax.axvline(0, color="k", lw=0.5); ax.set_yticks(list(y)); ax.set_yticklabels(comp); ax.invert_yaxis()
ax.set_xlabel("Test accuracy lost when removed (points, 95% CI)"); ax.grid(axis="x", lw=0.3, alpha=0.5)
fig.savefig(OUT / "ablation.pdf", bbox_inches="tight")
print("ok")
