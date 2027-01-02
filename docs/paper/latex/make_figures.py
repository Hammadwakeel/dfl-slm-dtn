"""Result figures for the LaTeX paper, in the style and wording of the presentation.

Numbers are the committed results (docs/evidence, interleaved-2026-12 and adapt-2026-12)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.unicode_minus": True, "hatch.linewidth": 0.7, "pdf.fonttype": 42})
NAVY, BLUE, GRAY = "#1F4E79", "#3E7CC4", "#A6A6A6"

M = ["SLM Agent\n(proposed)", "Complete\ngraph", "FL-MAESTRO\nLLM agents", "Hyperband", "Random\nsearch", "TPE", "Ring",
     "FL-MAESTRO\nrules", "FedProx"]
acc = [90.83, 89.57, 89.14, 87.04, 83.74, 83.96, 83.02, 82.71, 81.30]
sd = [0.34, 0.17, 0.21, 1.63, 1.42, 2.04, 0.80, 0.93, 0.26]
gb = [0.145, 0.221, 0.222, 0.129, 0.081, 0.087, 0.070, 0.063, 0.040]
mins = [17.7, 22.6, 27.6, 28.8, 21.6, 22.9, 23.1, 21.9, 32.3]


def bars(ax, values, title, ylabel, ylim, fmt, err=None, labels=True):
    b = ax.bar(range(9), values, yerr=err, capsize=2, color=[NAVY] + [BLUE] * 8, width=0.62, error_kw={"lw": 0.7})
    b[0].set_hatch("///"); b[0].set_edgecolor("white")
    gap = (ylim[1] - ylim[0]) * 0.015
    for i, v in enumerate(values):
        ax.text(i, v + (err[i] if err else 0) + gap, format(v, fmt), ha="center", fontsize=6.5)
    ax.set_xticks(range(9)); ax.set_xticklabels(M if labels else [], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5, linespacing=0.9)
    ax.set_ylim(*ylim); ax.set_title(title, fontsize=8); ax.set_ylabel(ylabel); ax.grid(axis="y", lw=0.4, color="#D9D9D9")


# Accuracy at alpha=0.5
fig, ax = plt.subplots(figsize=(3.45, 2.3))
bars(ax, acc, "Mean test accuracy over MNIST, Fashion-MNIST, FEMNIST (α = 0.5)", "Test accuracy (%)", (75, 93), ".2f", sd)
fig.savefig(OUT / "accuracy_a05.pdf", bbox_inches="tight")

# Communication cost and wall-clock time
fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.5))
bars(axs[0], gb, "Total data sent per run (α = 0.5, mean of 9 runs)", "Data sent per run (GB)", (0, 0.25), ".3f", labels=False)
bars(axs[1], mins, "Wall-clock time per run (α = 0.5, mean of 9 runs)", "Wall-clock per run (min)", (0, 36), ".1f")
fig.tight_layout(h_pad=0.8); fig.savefig(OUT / "cost_a05.pdf", bbox_inches="tight")

# Component ablation
comp = ["Large model\n(vs. small)", "Mesh topology\n(vs. ring)", "int8 exchange\n(vs. float32)", "Learning rate\nand batch"]
loss = [2.34, 5.60, -0.11, -0.22]; lo = [1.29, 3.96, -0.28, -0.49]; hi = [3.38, 7.03, 0.05, 0.03]
fig, ax = plt.subplots(figsize=(3.45, 2.1))
ax.axhspan(-0.22, 0.22, color="#F4B183", alpha=0.4, lw=0, label="run-to-run noise (±0.22)")
ax.bar(range(4), loss, yerr=[[v - a for v, a in zip(loss, lo)], [b - v for v, b in zip(loss, hi)]], color=[NAVY, NAVY, GRAY, GRAY],
       width=0.55, capsize=3, error_kw={"lw": 0.9})
for i, v in enumerate(loss):
    ax.text(i, hi[i] + 0.12 if v > 0 else lo[i] - 0.12, f"{v:+.2f}".replace("-", "−"), ha="center", va="bottom" if v > 0 else "top", fontsize=7)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(comp, fontsize=7); ax.set_ylim(-1.3, 8)
ax.set_title("Component ablation (α = 0.5, 9 cells, 95% CI)", fontsize=8); ax.set_ylabel("Accuracy lost when removed (pts)")
ax.grid(axis="y", lw=0.4, color="#D9D9D9"); ax.legend(frameon=False, fontsize=6.5, loc="upper right")
fig.savefig(OUT / "ablation.pdf", bbox_inches="tight")
print("ok")
