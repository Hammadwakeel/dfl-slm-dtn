"""Fig.: the three graphs that bound the SLM Agent's topology choice on 8 physical AI nodes."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 8
pos = [(math.cos(math.pi / 2 - 2 * math.pi * i / N), math.sin(math.pi / 2 - 2 * math.pi * i / N)) for i in range(N)]
graphs = {
    "Directed ring\n(1 model / node / round)": [(i, (i + 1) % N) for i in range(N)],
    "Exponential\n(3 models / node / round)": [(i, (i + k) % N) for i in range(N) for k in (1, 2, 4)],
    "Mesh = complete graph\n(7 models / node / round)": [(i, j) for i in range(N) for j in range(N) if i != j],
}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
for ax, (name, edges) in zip(axes, graphs.items()):
    for i, j in edges:
        (x1, y1), (x2, y2) = pos[i], pos[j]
        ax.annotate("", xy=(x2 * 0.86, y2 * 0.86), xytext=(x1 * 0.86, y1 * 0.86),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#0072B2", alpha=0.55, shrinkA=6, shrinkB=6))
    for i, (x, y) in enumerate(pos):
        ax.add_patch(plt.Circle((x * 0.86, y * 0.86), 0.17, color="#E69F00", zorder=3))
        ax.text(x * 0.86, y * 0.86, f"N{i + 1}", ha="center", va="center", fontsize=6.5, zorder=4)
    ax.set_title(name, fontsize=8)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
fig.savefig("figures/topologies.pdf", bbox_inches="tight")
print("saved figures/topologies.pdf")
