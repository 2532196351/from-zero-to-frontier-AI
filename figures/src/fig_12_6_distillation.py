"""Fig 12.6 — Diffusion 蒸馏：1000 步 → 50 步 → 4 步 → 1 步."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                          gridspec_kw={"width_ratios": [1.3, 1]})

# Panel (a): Distillation cascade
ax = axes[0]

stages = [
    dict(name="DDPM\n(原始)", steps=1000, time=30.0, fid=2.5,
         color=PALETTE["WAVE2"], y=4.5),
    dict(name="DDIM\n(ODE 求解)", steps=50, time=1.5, fid=2.8,
         color=PALETTE["PRIMARY"], y=4.5),
    dict(name="Progressive\nDistillation", steps=8, time=0.24, fid=3.2,
         color=PALETTE["WAVE3"], y=4.5),
    dict(name="Consistency\nModel", steps=4, time=0.12, fid=3.5,
         color=PALETTE["ACCENT"], y=4.5),
    dict(name="Single-step\n(SDXL Turbo, LCM)", steps=1, time=0.03, fid=4.2,
         color=PALETTE["SUCCESS"], y=4.5),
]

x_pos = np.linspace(0.5, 9.5, len(stages))
W = 1.4
for x, s in zip(x_pos, stages):
    bb = FancyBboxPatch((x - W/2, s["y"] - 0.7), W, 1.4,
                        boxstyle="round,pad=0.03,rounding_size=0.1",
                        facecolor=s["color"], alpha=0.92,
                        edgecolor=PALETTE["INK"], linewidth=0.6)
    ax.add_patch(bb)
    ax.text(x, s["y"] + 0.4, s["name"], ha="center", va="center",
            fontsize=9, fontweight="bold", color="white")
    ax.text(x, s["y"] - 0.2, f"{s['steps']} 步",
            ha="center", va="center", fontsize=9.5,
            color="white", fontweight="bold")
    # below: time and FID
    ax.text(x, 3.5, f"{s['time']}s", ha="center", va="center",
            fontsize=10, fontweight="bold", color=PALETTE["INK"])
    ax.text(x, 3.15, f"FID {s['fid']}", ha="center", va="center",
            fontsize=8.5, color=PALETTE["MUTED"], style="italic")

# axis labels
ax.text(-0.5, 4.5, "技术", ha="right", va="center",
        fontsize=10, color=PALETTE["INK"], fontweight="bold")
ax.text(-0.5, 3.5, "推理时间", ha="right", va="center",
        fontsize=10, color=PALETTE["INK"], fontweight="bold")
ax.text(-0.5, 3.15, "FID ↓", ha="right", va="center",
        fontsize=10, color=PALETTE["INK"], fontweight="bold")

# arrows
for i in range(len(stages) - 1):
    x1 = x_pos[i] + W/2
    x2 = x_pos[i+1] - W/2
    ax.annotate("", xy=(x2, 4.5), xytext=(x1, 4.5),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1.0))

ax.set_xlim(-1.5, 10.5)
ax.set_ylim(2, 6.2)
ax.axis("off")
ax.set_title("(a) Diffusion 蒸馏路线：1000 步 → 1 步，速度 ×1000",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

# Panel (b): Quality vs Speed trade-off
ax = axes[1]
methods = [s["name"].replace("\n", " ") for s in stages]
speeds = [1 / s["time"] for s in stages]
qualities = [10 - s["fid"] for s in stages]
colors = [s["color"] for s in stages]

ax.scatter(speeds, qualities, c=colors, s=200, alpha=0.85,
           edgecolors=PALETTE["INK"], linewidths=0.8, zorder=5)
for sp, q, m, c in zip(speeds, qualities, methods, colors):
    ax.annotate(m.split(" ")[0], xy=(sp, q), xytext=(sp*1.3, q + 0.1),
                fontsize=8.5, color=c, fontweight="bold")

ax.set_xscale("log")
ax.set_xlabel("推理速度 (samples/s)")
ax.set_ylabel("样本质量 (10 - FID)")
ax.set_title("(b) 质量-速度 Pareto 前沿",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 12.6 | Diffusion 蒸馏：从离线大规模生成到实时交互",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_12_6_distillation")
print("saved fig_12_6_distillation")
