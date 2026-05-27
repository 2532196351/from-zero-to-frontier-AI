"""Fig 13.5 — 世界模型架构: Dreamer / MuZero."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Real world
ax.add_patch(FancyBboxPatch((0.4, 5.0), 2.4, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.6, 5.85, "真实环境", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(1.6, 5.4, "(贵、慢、有风险)", ha="center", va="center",
        color="white", fontsize=8, style="italic")

# Encoder
ax.add_patch(FancyBboxPatch((3.4, 5.0), 2.0, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(4.4, 5.6, "Encoder\nφ(o → z)", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")

# Latent state z
ax.add_patch(Circle((7.0, 5.6), 0.5, facecolor=PALETTE["PRIMARY"],
                    edgecolor=PALETTE["INK"], lw=0.6))
ax.text(7.0, 5.6, "z_t", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")

# World Model
ax.add_patch(FancyBboxPatch((8.5, 4.5), 4.5, 2.0,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(10.75, 6.0, "World Model", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(10.75, 5.5, "p(z_{t+1} | z_t, a_t)\nr(z_t, a_t)",
        ha="center", va="center",
        color="white", fontsize=9, family="monospace")
ax.text(10.75, 4.9, "(在脑海里模拟未来)",
        ha="center", va="center",
        color="white", fontsize=8, style="italic")

# arrows
for x_a, x_b in [(2.8, 3.4), (5.4, 6.5), (7.5, 8.5)]:
    ax.annotate("", xy=(x_b, 5.6), xytext=(x_a, 5.6),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# Imagined rollouts (downward branch)
ax.add_patch(FancyBboxPatch((2, 2.0), 9, 1.5,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["BOX_DIVE"],
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.5, 3.05, "想象 Rollouts (Imagined Trajectories)",
        ha="center", va="center",
        color=PALETTE["INK"], fontsize=11, fontweight="bold")
# small rollout cartoons
for k, x in enumerate([3.0, 4.5, 6.0, 7.5, 9.0]):
    for i in range(4):
        ax.add_patch(Circle((x + i*0.3, 2.3), 0.12,
                            facecolor=PALETTE["PRIMARY"], alpha=0.6,
                            edgecolor=PALETTE["INK"], lw=0.3))
    ax.text(x + 0.5, 2.3, "...", fontsize=8, color=PALETTE["MUTED"],
            ha="center", va="center")

ax.annotate("", xy=(6.5, 3.5), xytext=(10.75, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"],
                            lw=1.3, connectionstyle="arc3,rad=0.3"))
ax.text(11.5, 3.8, "imagine", ha="left",
        fontsize=9, color=PALETTE["ACCENT"], style="italic", fontweight="bold")

# Policy learned from imagined data
ax.add_patch(FancyBboxPatch((11.5, 2.0), 2.2, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(12.6, 2.95, "Policy π_θ", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(12.6, 2.45, "用想象数据训", ha="center", va="center",
        color="white", fontsize=8, style="italic")

ax.annotate("", xy=(11.5, 2.7), xytext=(11.0, 2.7),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Loop back: policy → action → real world
ax.annotate("", xy=(1.6, 5.0), xytext=(12.6, 2.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"],
                            lw=1.2, ls="--",
                            connectionstyle="arc3,rad=-0.4"))
ax.text(7, 1.0, "学到的 policy 在真实环境少量探索 → 修正 world model",
        ha="center", fontsize=9.5, color=PALETTE["WARN"],
        style="italic", fontweight="bold")

# Title
ax.text(0.4, 6.7, "Fig 13.5 | 世界模型 (Dreamer / MuZero)：在脑海里规划，少量真实交互",
        ha="left", va="bottom", fontsize=12, fontweight="bold")
ax.text(0.4, 6.4,
        "样本效率 100-1000× 提升：真实交互贵，想象交互便宜。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_13_5_world_model")
print("saved fig_13_5_world_model")
