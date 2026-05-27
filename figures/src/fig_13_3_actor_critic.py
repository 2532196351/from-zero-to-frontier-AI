"""Fig 13.3 — Policy Gradient vs Actor-Critic 框架对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel a: REINFORCE
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) REINFORCE: 纯 Policy Gradient (Monte Carlo)",
             fontsize=11, fontweight="bold")

ax.add_patch(FancyBboxPatch((1, 4.5), 2.5, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(2.25, 5.1, "Policy π_θ(a|s)", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")

ax.add_patch(FancyBboxPatch((5, 4.5), 2.5, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.25, 5.1, "采样整条 trajectory\n→ 总 return G_t",
        ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")

ax.annotate("", xy=(5, 5.1), xytext=(3.5, 5.1),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.annotate("", xy=(2.25, 4.5), xytext=(6.25, 4.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.3,
                            connectionstyle="arc3,rad=0.3"))
ax.text(4.5, 3.5, "用 G_t 更新 θ", fontsize=9.5,
        color=PALETTE["WARN"], fontweight="bold", style="italic")

ax.text(5, 1.8,
        "∇_θ J(θ) = E[∇_θ log π_θ(a_t|s_t) · G_t]",
        ha="center", fontsize=10.5, color=PALETTE["INK"],
        fontweight="bold")
ax.text(5, 0.7,
        "问题：G_t 高方差 → 训练不稳；必须等到 episode 结束",
        ha="center", fontsize=9, color=PALETTE["WARN"], style="italic")

# Panel b: Actor-Critic
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) Actor-Critic: PG + 价值函数 baseline",
             fontsize=11, fontweight="bold")

# Actor
ax.add_patch(FancyBboxPatch((0.5, 5.0), 2.4, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.7, 5.6, "Actor: π_θ(a|s)", ha="center", va="center",
        color="white", fontsize=10.5, fontweight="bold")

# Critic
ax.add_patch(FancyBboxPatch((0.5, 3.0), 2.4, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.7, 3.6, "Critic: V_φ(s)", ha="center", va="center",
        color="white", fontsize=10.5, fontweight="bold")

# Env interaction
ax.add_patch(FancyBboxPatch((4.5, 4.0), 2.5, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(5.75, 4.95, "(s, a, r, s')", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(5.75, 4.45, "环境交互", ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# Advantage
ax.add_patch(FancyBboxPatch((7.8, 4.0), 2.0, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(8.8, 4.95, "A = r + γV(s') − V(s)",
        ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")
ax.text(8.8, 4.4, "Advantage", ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# arrows
ax.annotate("", xy=(4.5, 4.7), xytext=(2.9, 5.6),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.annotate("", xy=(4.5, 4.5), xytext=(2.9, 3.6),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.annotate("", xy=(7.8, 4.7), xytext=(7.0, 4.7),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# advantage → actor update
ax.annotate("", xy=(1.7, 5.0), xytext=(8.0, 4.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.3,
                            connectionstyle="arc3,rad=0.3"))
ax.text(4.5, 2.6, "用 A 更新 θ", fontsize=9.5,
        color=PALETTE["SUCCESS"], fontweight="bold", style="italic")

ax.text(5, 1.2,
        "∇_θ J(θ) = E[∇_θ log π_θ(a|s) · A(s,a)]",
        ha="center", fontsize=10.5, color=PALETTE["INK"],
        fontweight="bold")
ax.text(5, 0.4,
        "Critic 提供 baseline → 低方差 + 单步更新",
        ha="center", fontsize=9, color=PALETTE["SUCCESS"],
        style="italic", fontweight="bold")

fig.suptitle("Fig 13.3 | Actor-Critic = 用价值函数当 baseline 降低 Policy Gradient 方差",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_13_3_actor_critic")
print("saved fig_13_3_actor_critic")
