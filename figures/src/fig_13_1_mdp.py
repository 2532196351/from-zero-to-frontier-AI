"""Fig 13.1 — MDP 五元组 + 价值函数关系图."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel a: MDP cycle (agent-env)
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(a) MDP 五元组 (S, A, P, R, γ)",
             fontsize=11, fontweight="bold")

# Agent
ax.add_patch(FancyBboxPatch((1, 4.5), 2.6, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(2.3, 5.5, "Agent", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(2.3, 5.0, "策略 π(a|s)", ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# Environment
ax.add_patch(FancyBboxPatch((6.4, 4.5), 2.6, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(7.7, 5.5, "Environment", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(7.7, 5.0, "转移 P(s'|s,a)", ha="center", va="center",
        color="white", fontsize=8.5, style="italic")

# action arrow
ax.annotate("", xy=(6.4, 5.6), xytext=(3.6, 5.6),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.3))
ax.text(5, 6.0, "action a_t", ha="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# reward + state arrow (back)
ax.annotate("", xy=(3.6, 5.0), xytext=(6.4, 5.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.3))
ax.text(5, 4.5, "state s_{t+1}, reward r_{t+1}",
        ha="center", fontsize=10, color=PALETTE["INK"], fontweight="bold")

# Quintet at bottom
defs = [
    ("S", "状态集合 (state space)"),
    ("A", "动作集合 (action space)"),
    ("P(s'|s,a)", "状态转移概率"),
    ("R(s,a)", "奖励函数"),
    ("γ ∈ [0,1]", "折扣因子"),
]
for i, (sym, desc) in enumerate(defs):
    y = 3.4 - i * 0.55
    ax.text(0.5, y, sym, fontsize=11, fontweight="bold", color=PALETTE["ACCENT"])
    ax.text(2.6, y, desc, fontsize=9.5, color=PALETTE["INK"])

# Panel b: value functions relationship
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(b) 三种价值函数：V, Q, A",
             fontsize=11, fontweight="bold")

# V(s) box
ax.add_patch(FancyBboxPatch((0.5, 5.5), 4.0, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(2.5, 6.7, "V^π(s)", ha="center", fontsize=12,
        fontweight="bold", color="white")
ax.text(2.5, 6.2, "状态价值 = 从 s 开始按 π 走\n期望累积折扣奖励",
        ha="center", va="center", fontsize=8.5, color="white",
        style="italic")

# Q(s,a) box
ax.add_patch(FancyBboxPatch((5.5, 5.5), 4.0, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(7.5, 6.7, "Q^π(s, a)", ha="center", fontsize=12,
        fontweight="bold", color="white")
ax.text(7.5, 6.2, "动作价值 = 在 s 做 a 后\n按 π 走的期望累积",
        ha="center", va="center", fontsize=8.5, color="white",
        style="italic")

# A(s,a) box
ax.add_patch(FancyBboxPatch((3, 3.0), 4.0, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.12",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(5, 4.2, "A^π(s, a) = Q − V", ha="center", fontsize=11,
        fontweight="bold", color="white")
ax.text(5, 3.6, "Advantage: 比平均好多少\n(PPO/A3C 用)",
        ha="center", va="center", fontsize=8.5, color="white",
        style="italic")

# Relationship arrows
ax.annotate("", xy=(5, 4.5), xytext=(2.5, 5.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))
ax.annotate("", xy=(5, 4.5), xytext=(7.5, 5.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))

# Bellman at bottom
ax.text(5, 1.5,
        "Bellman: V(s) = max_a [ R(s,a) + γ Σ P(s'|s,a) V(s') ]",
        ha="center", fontsize=10.5, color=PALETTE["INK"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_THM"],
                  edgecolor=PALETTE["INK"], lw=0.5))
ax.text(5, 0.5,
        "递归关系 → 动态规划求解 (值迭代/策略迭代)",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 13.1 | MDP + Bellman 方程是所有 RL 算法的数学起点",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_13_1_mdp")
print("saved fig_13_1_mdp")
