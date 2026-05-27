"""Fig 13.2 — Q-Learning vs SARSA 区别."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# Panel a: Q-Learning (off-policy)
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) Q-Learning (off-policy)",
             fontsize=11, fontweight="bold", color=PALETTE["PRIMARY"])

# state s_t
ax.add_patch(FancyBboxPatch((0.5, 4.5), 1.6, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(1.3, 5.0, "s_t", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")

# action a_t (ε-greedy)
ax.add_patch(FancyBboxPatch((2.8, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(3.7, 5.0, "a_t (ε-greedy)", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")

# next s_{t+1}
ax.add_patch(FancyBboxPatch((5.3, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(6.2, 5.0, "s_{t+1}", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")

# next: max_a Q (greedy!) → off-policy
ax.add_patch(FancyBboxPatch((7.8, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(8.7, 5.0, "max_a Q", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(8.7, 3.9, "(贪心！与实际\n行动 a 无关)",
        ha="center", va="center",
        fontsize=8, color=PALETTE["SUCCESS"], style="italic", fontweight="bold")

# arrows
for x_a, x_b in [(2.1, 2.8), (4.6, 5.3), (7.1, 7.8)]:
    ax.annotate("", xy=(x_b, 5.0), xytext=(x_a, 5.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

# Update rule
ax.text(5, 2.0, "Q(s_t, a_t) ← Q(s_t, a_t) + α [r + γ max_a Q(s_{t+1}, a) − Q(s_t, a_t)]",
        ha="center", fontsize=10, color=PALETTE["INK"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_THM"],
                  edgecolor=PALETTE["INK"], lw=0.5))
ax.text(5, 0.7,
        "用'最好的 next action'更新 → 与实际行为 policy 无关\n→ off-policy = 可用 replay buffer / 离线数据",
        ha="center", fontsize=8.8, color=PALETTE["PRIMARY"], style="italic")

# Panel b: SARSA (on-policy)
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) SARSA (on-policy)",
             fontsize=11, fontweight="bold", color=PALETTE["ACCENT"])

ax.add_patch(FancyBboxPatch((0.5, 4.5), 1.6, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(1.3, 5.0, "s_t", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")

ax.add_patch(FancyBboxPatch((2.8, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(3.7, 5.0, "a_t (ε-greedy)", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")

ax.add_patch(FancyBboxPatch((5.3, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(6.2, 5.0, "s_{t+1}", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")

# next a_{t+1} (also ε-greedy!) → on-policy
ax.add_patch(FancyBboxPatch((7.8, 4.5), 1.8, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.5))
ax.text(8.7, 5.0, "a_{t+1} (ε-greedy)", ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")
ax.text(8.7, 3.9, "(同样的 policy 选的\n实际 next action)",
        ha="center", va="center",
        fontsize=8, color=PALETTE["ACCENT"], style="italic", fontweight="bold")

for x_a, x_b in [(2.1, 2.8), (4.6, 5.3), (7.1, 7.8)]:
    ax.annotate("", xy=(x_b, 5.0), xytext=(x_a, 5.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

ax.text(5, 2.0, "Q(s_t, a_t) ← Q(s_t, a_t) + α [r + γ Q(s_{t+1}, a_{t+1}) − Q(s_t, a_t)]",
        ha="center", fontsize=10, color=PALETTE["INK"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_THM"],
                  edgecolor=PALETTE["INK"], lw=0.5))
ax.text(5, 0.7,
        "用'实际下一动作'更新 → 跟着同一个 policy\n→ on-policy = 更保守，但学不能在线策略",
        ha="center", fontsize=8.8, color=PALETTE["ACCENT"], style="italic")

fig.suptitle("Fig 13.2 | Q-Learning vs SARSA: 一字之差，离线/在线 RL 的分水岭",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_13_2_qlearning")
print("saved fig_13_2_qlearning")
