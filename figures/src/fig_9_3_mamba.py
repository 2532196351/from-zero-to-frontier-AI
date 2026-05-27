"""Fig 9.3 — Mamba 选择性状态空间模型 (Selective SSM)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel a: Mamba SSM block
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(a) Mamba block：input-dependent SSM",
             fontsize=11, fontweight="bold")

# Input x_t
ax.add_patch(FancyBboxPatch((0.4, 2.4), 1.2, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(1.0, 2.9, "x_t", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")

# Selective gating
ax.add_patch(FancyBboxPatch((2.2, 4.2), 2.0, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(3.2, 4.7, "Δ(x), B(x), C(x)", ha="center", va="center",
        color="white", fontsize=9.5, fontweight="bold")
ax.text(3.2, 4.35, "依赖输入的参数", ha="center", va="center",
        color="white", fontsize=7.5, style="italic")

# SSM
ax.add_patch(FancyBboxPatch((5.5, 2.4), 2.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.75, 2.9, "SSM: h_t = Āh_{t-1} + B̄x_t", ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")

# Output
ax.add_patch(FancyBboxPatch((9.0, 2.4), 1.5, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(9.75, 2.9, "y_t", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")

# arrows
ax.annotate("", xy=(2.2, 4.7), xytext=(1.6, 3.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"],
                            lw=1, connectionstyle="arc3,rad=0.3"))
ax.annotate("", xy=(5.5, 2.9), xytext=(1.6, 2.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.annotate("", xy=(5.5, 3.4), xytext=(4.2, 4.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"],
                            lw=0.9, connectionstyle="arc3,rad=-0.2"))
ax.annotate("", xy=(9.0, 2.9), xytext=(8.0, 2.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

ax.text(6, 1.4,
        "关键: A, B, Δ 不再是常数，而是 input-dependent\n→ 让模型选择性记忆/遗忘 → 解决长程依赖",
        ha="center", fontsize=9, color=PALETTE["INK"], style="italic")

# Panel b: Complexity comparison
ax = axes[1]
n_vals = np.logspace(2, 6, 50)
tr_attn = n_vals ** 2 * 1e-6  # O(n²)
tr_mamba = n_vals * 1e-3  # O(n)

ax.loglog(n_vals, tr_attn, color=PALETTE["WARN"], lw=2.5,
          label="Transformer attention O(n²)")
ax.loglog(n_vals, tr_mamba, color=PALETTE["SUCCESS"], lw=2.5,
          label="Mamba SSM O(n)")
ax.axvspan(1e4, 1e5, color=PALETTE["MUTED"], alpha=0.15)
ax.text(3e4, 1e-2, "当代\nLLM\n上下文",
        ha="center", fontsize=8.5, color=PALETTE["MUTED"], style="italic")

ax.set_xlabel("序列长度 n")
ax.set_ylabel("计算成本 (秒)")
ax.set_title("(b) 计算复杂度对比：n 越大优势越明显",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper left", fontsize=9.5)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3, which="both")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 9.3 | Mamba：线性时间 RNN 的复兴 (Gu & Dao 2024)",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_9_3_mamba")
print("saved fig_9_3_mamba")
