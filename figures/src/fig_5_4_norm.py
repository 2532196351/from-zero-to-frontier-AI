"""Fig 5.4 — BN / LN / GroupNorm / RMSNorm 归一化轴示意."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 4, figsize=(15, 4.8))

# Tensor shape [N=4, C=6, H*W=8] visualization
# Each cell colored by which group it normalizes with
N, C, F = 4, 6, 8  # batch, channels, spatial-flatten

def make_grid(ax, color_func, title):
    ax.set_xlim(0, F + 2)
    ax.set_ylim(0, N * C + 2)
    ax.set_aspect("equal")
    ax.axis("off")
    for n in range(N):
        for c in range(C):
            for f in range(F):
                y = (N - n - 1) * C + (C - c - 1) + 1
                x = f + 1
                col = color_func(n, c, f)
                rect = Rectangle((x, y), 0.95, 0.95,
                                 facecolor=col, edgecolor=PALETTE["INK"], lw=0.2)
                ax.add_patch(rect)
        # batch labels
        ax.text(0.5, (N - n - 1) * C + C / 2 + 1, f"n={n}",
                ha="center", va="center", fontsize=7,
                color=PALETTE["INK"])
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.text((F+2)/2, 0.3, "← 空间 / 序列 →", ha="center", va="center",
            fontsize=8, color=PALETTE["MUTED"], style="italic")

# BatchNorm: same channel across batch
colors_bn = plt.cm.tab10(np.linspace(0, 1, C))
make_grid(axes[0], lambda n, c, f: colors_bn[c],
          "(a) BatchNorm\n按 channel 跨 batch")

# LayerNorm: same sample across channels & spatial
colors_ln = plt.cm.tab10(np.linspace(0, 1, N))
make_grid(axes[1], lambda n, c, f: colors_ln[n],
          "(b) LayerNorm\n按 sample 跨 channel")

# GroupNorm: groups of channels per sample
G = 3  # groups
make_grid(axes[2], lambda n, c, f: plt.cm.tab10(n * G + c // (C // G))[:3] + (1,) if True else 0,
          "(c) GroupNorm (G=3)\n按 channel group 内 per sample")

# RMSNorm: same as LN but no mean subtraction (visually same grouping)
make_grid(axes[3], lambda n, c, f: colors_ln[n],
          "(d) RMSNorm\n同 LN 但只除 √mean(x²)")

fig.suptitle("Fig 5.4 | 四种归一化的'归一化集合'对比 (同色 = 一起算 mean/var)",
             fontsize=12, fontweight="bold", y=1.04)

# bottom takeaway
fig.text(0.5, -0.04,
         "BN 在 batch 维度算 → batch 小时不稳；LN 在 sample 内算 → 不依赖 batch（Transformer 首选）；"
         "GroupNorm 在 batch=1 时仍 work（视觉任务）；RMSNorm 简化 LN（LLM 当代主流）。",
         ha="center", va="top", fontsize=9.5,
         color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_5_4_norm")
print("saved fig_5_4_norm")
