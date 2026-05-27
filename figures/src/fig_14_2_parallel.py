"""Fig 14.2 — 4D 并行策略：DP / TP / PP / EP."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Each subplot: shows a 4x4 grid of GPUs with the corresponding partitioning
def gpu_grid(ax, title, color_func, label):
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 4.5)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(4):
            col = color_func(i, j)
            rect = Rectangle((j, 3 - i), 0.9, 0.9, facecolor=col,
                              alpha=0.85, edgecolor=PALETTE["INK"], lw=0.4)
            ax.add_patch(rect)
            ax.text(j + 0.45, 3 - i + 0.45, "GPU", ha="center", va="center",
                    color="white", fontsize=6.5, fontweight="bold")
    ax.text(2, -0.3, label, ha="center", fontsize=8.5,
            color=PALETTE["INK"], style="italic")

# DP (Data Parallel) — every row is one model replica
colors_dp = plt.cm.tab10(np.linspace(0, 1, 4))
gpu_grid(axes[0, 0], "(a) Data Parallel (DP)\n每个 GPU 同模型，不同数据",
         lambda i, j: colors_dp[i],
         "适合: 单卡能装下模型, 多卡跑更大 batch")

# TP (Tensor Parallel) — each column is one slice of weights
colors_tp = plt.cm.tab10(np.linspace(0, 1, 4))
gpu_grid(axes[0, 1], "(b) Tensor Parallel (TP)\n矩阵切片到不同 GPU",
         lambda i, j: colors_tp[j],
         "适合: 单层 weight 太大 (Megatron-LM)")

# PP (Pipeline Parallel) — diagonal layers
colors_pp = plt.cm.tab10(np.linspace(0, 1, 4))
gpu_grid(axes[1, 0], "(c) Pipeline Parallel (PP)\n按层切到不同 GPU",
         lambda i, j: colors_pp[(i + j) % 4],
         "适合: 模型很深 (GPipe / 1F1B)")

# EP (Expert Parallel) — MoE specific
def ep_color(i, j):
    return plt.cm.tab10((i * 4 + j) % 8)[:3] + (0.85,)
gpu_grid(axes[1, 1], "(d) Expert Parallel (EP)\nMoE expert 分到不同 GPU",
         ep_color,
         "适合: MoE 模型 (DeepSpeed-MoE)")

fig.suptitle("Fig 14.2 | 4D 并行：DP × TP × PP × EP，大模型训练的'坐标系'",
             fontsize=12, fontweight="bold", y=1.01)
fig.text(0.5, -0.02,
         "实践: Llama-3 / DeepSeek-V3 通常组合用 DP=64, TP=8, PP=8, EP=8 → 总 32k GPU。",
         ha="center", va="top", fontsize=9.5,
         color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_14_2_parallel")
print("saved fig_14_2_parallel")
