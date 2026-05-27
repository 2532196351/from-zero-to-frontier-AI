"""Fig 6.1 — CNN 卷积运算 + 感受野递增示意."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel (a): 2D convolution sliding window
ax = axes[0]
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) 2D 卷积：3×3 kernel 在 input 上滑动",
             fontsize=11, fontweight="bold")

# input 6x6
np.random.seed(2)
input_grid = np.random.randint(0, 9, (6, 6))
for i in range(6):
    for j in range(6):
        rect = Rectangle((j, 6 - i - 1), 1, 1,
                          facecolor=PALETTE["BOX_DEF"],
                          edgecolor=PALETTE["INK"], lw=0.4)
        ax.add_patch(rect)
        ax.text(j + 0.5, 6 - i - 0.5, str(input_grid[i, j]),
                ha="center", va="center", fontsize=9, color=PALETTE["INK"])
ax.text(3, 6.4, "Input 6×6", ha="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# highlight 3x3 region (kernel position)
hi, hj = 1, 2
for di in range(3):
    for dj in range(3):
        rect = Rectangle((hj + dj, 6 - (hi+di) - 1), 1, 1,
                          facecolor=PALETTE["ACCENT"], alpha=0.45,
                          edgecolor=PALETTE["ACCENT"], lw=1.5)
        ax.add_patch(rect)

# kernel 3x3 separately
for i in range(3):
    for j in range(3):
        rect = Rectangle((8 + j, 5 - i - 1), 1, 1,
                          facecolor=PALETTE["PRIMARY"],
                          edgecolor=PALETTE["INK"], lw=0.4)
        ax.add_patch(rect)
        ax.text(8 + j + 0.5, 5 - i - 0.5, "w",
                ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.text(9.5, 5.4, "Kernel 3×3", ha="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# output
for i in range(4):
    for j in range(4):
        rect = Rectangle((9 + j*0.4, 0.5 + i*0.4), 0.4, 0.4,
                          facecolor=PALETTE["WAVE3"], alpha=0.7,
                          edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
ax.text(9.8, 2.6, "Output 4×4", ha="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# arrows
ax.annotate("", xy=(8, 3.5), xytext=(6.2, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1.2))
ax.text(7.2, 4.2, "element-\nwise ⊙ + Σ", ha="center", fontsize=9,
        color=PALETTE["MUTED"], style="italic")
ax.annotate("", xy=(9.5, 2.4), xytext=(9.5, 3.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Panel (b): receptive field growth
ax = axes[1]
ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(b) 感受野随层数指数增长",
             fontsize=11, fontweight="bold")

layers = [("input pixels", 1, 0.6),
          ("conv1 (k=3)", 3, 1.6),
          ("conv2 (k=3)", 5, 2.6),
          ("conv3 (k=3)", 7, 3.6),
          ("conv4 (k=3)", 9, 4.6)]
for i, (name, rf, y) in enumerate(layers):
    # draw a square representing receptive field size
    size = 0.05 * rf
    cx = 4.5
    color = plt.cm.viridis(i / len(layers))
    rect = Rectangle((cx - size/2, y - size/2), size, size,
                      facecolor=color, alpha=0.7,
                      edgecolor=PALETTE["INK"], lw=0.6)
    ax.add_patch(rect)
    ax.text(0.3, y, name, fontsize=9.5, color=PALETTE["INK"], fontweight="bold")
    ax.text(7.5, y, f"RF: {rf}×{rf}", fontsize=9.5, color=PALETTE["INK"])

ax.text(4, 0.1, "深度 = 视觉理解的层级抽象",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 6.1 | CNN：局部连接 + 权重共享 + 多层堆叠 = 视觉理解",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_6_1_cnn")
print("saved fig_6_1_cnn")
