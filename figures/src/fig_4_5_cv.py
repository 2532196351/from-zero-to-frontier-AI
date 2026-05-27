"""Fig 4.5 — K 折交叉验证 + 时间序列交叉验证对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel a: standard k-fold
ax = axes[0]
K = 5; N = 50
for fold in range(K):
    y = K - fold - 1
    for i in range(N):
        # mark val fold
        in_val = (i // (N // K)) == fold
        col = PALETTE["ACCENT"] if in_val else PALETTE["PRIMARY"]
        rect = Rectangle((i, y), 0.95, 0.7,
                          facecolor=col, alpha=0.85,
                          edgecolor=PALETTE["INK"], lw=0.2)
        ax.add_patch(rect)
    ax.text(-1.5, y + 0.35, f"Fold {fold+1}", ha="right", va="center",
            fontsize=9, color=PALETTE["INK"])

# legend
ax.add_patch(Rectangle((N+2, 3.5), 1, 0.7, facecolor=PALETTE["PRIMARY"],
                        edgecolor=PALETTE["INK"], lw=0.2))
ax.text(N+3.3, 3.85, "Train", fontsize=9, va="center", color=PALETTE["INK"])
ax.add_patch(Rectangle((N+2, 2.5), 1, 0.7, facecolor=PALETTE["ACCENT"],
                        edgecolor=PALETTE["INK"], lw=0.2))
ax.text(N+3.3, 2.85, "Validation", fontsize=9, va="center", color=PALETTE["INK"])

ax.set_xlim(-2, N+8)
ax.set_ylim(-0.5, K + 0.5)
ax.axis("off")
ax.set_title("(a) 标准 5-Fold Cross-Validation\n(适合 i.i.d. 数据)",
             fontsize=11, fontweight="bold")

# Panel b: time-series cv (forward chaining)
ax = axes[1]
splits = 5
for split in range(splits):
    y = splits - split - 1
    train_end = (split + 1) * (N // splits)
    for i in range(N):
        if i < train_end:
            col = PALETTE["PRIMARY"]
        elif i < train_end + N // splits:
            col = PALETTE["ACCENT"]
        else:
            col = PALETTE["MUTED"]
            # not used in this split
        if i < train_end + N // splits:
            rect = Rectangle((i, y), 0.95, 0.7,
                              facecolor=col, alpha=0.85 if col != PALETTE["MUTED"] else 0.25,
                              edgecolor=PALETTE["INK"], lw=0.2)
            ax.add_patch(rect)
        else:
            rect = Rectangle((i, y), 0.95, 0.7,
                              facecolor=PALETTE["MUTED"], alpha=0.15,
                              edgecolor=PALETTE["INK"], lw=0.1)
            ax.add_patch(rect)
    ax.text(-1.5, y + 0.35, f"Split {split+1}", ha="right", va="center",
            fontsize=9, color=PALETTE["INK"])

# arrow showing time direction
ax.annotate("", xy=(N, -0.7), xytext=(0, -0.7),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(N/2, -1.0, "time →", ha="center", fontsize=9, color=PALETTE["INK"],
        style="italic")

ax.set_xlim(-2, N+8)
ax.set_ylim(-1.5, splits + 0.5)
ax.axis("off")
ax.set_title("(b) 时间序列 CV (Forward Chaining)\n训练集只用过去，避免穿越",
             fontsize=11, fontweight="bold")

fig.suptitle("Fig 4.5 | 交叉验证两种范式：i.i.d. 标准 K-fold vs 时间序列 forward chain",
             fontsize=12, fontweight="bold", y=1.02)
fig.text(0.5, -0.02,
         "时间序列绝对不能用标准 K-fold（数据穿越 → 性能虚高），必须 forward chaining 或 walk-forward。",
         ha="center", va="top", fontsize=9.5,
         color=PALETTE["WARN"], style="italic", fontweight="bold")
plt.tight_layout()
save_pub(fig, "fig_4_5_cv")
print("saved fig_4_5_cv")
