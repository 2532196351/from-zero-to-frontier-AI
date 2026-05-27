"""Fig 5.5 — Dropout 在训练 / 推理两阶段的行为差异."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
np.random.seed(1)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

def draw_net(ax, dropped_idx=None, title="", scale=1.0):
    ax.set_xlim(0, 7); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    layers = [(1, [4.5, 3.0, 1.5]),
              (3.5, [5, 3.7, 2.3, 1]),
              (6, [3.5, 2.5])]
    nodes = []
    for (x, ys) in layers:
        nodes.append([(x, y) for y in ys])
    # draw connections
    for li in range(len(nodes) - 1):
        for (x1, y1) in nodes[li]:
            for (x2, y2) in nodes[li+1]:
                ax.plot([x1+0.25, x2-0.25], [y1, y2],
                        color=PALETTE["MUTED"], lw=0.4, alpha=0.5)
    # draw nodes
    for li, layer in enumerate(nodes):
        for ni, (x, y) in enumerate(layer):
            is_dropped = dropped_idx is not None and (li, ni) in dropped_idx
            col = PALETTE["MUTED"] if is_dropped else PALETTE["PRIMARY"]
            ax.add_patch(Circle((x, y), 0.25,
                                facecolor=col, alpha=0.35 if is_dropped else 0.92,
                                edgecolor=PALETTE["INK"], lw=0.5))
            if is_dropped:
                ax.text(x, y, "×", ha="center", va="center",
                        fontsize=14, color=PALETTE["WARN"], fontweight="bold")

# (a) training: random dropout
draw_net(axes[0], dropped_idx={(0, 1), (1, 0), (1, 3)},
         title="(a) 训练时：每 batch 随机丢 p=0.5 神经元")

# (b) inference: all active, weights scaled
draw_net(axes[1], dropped_idx=None,
         title="(b) 推理时：所有神经元参与，输出 × (1-p)")

# Bottom explanation
fig.text(0.5, -0.02,
         "训练时随机 mask 部分神经元 → 模型不能依赖单个特征 → 强迫学冗余表征；\n"
         "推理时全开但乘 (1-p) 保持期望不变（或训练时 scale-by-1/(1-p)，叫 inverted dropout）。",
         ha="center", va="top", fontsize=10,
         color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 5.5 | Dropout 的两阶段行为：训练丢 / 推理全开",
             fontsize=12, fontweight="bold", y=1.03)
plt.tight_layout()
save_pub(fig, "fig_5_5_dropout")
print("saved fig_5_5_dropout")
