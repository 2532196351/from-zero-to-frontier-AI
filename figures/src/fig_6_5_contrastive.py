"""Fig 6.5 — 对比学习正负样本组织方式：SimCLR / MoCo / CLIP."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

def draw_anchor_pos_neg(ax, anchor_label, pos_label, n_neg, title, anchor_col, pos_col):
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    # anchor
    ax.add_patch(Circle((1.5, 4.0), 0.5, facecolor=anchor_col,
                        edgecolor=PALETTE["INK"], lw=0.8))
    ax.text(1.5, 4.0, "anchor", ha="center", va="center", color="white",
            fontsize=8, fontweight="bold")
    ax.text(1.5, 3.0, anchor_label, ha="center", fontsize=8.5,
            color=PALETTE["INK"], style="italic")
    # positive
    ax.add_patch(Circle((4.5, 4.0), 0.5, facecolor=pos_col,
                        edgecolor=PALETTE["INK"], lw=0.8))
    ax.text(4.5, 4.0, "positive", ha="center", va="center", color="white",
            fontsize=8, fontweight="bold")
    ax.text(4.5, 3.0, pos_label, ha="center", fontsize=8.5,
            color=PALETTE["INK"], style="italic")
    # negatives
    for i in range(n_neg):
        angle = -np.pi/3 + i * np.pi/12
        nx = 7.5 + 1.3 * np.cos(angle)
        ny = 4.0 + 1.3 * np.sin(angle)
        ax.add_patch(Circle((nx, ny), 0.3, facecolor=PALETTE["MUTED"],
                            alpha=0.8, edgecolor=PALETTE["INK"], lw=0.4))
        ax.text(nx, ny, "neg", ha="center", va="center", color="white",
                fontsize=6)
    ax.text(7.5, 2.8, f"{n_neg} negatives",
            ha="center", fontsize=8.5, color=PALETTE["INK"], style="italic")
    # attraction arrow
    ax.annotate("", xy=(4.0, 4.0), xytext=(2.0, 4.0),
                arrowprops=dict(arrowstyle="<|-|>", color=PALETTE["SUCCESS"], lw=1.5))
    ax.text(3.0, 4.5, "拉近", ha="center", fontsize=9, color=PALETTE["SUCCESS"],
            fontweight="bold")
    # repulsion
    ax.annotate("", xy=(7.0, 4.0), xytext=(2.0, 4.0),
                arrowprops=dict(arrowstyle="<|-|>", color=PALETTE["WARN"], lw=1.3,
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(5, 5.6, "推远", ha="center", fontsize=9, color=PALETTE["WARN"],
            fontweight="bold")

draw_anchor_pos_neg(axes[0], "图像 A\n(crop view 1)", "图像 A\n(crop view 2)",
                    n_neg=8, title="(a) SimCLR (2020)\nbatch 内对比",
                    anchor_col=PALETTE["PRIMARY"], pos_col=PALETTE["PRIMARY"])
draw_anchor_pos_neg(axes[1], "query (online)", "key (momentum)",
                    n_neg=16, title="(b) MoCo (2020)\n动量队列 + key encoder",
                    anchor_col=PALETTE["PRIMARY"], pos_col=PALETTE["WAVE3"])
draw_anchor_pos_neg(axes[2], "图像", "文本描述",
                    n_neg=8, title="(c) CLIP (2021)\n图文对比 (跨模态)",
                    anchor_col=PALETTE["PRIMARY"], pos_col=PALETTE["ACCENT"])

# Bottom unified formula
fig.text(0.5, -0.04,
         "InfoNCE 损失: L = -log(exp(sim(q,k+)/τ) / Σ_k exp(sim(q,k)/τ))   τ 是温度参数",
         ha="center", va="top", fontsize=10.5,
         color=PALETTE["INK"], fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.4",
                   facecolor=PALETTE["BOX_THM"],
                   edgecolor=PALETTE["INK"], linewidth=0.5))

fig.suptitle("Fig 6.5 | 对比学习：拉近正样本，推远 N 个负样本",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_6_5_contrastive")
print("saved fig_6_5_contrastive")
