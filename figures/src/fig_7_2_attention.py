"""Fig 7.2 — Scaled Dot-Product Attention 矩阵流水线 (最关键的一张图)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13.5, 7.0))

def matbox(ax, x, y, w, h, name, shape, color, sub=""):
    """Draw a matrix box."""
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.03,rounding_size=0.08",
                        facecolor=color, edgecolor=PALETTE["INK"],
                        linewidth=0.7, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.22, name,
            ha="center", va="top",
            fontsize=11, fontweight="bold", color="white")
    ax.text(x + w/2, y + h/2, shape,
            ha="center", va="center",
            fontsize=9, color="white", family="monospace")
    if sub:
        ax.text(x + w/2, y + 0.12, sub,
                ha="center", va="bottom",
                fontsize=8, color="white", style="italic")

# Input X
matbox(ax, 0.2, 4.3, 1.6, 1.4, "X",
       "[n × d]", PALETTE["WAVE2"], "输入序列")

# Three linear projections
proj_x = 2.5
proj_y_offset = [5.0, 3.4, 1.8]
proj_names = ["Q (Query)", "K (Key)", "V (Value)"]
proj_subs = ["WQ", "WK", "WV"]
proj_colors = [PALETTE["PRIMARY"], PALETTE["ACCENT"], PALETTE["SUCCESS"]]
for y, name, sub, col in zip(proj_y_offset, proj_names, proj_subs, proj_colors):
    matbox(ax, proj_x, y - 0.6, 1.5, 1.2, name, "[n × dk]", col)
    # linear projection arrow from X
    arr = FancyArrowPatch((1.8, 5.0), (proj_x, y),
                          arrowstyle="-|>", mutation_scale=12,
                          color=PALETTE["MUTED"], linewidth=1.0,
                          shrinkA=2, shrinkB=5)
    ax.add_patch(arr)
    ax.text((1.8 + proj_x)/2, y + 0.35, f"× {sub}",
            ha="center", va="center", fontsize=8,
            color=PALETTE["MUTED"], style="italic")

# Step 1: QK^T
qk_x = 5.0
matbox(ax, qk_x, 3.7, 1.7, 1.4, "QKᵀ", "[n × n]",
       PALETTE["WAVE3"], "相似度矩阵")
# arrows
arr = FancyArrowPatch((proj_x + 1.5, 5.0), (qk_x, 4.7),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0,
                      shrinkA=2, shrinkB=5,
                      connectionstyle="arc3,rad=-0.1")
ax.add_patch(arr)
arr = FancyArrowPatch((proj_x + 1.5, 3.4), (qk_x, 4.2),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0,
                      shrinkA=2, shrinkB=5,
                      connectionstyle="arc3,rad=0.1")
ax.add_patch(arr)

# Step 2: scale by sqrt(dk)
scale_x = 7.0
matbox(ax, scale_x, 3.7, 1.7, 1.4, r"÷ √dk", "[n × n]",
       PALETTE["WAVE3"], "缩放")
arr = FancyArrowPatch((qk_x + 1.7, 4.4), (scale_x, 4.4),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0)
ax.add_patch(arr)

# Step 3: softmax (with mask for causal)
sm_x = 9.0
matbox(ax, sm_x, 3.7, 1.7, 1.4, "softmax", "[n × n]",
       PALETTE["WAVE3"], "归一化为概率")
arr = FancyArrowPatch((scale_x + 1.7, 4.4), (sm_x, 4.4),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0)
ax.add_patch(arr)

# Step 4: @V
out_x = 11.3
matbox(ax, out_x, 4.3, 1.7, 1.4, "Output", "[n × dk]",
       PALETTE["PRIMARY"], "加权后的表示")
# arrow from softmax
arr = FancyArrowPatch((sm_x + 1.7, 4.4), (out_x, 4.8),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0,
                      shrinkB=3,
                      connectionstyle="arc3,rad=-0.05")
ax.add_patch(arr)
# arrow from V
arr = FancyArrowPatch((proj_x + 1.5, 1.8), (out_x + 0.5, 4.3),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["SUCCESS"], linewidth=1.0,
                      shrinkB=3,
                      connectionstyle="arc3,rad=-0.25")
ax.add_patch(arr)
ax.text(7.5, 2.0, "× V",
        ha="center", va="center", fontsize=9,
        color=PALETTE["SUCCESS"], style="italic", fontweight="bold")

# Formula at top
ax.text(6.7, 6.5,
        r"$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\dfrac{QK^{\!T}}{\sqrt{d_k}} + M\right) V$",
        ha="center", va="center", fontsize=15,
        color=PALETTE["INK"])

# Title
ax.text(0.2, 6.8, "Fig 7.2 | Scaled Dot-Product Attention 的矩阵流水线（n = 序列长度，d = 模型维度）",
        ha="left", va="bottom",
        fontsize=11.5, fontweight="bold", color=PALETTE["INK"])

# Causal mask explanation
ax.text(9.85, 3.5, "M = 因果掩码 (上三角 = -∞)",
        ha="center", va="top", fontsize=8,
        color=PALETTE["WARN"], style="italic")

# Bottom intuition
intuition = (
    "▎直觉：QKᵀ 算 \"谁该听谁的\"（相似度矩阵），softmax 归一化为权重，\n"
    "    再用 V 加权聚合。每个 token 输出 = 全序列 V 的加权平均，权重由它和别人的 Q·K 相似度决定。"
)
ax.text(6.5, 0.3, intuition,
        ha="center", va="center", fontsize=9.2,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"],
                  linewidth=1))

ax.set_xlim(0, 13.5)
ax.set_ylim(0, 7.0)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_7_2_attention")
print("saved fig_7_2_attention")
