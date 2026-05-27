"""Fig 7.3 — Multi-Head Attention: 拆分 + 并行 + 拼回."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13, 7))

# Input X
ax.add_patch(FancyBboxPatch((0.4, 3.0), 1.6, 1.2,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=PALETTE["WAVE2"], edgecolor=PALETTE["INK"],
            linewidth=0.8, alpha=0.92))
ax.text(1.2, 3.85, "X", ha="center", va="center",
        fontsize=14, fontweight="bold", color="white")
ax.text(1.2, 3.3, "[n × d]", ha="center", va="center",
        fontsize=8.5, color="white", family="monospace")

# h = 4 heads
h_colors = ["#3F8EAB", "#7A6F9B", "#C6692B", "#2F855A"]
head_y = [5.4, 4.4, 3.4, 2.4]
head_x = 3.8

for i, (y, col) in enumerate(zip(head_y, h_colors)):
    # Q_i, K_i, V_i compressed into one block per head
    bb = FancyBboxPatch((head_x, y - 0.35), 1.6, 0.7,
                        boxstyle="round,pad=0.02,rounding_size=0.06",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.6, alpha=0.92)
    ax.add_patch(bb)
    ax.text(head_x + 0.8, y + 0.08, f"Head {i+1}",
            ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")
    ax.text(head_x + 0.8, y - 0.15, "Q,K,V [n × d/h]",
            ha="center", va="center",
            fontsize=7.5, color="white", family="monospace")

    # arrow from X
    arr = FancyArrowPatch((2.0, 3.6), (head_x, y),
                          arrowstyle="-|>", mutation_scale=10,
                          color=PALETTE["MUTED"], linewidth=0.8,
                          shrinkA=2, shrinkB=3)
    ax.add_patch(arr)

# Each head does attention separately
att_x = 6.0
for i, (y, col) in enumerate(zip(head_y, h_colors)):
    # attention block
    bb = FancyBboxPatch((att_x, y - 0.35), 1.8, 0.7,
                        boxstyle="round,pad=0.02,rounding_size=0.06",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.6, alpha=0.55)
    ax.add_patch(bb)
    ax.text(att_x + 0.9, y, f"Attention_{i+1}",
            ha="center", va="center",
            fontsize=9.5, color=PALETTE["INK"], fontweight="bold")

    arr = FancyArrowPatch((head_x + 1.6, y), (att_x, y),
                          arrowstyle="-|>", mutation_scale=10,
                          color=col, linewidth=0.9)
    ax.add_patch(arr)

# Concat
concat_x = 8.6
bb = FancyBboxPatch((concat_x, 2.0), 1.6, 4.0,
                    boxstyle="round,pad=0.04,rounding_size=0.1",
                    facecolor=PALETTE["WAVE3"], edgecolor=PALETTE["INK"],
                    linewidth=0.8, alpha=0.85)
ax.add_patch(bb)
ax.text(concat_x + 0.8, 5.5, "Concat", ha="center", va="center",
        fontsize=11, fontweight="bold", color="white")
ax.text(concat_x + 0.8, 4.0, "[n × d]\n(d = h × d/h)",
        ha="center", va="center", fontsize=8,
        color="white", family="monospace")

for y, col in zip(head_y, h_colors):
    arr = FancyArrowPatch((att_x + 1.8, y), (concat_x, y),
                          arrowstyle="-|>", mutation_scale=10,
                          color=col, linewidth=0.9)
    ax.add_patch(arr)

# Final linear projection WO
final_x = 11.0
bb = FancyBboxPatch((final_x, 3.0), 1.8, 1.2,
                    boxstyle="round,pad=0.03,rounding_size=0.08",
                    facecolor=PALETTE["PRIMARY"], edgecolor=PALETTE["INK"],
                    linewidth=0.8, alpha=0.92)
ax.add_patch(bb)
ax.text(final_x + 0.9, 3.85, "× WO", ha="center", va="center",
        fontsize=11, fontweight="bold", color="white")
ax.text(final_x + 0.9, 3.3, "Output [n × d]",
        ha="center", va="center", fontsize=8,
        color="white", family="monospace")

arr = FancyArrowPatch((concat_x + 1.6, 4.0), (final_x, 3.6),
                      arrowstyle="-|>", mutation_scale=12,
                      color=PALETTE["MUTED"], linewidth=1.0)
ax.add_patch(arr)

# Title + formula
ax.text(0.4, 6.6, "Fig 7.3 | Multi-Head Attention：在不同表示子空间并行学习不同注意力模式",
        ha="left", va="bottom", fontsize=11.5, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 6.3,
        r"$\mathrm{MHA}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \cdots, \mathrm{head}_h) W^O$",
        ha="left", va="bottom", fontsize=11,
        color=PALETTE["INK"])

# Intuition box at bottom
ax.text(6.5, 1.3,
        "▎为什么要多头？\n单头注意力 = 一个角度看依赖关系；多头 = 同一份 d 维度切 h 份，"
        "每份独立学一种关系类型\n（如：句法 / 共指 / 主题 / 数值）。最后拼回融合多视角。h 通常 8/16/32/64。",
        ha="center", va="center", fontsize=9.3,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"],
                  linewidth=1))

ax.set_xlim(0, 13.5)
ax.set_ylim(0, 6.8)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_7_3_multihead")
print("saved fig_7_3_multihead")
