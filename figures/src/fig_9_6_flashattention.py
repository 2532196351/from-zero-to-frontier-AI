"""Fig 9.6 — FlashAttention IO-aware tiling."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel a: GPU memory hierarchy
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) GPU 内存层级：速度差 200×",
             fontsize=11, fontweight="bold")

levels = [
    ("HBM (高带宽内存)", "80 GB / 2 TB/s", 0.8, PALETTE["WAVE2"]),
    ("L2 Cache", "40 MB / 5 TB/s", 2.4, PALETTE["WAVE3"]),
    ("L1 / SRAM", "192 KB / 19 TB/s", 4.0, PALETTE["ACCENT"]),
    ("Registers", "256 KB total / >50 TB/s", 5.6, PALETTE["SUCCESS"]),
]
for name, info, y, col in levels:
    w = 9 - (y - 0.8) * 0.8
    bb = FancyBboxPatch((0.5 + (9 - w)/2, y), w, 0.9,
                        boxstyle="round,pad=0.04,rounding_size=0.1",
                        facecolor=col, alpha=0.85,
                        edgecolor=PALETTE["INK"], lw=0.5)
    ax.add_patch(bb)
    ax.text(5, y + 0.55, name, ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.text(5, y + 0.2, info, ha="center", va="center",
            color="white", fontsize=8, style="italic")

ax.text(5, 6.7, "← 越小越快",
        ha="center", fontsize=9, color=PALETTE["MUTED"], style="italic")
ax.text(5, 0.4, "传统 attention 把 n×n softmax 矩阵物化到 HBM\n"
                "→ 反复读写 → bottleneck",
        ha="center", fontsize=8.5, color=PALETTE["WARN"], fontweight="bold")

# Panel b: tiling pattern
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 6.5); ax.axis("off")
ax.set_title("(b) FlashAttention: 分块到 SRAM，融合 softmax+matmul",
             fontsize=11, fontweight="bold")

# Q, K, V matrices as colored blocks
def draw_matrix(ax, x, y, name, color, blocks=4, w=2.2, h=2.2):
    for i in range(blocks):
        for j in range(blocks):
            rect = Rectangle((x + j * w/blocks, y + (blocks-i-1) * h/blocks),
                             w/blocks, h/blocks,
                             facecolor=color, alpha=0.4 + 0.15*((i+j) % 2),
                             edgecolor=PALETTE["INK"], lw=0.3)
            ax.add_patch(rect)
    ax.text(x + w/2, y - 0.3, name, ha="center", va="center",
            fontsize=10, fontweight="bold", color=PALETTE["INK"])

draw_matrix(ax, 0.5, 3.5, "Q (HBM)", PALETTE["PRIMARY"])
draw_matrix(ax, 3.2, 3.5, "K", PALETTE["ACCENT"])
draw_matrix(ax, 5.9, 3.5, "V", PALETTE["WAVE3"])

# Highlight one tile (loaded into SRAM)
rect = Rectangle((0.5, 3.5 + 1.65), 2.2/4, 2.2/4,
                 facecolor="none", edgecolor=PALETTE["WARN"], lw=2.5)
ax.add_patch(rect)
rect = Rectangle((3.2, 3.5 + 1.65), 2.2/4, 2.2/4,
                 facecolor="none", edgecolor=PALETTE["WARN"], lw=2.5)
ax.add_patch(rect)
rect = Rectangle((5.9, 3.5 + 1.65), 2.2/4, 2.2/4,
                 facecolor="none", edgecolor=PALETTE["WARN"], lw=2.5)
ax.add_patch(rect)

# arrow to SRAM
ax.annotate("", xy=(10.5, 4.5), xytext=(8.5, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(9.5, 4.8, "load tile\nto SRAM", ha="center", fontsize=8.5,
        color=PALETTE["INK"], style="italic")

# SRAM computation
ax.add_patch(FancyBboxPatch((10.3, 3.7), 1.5, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.6))
ax.text(11.05, 4.7, "SRAM", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.text(11.05, 4.35, "softmax+", ha="center", va="center",
        color="white", fontsize=8)
ax.text(11.05, 4.05, "matmul", ha="center", va="center",
        color="white", fontsize=8)

ax.text(6, 2.0,
        "在 SRAM 内完成一个 tile 的 softmax 与 matmul，\n"
        "不需把 n×n 注意力矩阵物化到 HBM",
        ha="center", fontsize=9.5, color=PALETTE["INK"], style="italic")

ax.text(6, 0.6,
        "✓ 内存 O(n²) → O(n)  ✓ 速度 2-4× 提升  ✓ 支持更长序列",
        ha="center", fontsize=10, color=PALETTE["SUCCESS"], fontweight="bold")

fig.suptitle("Fig 9.6 | FlashAttention (Dao 2022)：systems contribution 改变了 LLM 训练",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_9_6_flashattention")
print("saved fig_9_6_flashattention")
