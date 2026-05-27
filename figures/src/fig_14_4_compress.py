"""Fig 14.4 — 模型压缩管线：蒸馏 + 量化 + 剪枝."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Teacher
ax.add_patch(FancyBboxPatch((0.5, 4.5), 2.5, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["WAVE1"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(1.75, 5.6, "Teacher", ha="center", va="center",
        color="white", fontsize=12, fontweight="bold")
ax.text(1.75, 5.1, "Llama-3-70B\n(FP16, 140 GB)",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Step 1: Distillation
ax.add_patch(FancyBboxPatch((4, 4.5), 2.5, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(5.25, 5.6, "① Distillation", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(5.25, 5.1, "8B Student\n学 Teacher 输出分布",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Step 2: Pruning
ax.add_patch(FancyBboxPatch((7.5, 4.5), 2.5, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["WAVE3"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(8.75, 5.6, "② Pruning", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(8.75, 5.1, "剪掉 50%\n冗余 weights",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Step 3: Quantization
ax.add_patch(FancyBboxPatch((11, 4.5), 2.5, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(12.25, 5.6, "③ Quantization", ha="center", va="center",
        color="white", fontsize=11, fontweight="bold")
ax.text(12.25, 5.1, "INT4 / INT2\nGPTQ / AWQ",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# arrows
for x in [3.0, 6.5, 10.0]:
    ax.annotate("", xy=(x + 1.0, 5.3), xytext=(x, 5.3),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.5))

# Final model
ax.add_patch(FancyBboxPatch((4, 1.5), 6, 1.6,
              boxstyle="round,pad=0.05,rounding_size=0.15",
              facecolor=PALETTE["SUCCESS"], alpha=0.92,
              edgecolor=PALETTE["INK"], lw=0.7))
ax.text(7, 2.55, "Final Edge Model", ha="center", va="center",
        color="white", fontsize=12.5, fontweight="bold")
ax.text(7, 2.0, "8B → 1B effective → INT4 → ~500 MB → 可塞进手机",
        ha="center", va="center", color="white", fontsize=9, style="italic")

ax.annotate("", xy=(7, 3.1), xytext=(7, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.5))

# Stats table on right
ax.text(11, 3.5, "压缩效果", fontsize=10, fontweight="bold",
        color=PALETTE["INK"])
stats = [
    ("内存", "280× ↓"),
    ("延迟", "20× ↓"),
    ("精度损失", "< 5%"),
    ("功耗", "100× ↓"),
]
for i, (name, val) in enumerate(stats):
    y = 3.1 - i * 0.4
    ax.text(11, y, name, fontsize=9, color=PALETTE["INK"])
    ax.text(12.4, y, val, fontsize=9, color=PALETTE["SUCCESS"],
            fontweight="bold")

ax.text(0.5, 6.6,
        "Fig 14.4 | 模型压缩管线：蒸馏 (架构小) + 剪枝 (参数少) + 量化 (精度低)",
        ha="left", va="bottom", fontsize=12, fontweight="bold")

plt.tight_layout()
save_pub(fig, "fig_14_4_compress")
print("saved fig_14_4_compress")
