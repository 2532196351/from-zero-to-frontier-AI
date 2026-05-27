"""Fig 5.1 — 神经元 → 层 → MLP 的层级构造."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

# (a) Single neuron
ax = axes[0]
ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(a) 单个神经元 = 加权和 + 激活",
             fontsize=11, fontweight="bold")
# inputs
inputs = [("x₁", 1.5, 4.5), ("x₂", 1.5, 3.0), ("x₃", 1.5, 1.5)]
weights = ["w₁", "w₂", "w₃"]
for (lbl, x, y), w in zip(inputs, weights):
    ax.add_patch(Circle((x, y), 0.3, facecolor=PALETTE["WAVE2"],
                        edgecolor=PALETTE["INK"], lw=0.6))
    ax.text(x, y, lbl, ha="center", va="center", color="white",
            fontsize=10, fontweight="bold")
    ax.annotate("", xy=(4, 3), xytext=(x + 0.3, y),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))
    ax.text((x + 4)/2 + 0.2, y + (3-y)*0.3 + 0.15, w,
            fontsize=9, color=PALETTE["WARN"], fontweight="bold")
# neuron body
ax.add_patch(Circle((4.5, 3), 0.7, facecolor=PALETTE["PRIMARY"],
                    edgecolor=PALETTE["INK"], lw=1))
ax.text(4.5, 3.2, "Σ", ha="center", va="center", color="white",
        fontsize=18, fontweight="bold")
ax.text(4.5, 2.6, "+b", ha="center", va="center", color="white", fontsize=8)
# activation
ax.add_patch(FancyBboxPatch((6.0, 2.5), 1.2, 1.0,
              boxstyle="round,pad=0.04,rounding_size=0.08",
              facecolor=PALETTE["ACCENT"], edgecolor=PALETTE["INK"], lw=0.6))
ax.text(6.6, 3.0, "σ", ha="center", va="center", color="white",
        fontsize=14, fontweight="bold")
ax.annotate("", xy=(6.0, 3), xytext=(5.2, 3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.annotate("", xy=(7.8, 3), xytext=(7.2, 3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.text(7.6, 3, "y", fontsize=12, fontweight="bold")
ax.text(4, 0.5, "y = σ(Σwᵢxᵢ + b)", ha="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# (b) A layer
ax = axes[1]
ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(b) 一层 = 多个神经元并行",
             fontsize=11, fontweight="bold")
# 3 inputs
for i, y in enumerate([4.5, 3.0, 1.5]):
    ax.add_patch(Circle((1.5, y), 0.3, facecolor=PALETTE["WAVE2"],
                        edgecolor=PALETTE["INK"], lw=0.6))
    ax.text(1.5, y, f"x{i+1}", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
# 4 hidden neurons
for j, y in enumerate([5.0, 3.7, 2.4, 1.0]):
    ax.add_patch(Circle((5.5, y), 0.4, facecolor=PALETTE["PRIMARY"],
                        edgecolor=PALETTE["INK"], lw=0.6))
    ax.text(5.5, y, f"h{j+1}", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
    # connect from all inputs
    for yi in [4.5, 3.0, 1.5]:
        ax.plot([1.8, 5.1], [yi, y], color=PALETTE["MUTED"], lw=0.4, alpha=0.6)
ax.text(4, 0.3, "h = σ(W x + b)   W 形状: [4×3]",
        ha="center", fontsize=10, fontweight="bold", color=PALETTE["INK"])

# (c) MLP - multi layer
ax = axes[2]
ax.set_xlim(0, 9); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(c) MLP = 多层堆叠",
             fontsize=11, fontweight="bold")
layers = [(1.2, 3, [4.5, 3, 1.5]),
          (3.4, 4, [5, 3.7, 2.4, 1]),
          (5.6, 4, [5, 3.7, 2.4, 1]),
          (7.8, 2, [3.7, 2.4])]
colors_l = [PALETTE["WAVE2"], PALETTE["PRIMARY"], PALETTE["PRIMARY"], PALETTE["ACCENT"]]
prev_ys = None
for (x, nu, ys), col in zip(layers, colors_l):
    for y in ys:
        ax.add_patch(Circle((x, y), 0.28, facecolor=col,
                            edgecolor=PALETTE["INK"], lw=0.5))
    if prev_ys is not None:
        prev_x = x - 2.2
        for py in prev_ys:
            for cy in ys:
                ax.plot([prev_x + 0.28, x - 0.28], [py, cy],
                        color=PALETTE["MUTED"], lw=0.3, alpha=0.4)
    prev_ys = ys
labels = ["Input\n(d=3)", "Hidden 1\n(d=4)", "Hidden 2\n(d=4)", "Output\n(d=2)"]
for (x, _, _), l in zip(layers, labels):
    ax.text(x, 0.3, l, ha="center", fontsize=8,
            color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 5.1 | 神经网络的层级构造：神经元 → 层 → MLP",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_5_1_mlp")
print("saved fig_5_1_mlp")
