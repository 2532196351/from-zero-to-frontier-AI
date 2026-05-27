"""Fig 4.3 — 决策树 + 随机森林 + 梯度提升的层级关系."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

# Panel (a): single decision tree
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(a) 决策树 (Decision Tree)\n单棵 → 易过拟合",
             fontsize=11, fontweight="bold", color=PALETTE["PRIMARY"])

def node(x, y, txt, col=PALETTE["PRIMARY"]):
    ax.add_patch(Circle((x, y), 0.45, facecolor=col,
                        edgecolor=PALETTE["INK"], lw=0.6))
    ax.text(x, y, txt, ha="center", va="center", color="white",
            fontsize=7.5, fontweight="bold")

node(5, 7, "x₁>3?")
node(3, 5, "x₂>2?")
node(7, 5, "x₃>1?")
node(2, 3, "A"); node(4, 3, "B")
node(6, 3, "B"); node(8, 3, "C")
for a, b in [((5,6.55),(3,5.45)), ((5,6.55),(7,5.45)),
             ((3,4.55),(2,3.45)), ((3,4.55),(4,3.45)),
             ((7,4.55),(6,3.45)), ((7,4.55),(8,3.45))]:
    ax.plot([a[0], b[0]], [a[1], b[1]], color=PALETTE["MUTED"], lw=0.7)
ax.text(5, 1.5, "纯单棵 → 高方差\n小数据扰动 → 完全不同的树",
        ha="center", fontsize=8.5, color=PALETTE["WARN"], style="italic")

# Panel (b): random forest (bagging)
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(b) 随机森林 (Bagging)\n并行多棵 → 投票",
             fontsize=11, fontweight="bold", color=PALETTE["WAVE3"])

# 3 trees side by side
tree_xs = [2, 5, 8]
for tx in tree_xs:
    for level in range(3):
        for branch in range(level + 1):
            x = tx + (branch - level/2) * 0.7
            y = 6.5 - level * 1.3
            ax.add_patch(Circle((x, y), 0.25, facecolor=PALETTE["WAVE3"],
                                edgecolor=PALETTE["INK"], lw=0.4, alpha=0.85))
            if level > 0:
                px = tx + ((branch - level/2 + 0.5) if branch < level/2 else (branch - level/2 - 0.5)) * 0.7
                py = y + 1.3
                ax.plot([x, tx], [y+0.25, py-0.25], color=PALETTE["MUTED"], lw=0.3, alpha=0.5)
    ax.text(tx, 1.7, f"Tree {tree_xs.index(tx)+1}", ha="center", fontsize=9,
            color=PALETTE["INK"], fontweight="bold")

ax.text(5, 0.7, "Majority Vote → 降方差",
        ha="center", fontsize=10, color=PALETTE["WAVE3"], fontweight="bold")

# Panel (c): boosting (sequential)
ax = axes[2]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(c) 梯度提升 (XGBoost/LightGBM)\n串行多棵 → 残差拟合",
             fontsize=11, fontweight="bold", color=PALETTE["ACCENT"])

for i, x in enumerate([1.5, 4.5, 7.5]):
    # small stump-like tree
    ax.add_patch(Circle((x, 6), 0.45, facecolor=PALETTE["ACCENT"],
                        edgecolor=PALETTE["INK"], lw=0.6, alpha=0.92))
    ax.text(x, 6, f"Tree {i+1}", ha="center", va="center", color="white",
            fontsize=8, fontweight="bold")
    ax.text(x, 5.0, f"拟合\n残差 r_{i+1}", ha="center", fontsize=8,
            color=PALETTE["INK"], style="italic")
    if i < 2:
        ax.annotate("", xy=(x + 1.4, 6), xytext=(x + 0.5, 6),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Final sum
ax.text(5, 2.5,
        "ŷ = γ₁·Tree₁ + γ₂·Tree₂ + γ₃·Tree₃ + …\n每棵树拟合前面树的残差",
        ha="center", fontsize=9.5, color=PALETTE["ACCENT"], fontweight="bold")
ax.text(5, 0.9,
        "Sequential → 降偏差 (vs bagging 降方差)",
        ha="center", fontsize=9, color=PALETTE["ACCENT"], style="italic")

fig.suptitle("Fig 4.3 | 树模型三件套：单棵决策树 → Bagging 降方差 → Boosting 降偏差",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_4_3_trees")
print("saved fig_4_3_trees")
