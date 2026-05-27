"""Fig 3.4 — 平坦极小值 vs 尖锐极小值的泛化差异."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

# Panel a: 1D loss landscape with two minima
ax = axes[0]
x = np.linspace(-4, 4, 1000)
# flat minimum centered at -1.5
flat = 0.5 * np.exp(-((x + 1.5)**2 / 4))  # wide bowl
flat_loss = -flat
# sharp minimum centered at +1.5
sharp = 1.2 * np.exp(-((x - 1.5)**2 / 0.15))  # narrow deep
sharp_loss = -sharp
total = flat_loss + sharp_loss + 0.5

ax.plot(x, total, color=PALETTE["INK"], lw=2)
ax.fill_between(x, total, total.max() + 0.1, color=PALETTE["WAVE2"], alpha=0.15)

# Mark minima
ax.scatter([-1.5], [total[np.argmin(np.abs(x + 1.5))]], color=PALETTE["SUCCESS"],
           s=180, edgecolors=PALETTE["INK"], lw=1, zorder=5, label="Flat minimum")
ax.scatter([1.5], [total[np.argmin(np.abs(x - 1.5))]], color=PALETTE["WARN"],
           s=180, edgecolors=PALETTE["INK"], lw=1, zorder=5, label="Sharp minimum")

# Train vs test loss shift (the key insight)
shift = 0.4
test_total = flat_loss + (-1.2 * np.exp(-((x - 1.5 - shift)**2 / 0.15))) + 0.5
ax.plot(x, test_total, color=PALETTE["ACCENT"], lw=1.5, ls="--",
        alpha=0.7, label="Test loss (shift by ε)")

ax.set_xlabel("参数 θ")
ax.set_ylabel("Loss")
ax.set_title("(a) Flat vs Sharp Minima：Test 时的鲁棒性差异",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(-1.0, 0.7)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)

# Panel b: takeaway
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")

ax.text(5, 5.5, "Hochreiter & Schmidhuber (1997)\nKeskar et al. (2017) 假说",
        ha="center", va="center", fontsize=10.5,
        fontweight="bold", color=PALETTE["INK"])

ax.add_patch(FancyBboxPatch((0.3, 3.4), 4.4, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["BOX_INTU"],
              edgecolor=PALETTE["SUCCESS"], lw=1))
ax.text(2.5, 4.45, "Flat (平坦)", ha="center", fontsize=11,
        fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(2.5, 3.85, "Hessian 特征值小\nTest 时即使分布偏移仍鲁棒\nSGD + 大 batch noise 偏好",
        ha="center", va="center", fontsize=8.5, color=PALETTE["INK"])

ax.add_patch(FancyBboxPatch((5.3, 3.4), 4.4, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["BOX_WARN"],
              edgecolor=PALETTE["WARN"], lw=1))
ax.text(7.5, 4.45, "Sharp (尖锐)", ha="center", fontsize=11,
        fontweight="bold", color=PALETTE["WARN"])
ax.text(7.5, 3.85, "Hessian 特征值大\nTest 时小偏移就崩\n大 batch + 大 lr 容易陷入",
        ha="center", va="center", fontsize=8.5, color=PALETTE["INK"])

ax.text(5, 1.5,
        "▎实践含义：\n小 batch SGD 的'噪声' 是一种隐式正则化 → 偏好 flat minima → 泛化更好\n(这是大 batch 训练泛化变差的一种解释)",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.35",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

fig.suptitle("Fig 3.4 | 为什么 SGD 比 GD 泛化好？平坦极小值假说",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_3_4_flat_sharp")
print("saved fig_3_4_flat_sharp")
