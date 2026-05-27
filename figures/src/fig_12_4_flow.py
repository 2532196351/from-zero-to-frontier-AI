"""Fig 12.4 — Normalizing Flow 可逆变换链 + 数据/潜空间映射."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# Panel (a): Flow chain visualization
ax = axes[0]
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")

# Source distribution z
ax.add_patch(FancyBboxPatch((0.3, 2.5), 1.6, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], alpha=0.92,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(1.1, 3.5, "z ~ N(0,I)", ha="center", va="center",
        fontsize=11, fontweight="bold", color="white")
ax.text(1.1, 3.0, "简单", ha="center", va="center",
        fontsize=9, color="white", style="italic")

# K invertible layers
layer_x = [2.6, 4.6, 6.6, 8.6]
layer_names = ["f₁ (Affine\nCoupling)", "f₂", "f₃", "f_K"]
for x, name in zip(layer_x, layer_names):
    ax.add_patch(FancyBboxPatch((x, 2.5), 1.5, 1.5,
                  boxstyle="round,pad=0.04,rounding_size=0.1",
                  facecolor=PALETTE["PRIMARY"], alpha=0.92,
                  edgecolor=PALETTE["INK"], linewidth=0.8))
    ax.text(x + 0.75, 3.5, name, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white")
    ax.text(x + 0.75, 2.85, "可逆", ha="center", va="center",
            fontsize=8, color="white", style="italic")

# Target x
ax.add_patch(FancyBboxPatch((10.3, 2.5), 1.5, 1.5,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], alpha=0.92,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(11.05, 3.5, "x", ha="center", va="center",
        fontsize=14, fontweight="bold", color="white")
ax.text(11.05, 3.0, "复杂", ha="center", va="center",
        fontsize=9, color="white", style="italic")

# Forward arrows
for x1, x2 in zip([1.9, 4.1, 6.1, 8.1, 10.1], [2.6, 4.6, 6.6, 8.6, 10.3]):
    ax.annotate("", xy=(x2, 3.7), xytext=(x1, 3.7),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["PRIMARY"], lw=1.2))

# Reverse arrows (dashed)
for x1, x2 in zip([2.6, 4.6, 6.6, 8.6, 10.3], [1.9, 4.1, 6.1, 8.1, 10.1]):
    ax.annotate("", xy=(x2, 2.8), xytext=(x1, 2.8),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"],
                                lw=1.2, ls=(0, (3, 2))))

# Labels for directions
ax.text(6, 4.4, "生成方向：z → x  (forward)",
        ha="center", va="center", fontsize=10,
        color=PALETTE["PRIMARY"], fontweight="bold")
ax.text(6, 2.2, "似然计算：x → z  (reverse, change of variables)",
        ha="center", va="center", fontsize=10,
        color=PALETTE["ACCENT"], fontweight="bold")

ax.text(0.5, 5.7, "(a) Flow = 一串可逆变换的复合",
        ha="left", va="bottom", fontsize=11, fontweight="bold",
        color=PALETTE["INK"])

# Bottom: log-likelihood formula
ax.text(6, 1.0,
        r"$\log p_X(x) = \log p_Z(z) + \sum_{k=1}^{K} \log\left|\det \frac{\partial f_k^{-1}}{\partial h_k}\right|$",
        ha="center", va="center", fontsize=11,
        color=PALETTE["INK"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_THM"],
                  edgecolor=PALETTE["INK"], linewidth=0.5))

# Panel (b): mapping visualization
ax = axes[1]
np.random.seed(7)
# z ~ Gaussian
z_samples = np.random.randn(800, 2)
# Apply "moon-shape" transformation as visualization
def moon(z):
    x1, x2 = z[:, 0], z[:, 1]
    new_x1 = x1 + 1.5 * np.sin(x2 * 0.7) + 1.0
    new_x2 = x2 * 1.3
    return np.stack([new_x1, new_x2], axis=1)

x_samples = moon(z_samples)

ax.scatter(z_samples[:, 0], z_samples[:, 1],
           c=PALETTE["WAVE2"], s=8, alpha=0.5, label="z (latent ~ N(0,I))")
ax.scatter(x_samples[:, 0], x_samples[:, 1],
           c=PALETTE["ACCENT"], s=8, alpha=0.5, label="x (data, after flow)")
ax.legend(loc="upper left", fontsize=9)
ax.set_xlabel("dim 1")
ax.set_ylabel("dim 2")
ax.set_title("(b) Flow 把简单 z 映射到复杂 x，可双向",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.set_aspect("equal")
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 12.4 | Normalizing Flow：可逆 + 雅可比行列式 = 精确似然",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_12_4_flow")
print("saved fig_12_4_flow")
