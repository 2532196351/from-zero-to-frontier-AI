"""Fig 12.3 — GAN minimax 训练动力学 + mode collapse 可视化."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Panel (a): G vs D minimax architecture
ax = axes[0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
ax.set_title("(a) GAN 双玩家 minimax",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

# noise z
ax.add_patch(FancyBboxPatch((0.5, 3.5), 1.4, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["MUTED"], alpha=0.85,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(1.2, 4.1, "z ~ N(0,I)", ha="center", va="center",
        fontsize=10, fontweight="bold", color="white")

# Generator
ax.add_patch(FancyBboxPatch((2.4, 3.5), 1.8, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["PRIMARY"], alpha=0.92,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(3.3, 4.1, "Generator G", ha="center", va="center",
        fontsize=10, fontweight="bold", color="white")

# fake x
ax.text(5, 4.1, "G(z) = x_fake", ha="center", va="center",
        fontsize=10, color=PALETTE["ACCENT"], fontweight="bold")

# real x
ax.add_patch(FancyBboxPatch((4.0, 1.0), 2.0, 1.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["SUCCESS"], alpha=0.85,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(5.0, 1.6, "x_real ~ data", ha="center", va="center",
        fontsize=10, fontweight="bold", color="white")

# Discriminator
ax.add_patch(FancyBboxPatch((6.6, 2.5), 2.4, 2.2,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WARN"], alpha=0.92,
              edgecolor=PALETTE["INK"], linewidth=0.8))
ax.text(7.8, 3.9, "Discriminator D", ha="center", va="center",
        fontsize=10, fontweight="bold", color="white")
ax.text(7.8, 3.3, "判断 real vs fake", ha="center", va="center",
        fontsize=8.5, color="white", style="italic")
ax.text(7.8, 2.8, "输出 ∈ [0,1]", ha="center", va="center",
        fontsize=8.5, color="white")

# arrows
ax.annotate("", xy=(2.4, 4.1), xytext=(1.9, 4.1),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))
ax.annotate("", xy=(6.6, 4.0), xytext=(4.2, 4.1),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.2))
ax.annotate("", xy=(6.6, 3.0), xytext=(6.0, 1.7),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.2))

# Minimax objective
ax.text(5, 0.3,
        r"$\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$",
        ha="center", va="center", fontsize=10,
        color=PALETTE["INK"], fontweight="bold")

# Panel (b): Training dynamics
ax = axes[1]
np.random.seed(2)
T = 200
t = np.arange(T)
# D loss decays + oscillates
D_loss = 0.5 + 0.4 * np.exp(-t / 70) + 0.05 * np.sin(t / 4) + 0.02 * np.random.randn(T)
# G loss oscillates around 1 then converges
G_loss = 1.0 + 0.3 * np.cos(t / 8) * np.exp(-t/120) + 0.03 * np.random.randn(T)
# Equilibrium dashed line
ax.plot(t, D_loss, color=PALETTE["WARN"], lw=1.8, label="D loss (判别器)")
ax.plot(t, G_loss, color=PALETTE["PRIMARY"], lw=1.8, label="G loss (生成器)")
ax.axhline(np.log(2), color=PALETTE["SUCCESS"], lw=1, ls="--",
           label=f"Nash 均衡 log(2)≈0.69")
ax.set_xlabel("训练步")
ax.set_ylabel("Loss")
ax.set_title("(b) GAN 训练动力学：D/G 轮流走步",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.legend(loc="upper right", fontsize=8.5)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Panel (c): Mode collapse
ax = axes[2]
# True data: 8 modes around circle
n_modes = 8
true_x, true_y = [], []
for k in range(n_modes):
    angle = 2 * np.pi * k / n_modes
    cx, cy = 2 * np.cos(angle), 2 * np.sin(angle)
    for _ in range(100):
        true_x.append(cx + 0.15 * np.random.randn())
        true_y.append(cy + 0.15 * np.random.randn())

# GAN samples - mode collapse to 2-3 modes
gan_x, gan_y = [], []
for k in [0, 3]:  # only modes 0 and 3
    angle = 2 * np.pi * k / n_modes
    cx, cy = 2 * np.cos(angle), 2 * np.sin(angle)
    for _ in range(400):
        gan_x.append(cx + 0.18 * np.random.randn())
        gan_y.append(cy + 0.18 * np.random.randn())

ax.scatter(true_x, true_y, c=PALETTE["SUCCESS"], s=8, alpha=0.4,
           label="真实数据 (8 modes)", edgecolors="none")
ax.scatter(gan_x, gan_y, c=PALETTE["WARN"], s=8, alpha=0.5,
           label="GAN 样本 (mode collapse)", edgecolors="none")
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_aspect("equal")
ax.set_title("(c) Mode Collapse：GAN 只覆盖部分模态",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.legend(loc="upper right", fontsize=8.5)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")

fig.suptitle("Fig 12.3 | GAN：minimax 美丽，训练痛苦，mode collapse 是顽疾",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.02)
plt.tight_layout()
save_pub(fig, "fig_12_3_gan")
print("saved fig_12_3_gan")
