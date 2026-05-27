"""Fig 12.2 — VAE encoder-decoder 结构 + ELBO 分解."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8),
                          gridspec_kw={"width_ratios": [1.4, 1]})

# Panel (a): VAE architecture
ax = axes[0]
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")

# Input x
ax.add_patch(FancyBboxPatch((0.3, 2.5), 1.4, 1.4,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], edgecolor=PALETTE["INK"],
              linewidth=0.8, alpha=0.92))
ax.text(1.0, 3.5, "x", ha="center", va="center",
        fontsize=18, fontweight="bold", color="white")
ax.text(1.0, 3.0, "input", ha="center", va="center",
        fontsize=8, color="white", style="italic")

# Encoder
ax.add_patch(FancyBboxPatch((2.3, 2.2), 1.8, 2.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["PRIMARY"], edgecolor=PALETTE["INK"],
              linewidth=0.8, alpha=0.92))
ax.text(3.2, 3.5, "Encoder", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="white")
ax.text(3.2, 3.05, r"$q_\phi(z|x)$", ha="center", va="center",
        fontsize=10, color="white", fontstyle="italic")
ax.text(3.2, 2.55, "→ μ, σ", ha="center", va="center",
        fontsize=9, color="white")

# Latent z (with reparam trick)
ax.add_patch(Ellipse((5.5, 3.2), 1.8, 1.6,
              facecolor=PALETTE["BOX_DIVE"],
              edgecolor=PALETTE["INK"], linewidth=1, alpha=0.9))
ax.text(5.5, 3.5, "z ~ N(μ,σ²)",
        ha="center", va="center", fontsize=10.5,
        fontweight="bold", color=PALETTE["INK"])
ax.text(5.5, 3.0, "(reparametrize:\nz = μ + σ·ε)",
        ha="center", va="center", fontsize=8,
        color=PALETTE["MUTED"], style="italic")

# Decoder
ax.add_patch(FancyBboxPatch((7.3, 2.2), 1.8, 2.0,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["ACCENT"], edgecolor=PALETTE["INK"],
              linewidth=0.8, alpha=0.92))
ax.text(8.2, 3.5, "Decoder", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="white")
ax.text(8.2, 3.05, r"$p_\theta(x|z)$", ha="center", va="center",
        fontsize=10, color="white", fontstyle="italic")

# Output x_hat
ax.add_patch(FancyBboxPatch((9.7, 2.5), 1.6, 1.4,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["WAVE2"], edgecolor=PALETTE["INK"],
              linewidth=0.8, alpha=0.92))
ax.text(10.5, 3.5, "x̂", ha="center", va="center",
        fontsize=18, fontweight="bold", color="white")
ax.text(10.5, 3.0, "reconstruction", ha="center", va="center",
        fontsize=8, color="white", style="italic")

# Arrows
for x_a, x_b in [(1.7, 2.3), (4.1, 4.7), (6.4, 7.3), (9.1, 9.7)]:
    arr = FancyArrowPatch((x_a, 3.2), (x_b, 3.2),
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["INK"], linewidth=1.2)
    ax.add_patch(arr)

# Reconstruction loss arrow (between x and x_hat)
ax.annotate("", xy=(10.5, 1.6), xytext=(1.0, 1.6),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["SUCCESS"],
                            lw=1.2, ls="--"))
ax.text(5.7, 1.3, "重建损失 -log p(x|z)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["SUCCESS"], fontweight="bold", style="italic")

# KL pressure on z
ax.text(5.5, 4.7, "KL(q(z|x) ‖ p(z))\n← 把 z 拉向 N(0, I)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["WARN"], fontweight="bold", style="italic")

ax.set_title("(a) VAE 架构：z 是 'language of underlying factors'",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

# Panel (b): ELBO decomposition
ax = axes[1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")

ax.text(5, 5.5, "ELBO (Evidence Lower BOund)",
        ha="center", va="center", fontsize=12,
        fontweight="bold", color=PALETTE["INK"])

# Big equation
ax.text(5, 4.5,
        r"$\log p(x) \geq \mathbb{E}_q[\log p(x|z)] - D_{KL}(q(z|x)\,\|\,p(z))$",
        ha="center", va="center", fontsize=12,
        color=PALETTE["INK"])

# Two terms boxed
ax.add_patch(FancyBboxPatch((0.5, 2.6), 4.0, 1.3,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["BOX_INTU"],
              edgecolor=PALETTE["SUCCESS"], linewidth=1.2))
ax.text(2.5, 3.5, "重建项 (Reconstruction)",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(2.5, 3.0, "强制 decoder 还原 x", ha="center", va="center",
        fontsize=8.5, color=PALETTE["INK"], style="italic")

ax.add_patch(FancyBboxPatch((5.5, 2.6), 4.0, 1.3,
              boxstyle="round,pad=0.04,rounding_size=0.1",
              facecolor=PALETTE["BOX_WARN"],
              edgecolor=PALETTE["WARN"], linewidth=1.2))
ax.text(7.5, 3.5, "正则项 (KL)",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["WARN"])
ax.text(7.5, 3.0, "强制 z 接近先验 N(0,I)", ha="center", va="center",
        fontsize=8.5, color=PALETTE["INK"], style="italic")

# Trade-off
ax.text(5, 1.5,
        "调 β (β-VAE) 控制两者权衡:\nβ↑ → disentangled 但样本糊;  β↓ → 样本清晰但 z 失去结构",
        ha="center", va="center", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

ax.set_title("(b) ELBO = 重建项 − KL 正则",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

fig.suptitle("Fig 12.2 | VAE: 通过 ELBO 学习 'x 的低维潜空间'",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_12_2_vae")
print("saved fig_12_2_vae")
