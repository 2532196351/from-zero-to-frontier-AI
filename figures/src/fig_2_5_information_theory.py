"""Fig 2.5 — 信息论符号关系图：H(X), H(Y|X), I(X;Y), D_KL."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

# Panel (a): Venn diagram for H(X), H(Y), I(X;Y), H(X|Y), H(Y|X)
ax = axes[0]
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-1.8, 1.8)
ax.set_aspect("equal")
ax.axis("off")

# Two overlapping circles
c1 = Circle((-0.55, 0), 1.1, facecolor=PALETTE["WAVE2"], alpha=0.45,
            edgecolor=PALETTE["WAVE2"], linewidth=1.5)
c2 = Circle((0.55, 0), 1.1, facecolor=PALETTE["ACCENT"], alpha=0.45,
            edgecolor=PALETTE["ACCENT"], linewidth=1.5)
ax.add_patch(c1)
ax.add_patch(c2)

ax.text(-1.1, 0, "H(X|Y)", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.text(1.1, 0, "H(Y|X)", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.text(0, 0, "I(X;Y)", ha="center", va="center",
        fontsize=12, fontweight="bold", color="white")

# labels above circles
ax.text(-0.55, 1.35, "H(X)", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["WAVE2"])
ax.text(0.55, 1.35, "H(Y)", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["ACCENT"])

# title and identities
ax.set_title("(a) 熵的 Venn 图\nH(X,Y) = H(X) + H(Y) − I(X;Y)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.text(0, -1.55,
        "• I(X;Y) = 互信息 (X、Y 共享的信息)\n"
        "• H(X|Y) = 给定 Y 后 X 仍剩的不确定性\n"
        "• I(X;Y) = 0 ⇔ X ⊥ Y (互相独立)",
        ha="center", va="top", fontsize=8.5,
        color=PALETTE["MUTED"], style="italic")

# Panel (b): KL divergence visualization
ax = axes[1]
x = np.linspace(-5, 5, 400)
# True distribution p
mu_p, sigma_p = 0, 1
p = (1 / (np.sqrt(2*np.pi)*sigma_p)) * np.exp(-(x-mu_p)**2 / (2*sigma_p**2))
# Approximation q
mu_q, sigma_q = 1.2, 1.5
q = (1 / (np.sqrt(2*np.pi)*sigma_q)) * np.exp(-(x-mu_q)**2 / (2*sigma_q**2))

ax.plot(x, p, color=PALETTE["PRIMARY"], lw=2.5,
        label=r"$p(x)$ 真分布")
ax.plot(x, q, color=PALETTE["ACCENT"], lw=2.5,
        label=r"$q(x)$ 近似")
ax.fill_between(x, 0, p, alpha=0.18, color=PALETTE["PRIMARY"])
ax.fill_between(x, 0, q, alpha=0.18, color=PALETTE["ACCENT"])

# shade KL "gap"
ax.fill_between(x, np.minimum(p, q), np.maximum(p, q),
                color=PALETTE["WARN"], alpha=0.3,
                label=r"$D_{KL}(p\|q)$ 的视觉差")

ax.set_title("(b) KL 散度 = 用 q 编码 p 的额外比特",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.set_xlabel("x")
ax.set_ylabel("density")
ax.legend(loc="upper right", fontsize=9)

# Annotation about formula
ax.text(-4.7, 0.36,
        r"$D_{KL}(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)} \geq 0$",
        fontsize=10, color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_THM"],
                  edgecolor=PALETTE["INK"], linewidth=0.5))

# Asymmetry note
ax.text(-4.7, 0.08,
        r"注意 不对称: $D_{KL}(p\|q) \neq D_{KL}(q\|p)$",
        fontsize=8.5, color=PALETTE["WARN"],
        style="italic", fontweight="bold")

fig.suptitle("Fig 2.5 | 信息论的 4 个核心量及其几何关系",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.02)
plt.tight_layout()
save_pub(fig, "fig_2_5_information_theory")
print("saved fig_2_5_information_theory")
