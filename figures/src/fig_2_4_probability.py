"""Fig 2.4 — 概率分布家族 + 参数对密度形状的影响."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))

# (1) Bernoulli / Binomial
ax = axes[0, 0]
ks = np.arange(0, 21)
for n, p, col in [(20, 0.3, PALETTE["WAVE2"]),
                   (20, 0.5, PALETTE["PRIMARY"]),
                   (20, 0.75, PALETTE["ACCENT"])]:
    pmf = stats.binom.pmf(ks, n, p)
    ax.bar(ks + (p - 0.5) * 1.6, pmf, width=0.4, alpha=0.85,
           color=col, label=f"n={n}, p={p}")
ax.set_title("Binomial 二项分布 (离散)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("成功次数 k")
ax.set_ylabel("P(K=k)")
ax.legend(fontsize=8)

# (2) Gaussian
ax = axes[0, 1]
x = np.linspace(-6, 6, 400)
for mu, sigma, col in [(0, 1, PALETTE["WAVE2"]),
                        (0, 2, PALETTE["PRIMARY"]),
                        (1.5, 0.5, PALETTE["ACCENT"])]:
    ax.plot(x, stats.norm.pdf(x, mu, sigma), color=col, lw=2,
            label=f"μ={mu}, σ={sigma}")
    ax.fill_between(x, 0, stats.norm.pdf(x, mu, sigma), alpha=0.18, color=col)
ax.set_title("Gaussian / Normal (连续)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("x")
ax.set_ylabel("p(x)")
ax.legend(fontsize=8)

# (3) Exponential
ax = axes[0, 2]
x = np.linspace(0, 6, 400)
for lam, col in [(0.5, PALETTE["WAVE2"]),
                  (1.0, PALETTE["PRIMARY"]),
                  (2.0, PALETTE["ACCENT"])]:
    ax.plot(x, stats.expon.pdf(x, scale=1/lam), color=col, lw=2,
            label=f"λ={lam}")
    ax.fill_between(x, 0, stats.expon.pdf(x, scale=1/lam), alpha=0.18, color=col)
ax.set_title("Exponential 指数分布", fontsize=10.5, fontweight="bold")
ax.set_xlabel("x")
ax.set_ylabel("p(x)")
ax.legend(fontsize=8)

# (4) Categorical / Multinomial (LLM softmax output is this)
ax = axes[1, 0]
classes = ["cat", "dog", "fish", "bird", "rat"]
probs1 = [0.6, 0.2, 0.1, 0.06, 0.04]
probs2 = [0.25, 0.25, 0.2, 0.18, 0.12]
x = np.arange(len(classes))
ax.bar(x - 0.2, probs1, width=0.4, color=PALETTE["PRIMARY"],
       label="sharp (低熵, T 小)")
ax.bar(x + 0.2, probs2, width=0.4, color=PALETTE["ACCENT"],
       label="flat (高熵, T 大)")
ax.set_xticks(x)
ax.set_xticklabels(classes, fontsize=9)
ax.set_title("Categorical 类别分布\n(LLM 输出 = softmax)",
             fontsize=10.5, fontweight="bold")
ax.set_ylabel("P(class)")
ax.legend(fontsize=8)

# (5) Beta (conjugate of Binomial, used in RLHF reward)
ax = axes[1, 1]
x = np.linspace(0, 1, 400)
for a, b, col in [(0.5, 0.5, PALETTE["WAVE2"]),
                   (2, 5, PALETTE["PRIMARY"]),
                   (5, 2, PALETTE["ACCENT"]),
                   (8, 8, PALETTE["SUCCESS"])]:
    ax.plot(x, stats.beta.pdf(x, a, b), color=col, lw=2,
            label=f"α={a}, β={b}")
ax.set_title("Beta (用于贝叶斯先验)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("x ∈ [0,1]")
ax.set_ylabel("p(x)")
ax.legend(fontsize=8, ncol=2)
ax.set_ylim(0, 4)

# (6) Multivariate Gaussian contours (used in VAE)
ax = axes[1, 2]
xs = np.linspace(-3, 3, 100)
ys = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(xs, ys)
pos = np.dstack((X, Y))
# isotropic
rv1 = stats.multivariate_normal([0, 0], [[1, 0], [0, 1]])
ax.contour(X, Y, rv1.pdf(pos), levels=4, colors=[PALETTE["WAVE2"]],
           linewidths=1.2)
# correlated
rv2 = stats.multivariate_normal([1, -0.5], [[1, 0.7], [0.7, 1]])
ax.contour(X, Y, rv2.pdf(pos), levels=4, colors=[PALETTE["ACCENT"]],
           linewidths=1.2)
ax.set_title("Multivariate Gaussian", fontsize=10.5, fontweight="bold")
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")
ax.set_aspect("equal")
ax.text(-2.7, 2.5, "蓝: 各向同性\nμ=0, Σ=I",
        fontsize=8, color=PALETTE["WAVE2"], fontweight="bold")
ax.text(0.3, -2.7, "橙: 相关 ρ=0.7",
        fontsize=8, color=PALETTE["ACCENT"], fontweight="bold")
ax.grid(True, color=PALETTE["GRID"], alpha=0.5, lw=0.3)

fig.suptitle("Fig 2.4 | 大模型时代必备的 6 类概率分布",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_2_4_probability")
print("saved fig_2_4_probability")
