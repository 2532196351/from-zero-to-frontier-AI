"""Fig 7.6 — Scaling Laws: Kaplan 2020 vs Chinchilla 2022 最优配比."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: loss vs compute (training)
ax = axes[0]

compute = np.logspace(18, 25, 100)
# loss ~ C^(-alpha), alpha ~ 0.05
loss = 2.5 * (compute / 1e21) ** -0.05 + 1.2

ax.loglog(compute, loss, color=PALETTE["PRIMARY"], lw=2,
          label="L(C) = (C/C₀)^(-α)")

# scatter some "real" model checkpoints
np.random.seed(42)
N = 30
c_pts = np.logspace(18.5, 24.5, N)
l_pts = 2.5 * (c_pts / 1e21) ** -0.05 + 1.2 + np.random.randn(N) * 0.04
ax.scatter(c_pts, l_pts, color=PALETTE["WAVE2"], s=20,
           alpha=0.7, label="模型实验点")

# annotate famous models
models = [
    (4e22, 1.8, "GPT-3 (175B)"),
    (5.7e23, 1.55, "Chinchilla\n(70B, 1.4T toks)"),
    (1.7e25, 1.3, "GPT-4 类\n(估算)"),
]
for c, l, name in models:
    ax.scatter([c], [l], color=PALETTE["ACCENT"], s=80, zorder=5,
               edgecolors=PALETTE["INK"], linewidths=0.8)
    ax.annotate(name, xy=(c, l), xytext=(c, l*1.15),
                ha="center", fontsize=8, color=PALETTE["ACCENT"],
                fontweight="bold")

ax.set_xlabel("训练算力 C (FLOPs)")
ax.set_ylabel("Cross-Entropy Loss (test)")
ax.set_title("(a) 损失随算力的幂律下降", fontsize=11)
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, which="both", color=PALETTE["GRID"], alpha=0.5, lw=0.3)

# Right: parameters vs tokens, Kaplan vs Chinchilla
ax = axes[1]

params = np.logspace(8, 12, 100)
# Kaplan: N ∝ C^0.73, D ∝ C^0.27, so D/N ~ small (under-train)
kaplan_tokens = 1.7 * params ** 1.0  # ratio ~ 1.7 (too low)
# Chinchilla: N ∝ C^0.5, D ∝ C^0.5, so D/N = 20 (optimal)
chinchilla_tokens = 20 * params

ax.loglog(params, kaplan_tokens, color=PALETTE["WAVE2"], lw=2,
          label="Kaplan (2020): tokens ≈ 1.7 × params")
ax.loglog(params, chinchilla_tokens, color=PALETTE["ACCENT"], lw=2,
          label="Chinchilla (2022): tokens ≈ 20 × params")

# real models marked
models2 = [
    (175e9, 300e9, "GPT-3"),
    (175e9, 175e9 * 1.7, ""),
    (70e9, 1.4e12, "Chinchilla"),
    (540e9, 780e9, "PaLM"),
    (70e9, 2e12, "Llama-2"),
]
for p, t, name in models2:
    ax.scatter([p], [t], s=70, edgecolors=PALETTE["INK"],
               facecolor=PALETTE["PRIMARY"], linewidths=0.8, zorder=5)
    if name:
        ax.annotate(name, xy=(p, t), xytext=(p*1.5, t*1.2),
                    fontsize=8.5, color=PALETTE["INK"], fontweight="bold")

ax.set_xlabel("模型参数量 N")
ax.set_ylabel("训练数据量 D (tokens)")
ax.set_title("(b) Kaplan vs Chinchilla 的最优 D/N 配比", fontsize=11)
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, which="both", color=PALETTE["GRID"], alpha=0.5, lw=0.3)

fig.suptitle("Fig 7.6 | Scaling Laws：算力分配的两次范式更替",
             fontsize=12, fontweight="bold", color=PALETTE["INK"],
             y=1.01)
plt.tight_layout()
save_pub(fig, "fig_7_6_scaling_laws")
print("saved fig_7_6_scaling_laws")
