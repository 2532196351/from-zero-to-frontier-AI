"""Fig 4.6 — 偏差-方差权衡的经典 U 形图."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel a: classic U-curve
ax = axes[0]
complexity = np.linspace(0.5, 10, 100)
bias_sq = 4 / complexity  # high bias when simple
variance = 0.3 * complexity  # high variance when complex
noise = 0.5
total = bias_sq + variance + noise

ax.plot(complexity, bias_sq, color=PALETTE["PRIMARY"], lw=2.5, label="Bias² (拟合不够)")
ax.plot(complexity, variance, color=PALETTE["ACCENT"], lw=2.5, label="Variance (过拟合)")
ax.plot(complexity, total, color=PALETTE["INK"], lw=3, label="Total Test Error")
ax.axhline(noise, color=PALETTE["MUTED"], lw=1, ls="--",
           label=f"Irreducible Noise = {noise}")

opt = complexity[np.argmin(total)]
ax.axvline(opt, color=PALETTE["SUCCESS"], lw=1.5, ls=":")
ax.text(opt, 5.5, f"Optimal\nComplexity",
        ha="center", fontsize=9.5, color=PALETTE["SUCCESS"], fontweight="bold")

ax.set_xlabel("模型复杂度 (Capacity)")
ax.set_ylabel("Error")
ax.set_title("(a) 经典偏差-方差 U 形",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper center", fontsize=9)
ax.set_ylim(0, 7)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)

# Panel b: modern double descent (DL phenomenon)
ax = axes[1]
n_params = np.linspace(0.1, 10, 100)
# classical part
train = 5 / (1 + n_params)
test_classic = 5 / (1 + n_params) + 0.3 * n_params + 0.5

# interpolation threshold around n_params=3
threshold = 3
# add a spike near threshold
spike = 4 * np.exp(-((n_params - threshold)**2) / 0.05)
test_dd = np.where(n_params < threshold + 1,
                    test_classic + spike,
                    1.5 - 0.1 * (n_params - threshold))
test_dd = np.maximum(test_dd, 0.3)

ax.plot(n_params, train, color=PALETTE["WAVE2"], lw=2.5, label="Train Error")
ax.plot(n_params, test_dd, color=PALETTE["INK"], lw=3, label="Test Error")
ax.axvline(threshold, color=PALETTE["WARN"], lw=1.2, ls=":")
ax.text(threshold, 5.5, "Interpolation\nThreshold",
        ha="center", fontsize=9, color=PALETTE["WARN"], fontweight="bold")
ax.annotate("Classical regime\n(U-curve)", xy=(1.5, 4.5), fontsize=9,
            color=PALETTE["PRIMARY"], fontweight="bold")
ax.annotate("Modern regime\n(double descent)", xy=(6, 1.5), fontsize=9,
            color=PALETTE["SUCCESS"], fontweight="bold")

ax.set_xlabel("参数量 / 数据量")
ax.set_ylabel("Error")
ax.set_title("(b) 现代 Double Descent (Belkin 2019)",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, 7)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)

fig.suptitle("Fig 4.6 | 偏差-方差权衡：从 1990s U 形到 2019 double descent",
             fontsize=12, fontweight="bold", y=1.02)
fig.text(0.5, -0.02,
         "经典理论：模型越复杂越容易过拟合。现代深度学习发现：参数量远超数据量后 test error 反而下降——挑战传统统计学习理论。",
         ha="center", va="top", fontsize=9.5,
         color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_4_6_bias_variance")
print("saved fig_4_6_bias_variance")
