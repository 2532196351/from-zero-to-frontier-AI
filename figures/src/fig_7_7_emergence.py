"""Fig 7.7 — '涌现能力' 是评测指标的 artifact (Schaeffer et al. 2023 复刻)."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# X axis: model scale (log FLOPs)
scale = np.logspace(20, 25, 60)
# underlying performance: smooth sigmoid (true ability)
true_p = 1 / (1 + np.exp(-(np.log10(scale) - 22) * 2))

# Left: discontinuous metric (exact match accuracy at threshold)
ax = axes[0]
exact_match = (true_p > 0.5).astype(float)  # all-or-nothing
# add some noise / smoothing
exact_match_smooth = np.zeros_like(true_p)
for i, p in enumerate(true_p):
    # probabilistic: if your underlying p is 0.51, you "exact match" with prob 0.51 over benchmark
    exact_match_smooth[i] = max(0, (p - 0.4) / 0.2)
    exact_match_smooth[i] = min(1, exact_match_smooth[i])

ax.plot(scale, exact_match_smooth, color=PALETTE["WARN"], lw=2.5,
        marker="o", markersize=4, markevery=4)
ax.fill_between(scale, 0, exact_match_smooth, alpha=0.18, color=PALETTE["WARN"])

# annotate "emergence" jump
ax.annotate("看似 \"涌现\"", xy=(1e22, 0.5), xytext=(1.5e21, 0.85),
            fontsize=11, color=PALETTE["WARN"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.4))

ax.set_xscale("log")
ax.set_xlabel("训练算力 (FLOPs)")
ax.set_ylabel("Exact-Match 准确率（离散指标）")
ax.set_title("(a) 离散指标：看起来是突现",
             fontsize=11, color=PALETTE["WARN"], fontweight="bold")
ax.set_ylim(-0.05, 1.05)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Right: continuous metric (cross-entropy)
ax = axes[1]
ce_loss = -np.log(true_p + 0.01)  # smooth

ax.plot(scale, ce_loss, color=PALETTE["SUCCESS"], lw=2.5,
        marker="o", markersize=4, markevery=4)
ax.fill_between(scale, 0, ce_loss, alpha=0.18, color=PALETTE["SUCCESS"])

ax.annotate("实际是连续\n幂律下降",
            xy=(1e22, ce_loss[np.argmin(np.abs(scale - 1e22))]),
            xytext=(8e20, 3.5),
            fontsize=10.5, color=PALETTE["SUCCESS"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.4))

ax.set_xscale("log")
ax.set_xlabel("训练算力 (FLOPs)")
ax.set_ylabel("Cross-Entropy Loss（连续指标）")
ax.set_title("(b) 连续指标：平滑改善，无突现",
             fontsize=11, color=PALETTE["SUCCESS"], fontweight="bold")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 7.7 | 同一模型族，两种指标讲不同的故事（Schaeffer et al., NeurIPS 2023）",
             fontsize=12, fontweight="bold", color=PALETTE["INK"],
             y=1.02)

# bottom caption
fig.text(0.5, -0.02,
         "结论：很多被报道的 \"涌现能力\" 是评测指标的非线性造成的 artifact，并非真正的相变。\n"
         "不否认大模型确有强能力，但要小心 \"在某规模突然出现\" 的表述。",
         ha="center", va="top", fontsize=9.5,
         color=PALETTE["INK"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_7_7_emergence")
print("saved fig_7_7_emergence")
