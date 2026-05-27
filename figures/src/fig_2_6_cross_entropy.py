"""Fig 2.6 — 交叉熵损失曲面 (二分类) + softmax 梯度方向."""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from style import setup, PALETTE, save_pub

setup()

fig = plt.figure(figsize=(13.5, 5.5))

# Panel (a): cross-entropy loss as function of predicted probability for true class
ax1 = fig.add_subplot(1, 2, 1)
p = np.linspace(0.001, 1, 400)
# binary CE when true label = 1
ce_correct = -np.log(p)
# binary CE when true label = 0
ce_wrong = -np.log(1 - p + 0.001)

ax1.plot(p, ce_correct, color=PALETTE["SUCCESS"], lw=2.5,
         label="真标签 y=1: -log(ŷ)")
ax1.plot(p, ce_wrong, color=PALETTE["WARN"], lw=2.5,
         label="真标签 y=0: -log(1-ŷ)")
ax1.fill_between(p, 0, ce_correct, alpha=0.15, color=PALETTE["SUCCESS"])
ax1.fill_between(p, 0, ce_wrong, alpha=0.15, color=PALETTE["WARN"])

# annotate key points
ax1.axvline(0.5, color=PALETTE["MUTED"], lw=0.8, ls="--", alpha=0.6)
ax1.scatter([0.95], [-np.log(0.95)], color=PALETTE["SUCCESS"], s=80, zorder=5)
ax1.annotate("自信且对 →\nloss ≈ 0.05",
             xy=(0.95, -np.log(0.95)), xytext=(0.55, 0.6),
             fontsize=9, color=PALETTE["SUCCESS"], fontweight="bold",
             arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1))

ax1.scatter([0.05], [-np.log(0.05)], color=PALETTE["WARN"], s=80, zorder=5)
ax1.annotate("自信但错 →\nloss ≈ 3.0",
             xy=(0.05, -np.log(0.05)), xytext=(0.2, 4.5),
             fontsize=9, color=PALETTE["WARN"], fontweight="bold",
             arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1))

ax1.set_xlabel("预测概率 ŷ (true class 概率)")
ax1.set_ylabel("Cross-Entropy Loss")
ax1.set_title("(a) 交叉熵单 sample 损失：自信地错 = 重罚",
              fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax1.legend(loc="upper center", fontsize=9)
ax1.set_ylim(0, 7)
ax1.set_xlim(0, 1)

# Panel (b): 3D loss surface for 2-class softmax (z1, z2 → loss given true=1)
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
z1 = np.linspace(-4, 4, 60)
z2 = np.linspace(-4, 4, 60)
Z1, Z2 = np.meshgrid(z1, z2)
# softmax of (z1, z2)
exp1 = np.exp(Z1)
exp2 = np.exp(Z2)
p1 = exp1 / (exp1 + exp2)
# CE when true class = 1
CE = -np.log(p1 + 1e-9)

surf = ax2.plot_surface(Z1, Z2, CE, cmap="Blues_r", alpha=0.92,
                         edgecolor="none", antialiased=True)
ax2.contour(Z1, Z2, CE, zdir="z", offset=0, levels=10,
            cmap="Blues_r", alpha=0.8, linewidths=0.5)

ax2.set_xlabel("logit z₁ (true class)")
ax2.set_ylabel("logit z₂")
ax2.set_zlabel("CE loss")
ax2.set_title("(b) 二分类 softmax CE 损失曲面\n沿 (z₁ - z₂) 单调下降",
              fontsize=11, fontweight="bold", color=PALETTE["INK"], pad=10)
ax2.view_init(elev=25, azim=-50)

fig.suptitle("Fig 2.6 | 交叉熵：分类任务最自然的损失函数",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.02)
plt.tight_layout()
save_pub(fig, "fig_2_6_cross_entropy")
print("saved fig_2_6_cross_entropy")
