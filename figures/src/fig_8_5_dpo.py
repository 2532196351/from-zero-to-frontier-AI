"""Fig 8.5 — DPO 损失推导：从 RLHF 等价到一个分类损失."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8),
                          gridspec_kw={"width_ratios": [1.3, 1]})

# Panel (a): RLHF vs DPO comparison
ax = axes[0]
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")

# RLHF stack (left)
ax.text(2.5, 6.7, "RLHF (PPO)", ha="center", fontsize=12,
        fontweight="bold", color=PALETTE["PRIMARY"])

rlhf_boxes = [
    (0.8, 5.4, "1. 训练 RM (Reward Model)", PALETTE["WAVE3"]),
    (0.8, 4.4, "2. 用 RM 给生成打分", PALETTE["WAVE3"]),
    (0.8, 3.4, "3. PPO 优化 Policy", PALETTE["PRIMARY"]),
    (0.8, 2.4, "4. KL penalty 防漂", PALETTE["MUTED"]),
    (0.8, 1.4, "5. Value 网络辅助", PALETTE["WAVE3"]),
]
for x, y, label, col in rlhf_boxes:
    bb = FancyBboxPatch((x, y), 3.4, 0.7,
                        boxstyle="round,pad=0.03,rounding_size=0.08",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.5, alpha=0.85)
    ax.add_patch(bb)
    ax.text(x + 1.7, y + 0.35, label, ha="center", va="center",
            fontsize=9.5, color="white", fontweight="bold")

# DPO stack (right)
ax.text(8.5, 6.7, "DPO (Direct Preference Optimization)",
        ha="center", fontsize=12,
        fontweight="bold", color=PALETTE["ACCENT"])

dpo_boxes = [
    (6.8, 5.4, "1. 给偏好对 (chosen, rejected)", PALETTE["ACCENT"]),
    (6.8, 4.4, "2. 直接最大化 chosen 相对概率", PALETTE["ACCENT"]),
    (6.8, 3.4, "3. β 控制 KL 强度 (内置)", PALETTE["MUTED"]),
]
for x, y, label, col in dpo_boxes:
    bb = FancyBboxPatch((x, y), 4.4, 0.7,
                        boxstyle="round,pad=0.03,rounding_size=0.08",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.5, alpha=0.85)
    ax.add_patch(bb)
    ax.text(x + 2.2, y + 0.35, label, ha="center", va="center",
            fontsize=9.5, color="white", fontweight="bold")

# checkmark for simplicity
ax.text(9, 2.4, "✓ 无需 RM\n✓ 无需 Value 网络\n✓ 显存减半\n✓ 训练稳定",
        ha="center", va="center", fontsize=10,
        color=PALETTE["SUCCESS"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

ax.set_title("(a) RLHF (5 步) vs DPO (3 步)",
             fontsize=11.5, fontweight="bold", color=PALETTE["INK"])

# Panel (b): DPO loss function visualization
ax = axes[1]
# log-ratio space
x = np.linspace(-4, 4, 500)
# DPO loss = -log(sigmoid(β * (margin)))
beta = 1.0
loss = -np.log(1 / (1 + np.exp(-beta * x)))

ax.plot(x, loss, color=PALETTE["ACCENT"], lw=2.5)
ax.fill_between(x, 0, loss, color=PALETTE["ACCENT"], alpha=0.18)
ax.axvline(0, color=PALETTE["MUTED"], lw=0.8, ls="--", alpha=0.7)

ax.annotate("chosen 比 rejected 概率高 →\n损失 → 0",
            xy=(2.5, -np.log(1/(1+np.exp(-2.5)))),
            xytext=(0.5, 1.5),
            fontsize=9, color=PALETTE["SUCCESS"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1))

ax.annotate("rejected 比 chosen 概率高 →\n损失 → ∞",
            xy=(-2.5, -np.log(1/(1+np.exp(-(-2.5))))),
            xytext=(-3.5, 1.5),
            fontsize=9, color=PALETTE["WARN"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1))

ax.set_xlabel(r"margin = $\beta \cdot \log\frac{\pi(y_w)/\pi_{ref}(y_w)}{\pi(y_l)/\pi_{ref}(y_l)}$")
ax.set_ylabel("DPO Loss")
ax.set_title("(b) DPO 单 sample 损失曲线",
             fontsize=11.5, fontweight="bold", color=PALETTE["INK"])
ax.set_ylim(0, 4.5)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Formula at bottom
fig.text(0.5, -0.04,
         r"$L_{DPO}(\theta) = -\log \sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)$",
         ha="center", va="top", fontsize=12, color=PALETTE["INK"])

fig.suptitle("Fig 8.5 | DPO 把 RLHF 的 5 步简化为一个分类损失 (Rafailov et al., NeurIPS 2023)",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_8_5_dpo")
print("saved fig_8_5_dpo")
