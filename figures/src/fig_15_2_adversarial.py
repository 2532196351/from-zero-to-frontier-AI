"""Fig 15.2 — 对抗攻击谱：FGSM → PGD → C&W → 物理攻击."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel a: adversarial perturbation cartoon
ax = axes[0]
np.random.seed(7)
# clean image (panda-like blob)
img = np.zeros((64, 64))
y, x = np.mgrid[0:64, 0:64]
img[(x-32)**2 + (y-32)**2 < 400] = 0.5
img[(x-25)**2 + (y-25)**2 < 25] = 0.0  # eye
img[(x-39)**2 + (y-25)**2 < 25] = 0.0  # eye
img += 0.1 * np.random.rand(64, 64)

# Perturbation (small noise pattern)
perturb = 0.02 * np.random.randn(64, 64)

# Adversarial = clean + perturb
adv = img + perturb

ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(a) 对抗样本：人眼看不出差别但模型完全错分",
             fontsize=11, fontweight="bold")

# Three panels: clean, perturb, adv
ax.imshow(img, extent=(0.3, 2.8, 2.5, 5.0), cmap="gray", vmin=0, vmax=1)
ax.text(1.55, 2.0, "原图\nPanda (99%)",
        ha="center", fontsize=10, color=PALETTE["SUCCESS"],
        fontweight="bold")

ax.text(3.5, 3.75, "+", ha="center", fontsize=24, color=PALETTE["INK"],
        fontweight="bold")

ax.imshow(perturb, extent=(4.2, 5.7, 2.5, 5.0), cmap="RdBu", vmin=-0.05, vmax=0.05)
ax.text(4.95, 2.0, "微扰动 ε=0.02\n人眼不可见",
        ha="center", fontsize=10, color=PALETTE["WARN"], fontweight="bold")

ax.text(6.4, 3.75, "=", ha="center", fontsize=24, color=PALETTE["INK"],
        fontweight="bold")

ax.imshow(adv, extent=(7.1, 9.6, 2.5, 5.0), cmap="gray", vmin=0, vmax=1)
ax.text(8.35, 2.0, "对抗样本\nGibbon (95%)",
        ha="center", fontsize=10, color=PALETTE["WARN"], fontweight="bold")

ax.text(5, 0.7,
        "经典案例：Goodfellow 2014, panda → gibbon。\n这种攻击在自动驾驶、人脸识别中是真实威胁。",
        ha="center", fontsize=9, color=PALETTE["INK"], style="italic")

# Panel b: attack spectrum
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) 对抗攻击的强度谱",
             fontsize=11, fontweight="bold")

attacks = [
    ("FGSM (2014)", "单步梯度", "弱", PALETTE["WAVE2"]),
    ("PGD (2017)", "迭代梯度", "中", PALETTE["PRIMARY"]),
    ("C&W (2017)", "优化最小扰动", "强", PALETTE["WAVE3"]),
    ("Universal Pert.", "通用对抗扰动", "强", PALETTE["ACCENT"]),
    ("物理攻击", "贴纸 / 眼镜 / 投影", "强 + 实战", PALETTE["WARN"]),
    ("Jailbreak (LLM)", "Prompt 攻击 LLM", "强 + 文本域", PALETTE["WARN"]),
]
for i, (name, method, strength, col) in enumerate(attacks):
    y = 6.0 - i * 0.9
    bb = FancyBboxPatch((0.4, y), 9.2, 0.7,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor=col, alpha=0.85,
                        edgecolor=PALETTE["INK"], lw=0.4)
    ax.add_patch(bb)
    ax.text(0.7, y + 0.35, name, ha="left", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.text(4.5, y + 0.35, method, ha="left", va="center",
            color="white", fontsize=9, style="italic")
    ax.text(8.5, y + 0.35, strength, ha="left", va="center",
            color="white", fontsize=9, fontweight="bold")

fig.suptitle("Fig 15.2 | 对抗攻击：从学术玩具到自动驾驶 / 人脸识别 / LLM 的真实威胁",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_15_2_adversarial")
print("saved fig_15_2_adversarial")
