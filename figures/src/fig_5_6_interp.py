"""Fig 5.6 — 可解释性工具：Grad-CAM / Integrated Gradients / SHAP."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Common input "image"
np.random.seed(7)
img = np.random.rand(28, 28) * 0.3
# add a "cat-like" pattern in center
img[10:18, 10:18] += np.random.rand(8, 8) * 0.7

# (a) Grad-CAM heatmap
ax = axes[0]
ax.imshow(img, cmap="gray", alpha=0.7)
# overlay heatmap focusing on center
heat = np.zeros_like(img)
for i in range(28):
    for j in range(28):
        d = np.sqrt((i-13)**2 + (j-13)**2)
        heat[i, j] = np.exp(-d/4)
ax.imshow(heat, cmap="hot", alpha=0.5)
ax.set_title("(a) Grad-CAM\nCNN 特征图上的梯度加权",
             fontsize=11, fontweight="bold")
ax.axis("off")
ax.text(0.5, -0.12,
        "用最后 conv 层激活 + 梯度算热力图\n→ 显示模型'看哪里'决策",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9, color=PALETTE["INK"], style="italic")

# (b) Integrated Gradients - pixel-level attribution
ax = axes[1]
ax.imshow(img, cmap="gray", alpha=0.6)
# IG attribution: per-pixel importance
ig = np.zeros_like(img)
for i in range(10, 18):
    for j in range(10, 18):
        ig[i, j] = img[i, j] * 0.8
# sparser, dot-based
ax.imshow(ig, cmap="Blues", alpha=0.65)
ax.set_title("(b) Integrated Gradients\n积分路径下的像素贡献",
             fontsize=11, fontweight="bold")
ax.axis("off")
ax.text(0.5, -0.12,
        "从 baseline 到 input 沿路径积分梯度\n→ 公理化的像素重要性",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9, color=PALETTE["INK"], style="italic")

# (c) SHAP - feature attribution bar
ax = axes[2]
ax.set_xlim(-1, 2); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(c) SHAP\nShapley 值的特征贡献",
             fontsize=11, fontweight="bold")

features = ["年龄=45", "BMI=28", "血压=130", "胆固醇=220",
            "吸烟=否", "家族史=有", "运动=低"]
shap_vals = [0.18, 0.12, 0.08, 0.05, -0.03, 0.22, -0.10]
y_pos = np.arange(len(features))[::-1]
colors = [PALETTE["WARN"] if v > 0 else PALETTE["SUCCESS"] for v in shap_vals]
ax.barh(y_pos + 0.5, shap_vals, height=0.5, color=colors,
        alpha=0.85, edgecolor=PALETTE["INK"], lw=0.4)
ax.axvline(0, color=PALETTE["INK"], lw=0.8)
for y, v, n in zip(y_pos, shap_vals, features):
    ax.text(-0.05 if v > 0 else 0.05, y + 0.5, n,
            ha="right" if v > 0 else "left", va="center",
            fontsize=8.5, color=PALETTE["INK"])
    ax.text(v + (0.02 if v > 0 else -0.02), y + 0.5, f"{v:+.2f}",
            ha="left" if v > 0 else "right", va="center",
            fontsize=8, color=colors[len(features) - 1 - int(y)],
            fontweight="bold")
ax.text(0, -0.5, "← 降低风险 | 提升风险 →",
        ha="center", va="center", fontsize=8,
        color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 5.6 | 三种主流可解释性工具：Grad-CAM / IG / SHAP",
             fontsize=12, fontweight="bold", y=1.03)
plt.tight_layout()
save_pub(fig, "fig_5_6_interp")
print("saved fig_5_6_interp")
