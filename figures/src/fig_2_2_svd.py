"""Fig 2.2 — SVD 几何直觉：旋转-拉伸-旋转的三步分解."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))

# A = U Σ V^T, choose so it visually obvious
# U: rotate by 25°, Σ: scale (1.8, 0.6), V^T: rotate by -40°
theta_V = -40 * np.pi / 180
theta_U = 25 * np.pi / 180
RV = np.array([[np.cos(theta_V), -np.sin(theta_V)],
               [np.sin(theta_V),  np.cos(theta_V)]])
RU = np.array([[np.cos(theta_U), -np.sin(theta_U)],
               [np.sin(theta_U),  np.cos(theta_U)]])
S = np.diag([1.8, 0.6])
A = RU @ S @ RV.T

# Generate unit circle of points
t = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(t), np.sin(t)])
# Two highlighted vectors
e1 = np.array([[1.0], [0.0]])
e2 = np.array([[0.0], [1.0]])

# Stages
stages = [
    ("(a) 原始：单位圆", circle, e1, e2, np.eye(2),
     "你的数据：单位圆 + 两个标准基向量"),
    ("(b) V^T 旋转", RV.T @ circle, RV.T @ e1, RV.T @ e2, RV.T,
     "第 1 步：旋转坐标系（不改形状）"),
    ("(c) Σ 拉伸", S @ RV.T @ circle, S @ RV.T @ e1, S @ RV.T @ e2, S @ RV.T,
     "第 2 步：沿主轴拉伸 (σ1=1.8, σ2=0.6)"),
    ("(d) U 旋转", A @ circle, A @ e1, A @ e2, A,
     "第 3 步：再次旋转（不改形状）"),
]

colors_e = [PALETTE["ACCENT"], PALETTE["SUCCESS"]]
for ax, (title, c, v1, v2, Mfull, sub) in zip(axes, stages):
    ax.plot(c[0], c[1], color=PALETTE["PRIMARY"], lw=2, alpha=0.85)
    ax.fill(c[0], c[1], color=PALETTE["PRIMARY"], alpha=0.12)

    # vectors
    ax.annotate("", xy=(v1[0,0], v1[1,0]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=colors_e[0], lw=2))
    ax.annotate("", xy=(v2[0,0], v2[1,0]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=colors_e[1], lw=2))

    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect("equal")
    ax.axhline(0, color=PALETTE["INK"], lw=0.4)
    ax.axvline(0, color=PALETTE["INK"], lw=0.4)
    ax.grid(True, color=PALETTE["GRID"], alpha=0.5, lw=0.3)
    ax.set_title(title, fontsize=10.5, fontweight="bold",
                 color=PALETTE["INK"])
    ax.text(0, -2.7, sub, ha="center", va="top", fontsize=8.5,
            color=PALETTE["MUTED"], style="italic", transform=ax.transData)

fig.suptitle("Fig 2.2 | SVD: A = UΣV^T 的几何直觉 — 任何线性变换都是「旋转 → 拉伸 → 旋转」",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.04)
plt.tight_layout()
save_pub(fig, "fig_2_2_svd")
print("saved fig_2_2_svd")
