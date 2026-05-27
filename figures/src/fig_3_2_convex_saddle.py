"""Fig 3.2 — 凸 vs 非凸 + 鞍点示意."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig = plt.figure(figsize=(15, 5))

# Panel a: convex bowl
ax = fig.add_subplot(1, 3, 1, projection="3d")
x = np.linspace(-2, 2, 60)
y = np.linspace(-2, 2, 60)
X, Y = np.meshgrid(x, y)
Z = X**2 + Y**2
ax.plot_surface(X, Y, Z, cmap="Greens_r", alpha=0.8, edgecolor="none",
                rstride=2, cstride=2)
ax.set_title("(a) 凸函数 (convex)\n唯一全局最优",
             fontsize=11, fontweight="bold")
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.view_init(elev=25, azim=-50)

# Panel b: non-convex with multiple minima
ax = fig.add_subplot(1, 3, 2, projection="3d")
Z = (X**2 + Y - 4)**2/8 + (X + Y**2 - 4)**2/8  # 4 local min
ax.plot_surface(X, Y, Z, cmap="Oranges_r", alpha=0.8, edgecolor="none",
                rstride=2, cstride=2)
ax.set_title("(b) 非凸 (non-convex)\n多局部最优",
             fontsize=11, fontweight="bold")
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.view_init(elev=25, azim=-50)

# Panel c: saddle point
ax = fig.add_subplot(1, 3, 3, projection="3d")
Z = X**2 - Y**2
ax.plot_surface(X, Y, Z, cmap="Purples_r", alpha=0.8, edgecolor="none",
                rstride=2, cstride=2)
# mark saddle
ax.scatter([0], [0], [0], color=PALETTE["WARN"], s=120,
           edgecolors=PALETTE["INK"], linewidths=1.5, zorder=5)
ax.set_title("(c) 鞍点 (saddle)\n一方向凸/另一方向凹",
             fontsize=11, fontweight="bold")
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.view_init(elev=22, azim=-55)

fig.suptitle("Fig 3.2 | 凸 → 非凸 → 鞍点：深度学习损失曲面的真实复杂度",
             fontsize=12, fontweight="bold", y=1.02)
fig.text(0.5, -0.02,
         "凸优化有完美数学理论，深度学习几乎都是非凸；鞍点 (高维中数量远超局部最优) 是 SGD 的真正敌人。",
         ha="center", va="top", fontsize=10, color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_3_2_convex_saddle")
print("saved fig_3_2_convex_saddle")
