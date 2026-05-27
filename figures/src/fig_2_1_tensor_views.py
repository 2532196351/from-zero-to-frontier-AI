"""Fig 2.1 — 张量的 3 种视角：数据容器 / 函数变换 / 多线性映射."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from style import setup, PALETTE, save_pub

setup()

fig = plt.figure(figsize=(14, 5.5))

# Panel (a): tensor as data container - 3D cube of pixels
ax1 = fig.add_subplot(1, 3, 1, projection="3d")
np.random.seed(0)
# 4x4x3 RGB image cube
nx, ny, nz = 4, 4, 3
xs, ys, zs = np.indices((nx + 1, ny + 1, nz + 1))
colors_rgb = np.zeros((nx, ny, nz, 4))
# fill with deterministic gradient
for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            r = (i / nx) if k == 0 else 0
            g = (j / ny) if k == 1 else 0
            b = ((i+j)/(nx+ny)) if k == 2 else 0
            colors_rgb[i, j, k] = [r + 0.2, g + 0.2, b + 0.2, 0.85]
voxels = np.ones((nx, ny, nz), dtype=bool)
ax1.voxels(voxels, facecolors=colors_rgb, edgecolor=PALETTE["INK"], linewidth=0.3)
ax1.set_title("(a) 数据容器视角\n图像 = [H × W × C] 张量",
              fontsize=11, color=PALETTE["INK"], fontweight="bold", pad=10)
ax1.set_xlabel("H", fontsize=9)
ax1.set_ylabel("W", fontsize=9)
ax1.set_zlabel("C (RGB)", fontsize=9)
ax1.view_init(elev=20, azim=-40)

# Panel (b): tensor as function - matrix transforms a vector field
ax2 = fig.add_subplot(1, 3, 2)
# Original vectors
N = 7
x_grid = np.linspace(-1.5, 1.5, N)
y_grid = np.linspace(-1.5, 1.5, N)
X, Y = np.meshgrid(x_grid, y_grid)
U = X.flatten()
V = Y.flatten()
# Apply transformation [[1.3, 0.4],[0.2, 0.8]]
M = np.array([[1.3, 0.4], [0.2, 0.8]])
transformed = M @ np.vstack([U, V])
U2, V2 = transformed
# Original vectors in muted color
ax2.quiver(U*0, V*0, U, V, angles="xy", scale_units="xy", scale=1,
           color=PALETTE["MUTED"], alpha=0.35, width=0.004, label="原向量 X")
# Transformed vectors in primary
ax2.quiver(U*0, V*0, U2, V2, angles="xy", scale_units="xy", scale=1,
           color=PALETTE["PRIMARY"], alpha=0.85, width=0.005, label="MX")
ax2.set_xlim(-2.5, 2.5)
ax2.set_ylim(-2.5, 2.5)
ax2.set_aspect("equal")
ax2.set_title("(b) 函数变换视角\n矩阵 M = 线性映射",
              fontsize=11, color=PALETTE["INK"], fontweight="bold", pad=10)
ax2.legend(loc="lower right", fontsize=8.5)
ax2.axhline(0, color=PALETTE["INK"], lw=0.5)
ax2.axvline(0, color=PALETTE["INK"], lw=0.5)
ax2.grid(True, color=PALETTE["GRID"], alpha=0.5, lw=0.3)

# Panel (c): multilinear map - tensor T : V × V → V (e.g., bilinear form)
ax3 = fig.add_subplot(1, 3, 3)
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 6)
ax3.axis("off")
ax3.set_title("(c) 多线性映射视角\n张量 = 多个向量空间的桥",
              fontsize=11, color=PALETTE["INK"], fontweight="bold", pad=10)

# central tensor box
ax3.add_patch(FancyBboxPatch((4, 2.5), 2, 1.3,
              boxstyle="round,pad=0.08,rounding_size=0.15",
              facecolor=PALETTE["PRIMARY"], edgecolor=PALETTE["INK"],
              linewidth=0.8, alpha=0.9))
ax3.text(5, 3.15, "T", ha="center", va="center",
         fontsize=22, fontweight="bold", color="white")
ax3.text(5, 2.7, "rank-3 张量", ha="center", va="center",
         fontsize=8, color="white")

# input vectors u, v
for (xpos, label, col) in [(1.5, "u", PALETTE["SUCCESS"]),
                            (1.5, "v", PALETTE["ACCENT"])]:
    pass
# vectors entering
ax3.text(1.6, 4.3, "u ∈ ℝᵐ", ha="center", va="center",
         fontsize=11, color=PALETTE["SUCCESS"], fontweight="bold")
ax3.text(1.6, 1.7, "v ∈ ℝⁿ", ha="center", va="center",
         fontsize=11, color=PALETTE["ACCENT"], fontweight="bold")
# arrows
ax3.annotate("", xy=(4, 3.4), xytext=(2.3, 4.2),
             arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.5))
ax3.annotate("", xy=(4, 2.9), xytext=(2.3, 1.8),
             arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.5))

# output
ax3.text(8.3, 3.15, "T(u, v) ∈ ℝᵖ", ha="center", va="center",
         fontsize=11, color=PALETTE["WAVE3"], fontweight="bold")
ax3.annotate("", xy=(7.4, 3.15), xytext=(6, 3.15),
             arrowprops=dict(arrowstyle="-|>", color=PALETTE["WAVE3"], lw=1.5))

# bottom note
ax3.text(5, 0.7, "线性度：T(a·u, v) = a·T(u, v); T(u₁+u₂, v) = T(u₁, v) + T(u₂, v)",
         ha="center", va="center", fontsize=8.5,
         color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 2.1 | 张量的三种等价视角：同一个对象，三种'读法'",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.02)
plt.tight_layout()
save_pub(fig, "fig_2_1_tensor_views")
print("saved fig_2_1_tensor_views")
