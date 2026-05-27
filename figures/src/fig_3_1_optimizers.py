"""Fig 3.1 — 损失曲面 3D + GD / SGD / Adam 三种下降轨迹叠加."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
np.random.seed(42)

# Loss: Rosenbrock-like with multiple saddles
def L(x, y):
    return 0.5*(x**2) + 0.5*(y**2) + 0.4*np.sin(2*x)*np.cos(y) + 0.1*x*y

def grad(x, y):
    gx = x + 0.8*np.cos(2*x)*np.cos(y) + 0.1*y
    gy = y - 0.4*np.sin(2*x)*np.sin(y) + 0.1*x
    return np.array([gx, gy])

fig = plt.figure(figsize=(14, 6))
# Panel a: 3D surface
ax = fig.add_subplot(1, 2, 1, projection="3d")
xx = np.linspace(-2.5, 2.5, 80)
yy = np.linspace(-2.5, 2.5, 80)
X, Y = np.meshgrid(xx, yy)
Z = L(X, Y)
ax.plot_surface(X, Y, Z, cmap="Blues_r", alpha=0.7, edgecolor="none",
                rstride=2, cstride=2)
ax.contour(X, Y, Z, zdir="z", offset=Z.min(), levels=12, cmap="Blues_r", alpha=0.5)
ax.set_xlabel("θ₁"); ax.set_ylabel("θ₂"); ax.set_zlabel("Loss")
ax.set_title("(a) 损失曲面 3D", fontsize=11, fontweight="bold")
ax.view_init(elev=30, azim=-50)

# Panel b: trajectories overlaid on contour
ax = fig.add_subplot(1, 2, 2)
cs = ax.contourf(X, Y, Z, levels=18, cmap="Blues_r", alpha=0.7)
ax.contour(X, Y, Z, levels=12, colors=PALETTE["INK"], linewidths=0.3, alpha=0.4)

def gd(lr, steps=50, start=(2.3, 2.0), noise=0):
    path = [np.array(start, dtype=float)]
    for _ in range(steps):
        p = path[-1]
        n = noise * np.random.randn(2)
        path.append(p - lr * (grad(*p) + n))
    return np.array(path)

def adam(lr, steps=50, start=(2.3, 2.0), b1=0.9, b2=0.999, eps=1e-8):
    path = [np.array(start, dtype=float)]
    m = np.zeros(2); v = np.zeros(2)
    for t in range(1, steps+1):
        p = path[-1]
        g = grad(*p)
        m = b1*m + (1-b1)*g
        v = b2*v + (1-b2)*g*g
        mh = m / (1 - b1**t)
        vh = v / (1 - b2**t)
        path.append(p - lr * mh / (np.sqrt(vh) + eps))
    return np.array(path)

paths = [
    (gd(0.10, 60), "GD (lr=0.10)", PALETTE["WAVE2"], "-"),
    (gd(0.10, 60, noise=0.3), "SGD (lr=0.10, σ=0.3)", PALETTE["PRIMARY"], "-"),
    (adam(0.20, 60), "Adam (lr=0.20)", PALETTE["ACCENT"], "-"),
]
for p, lab, col, ls in paths:
    ax.plot(p[:, 0], p[:, 1], color=col, lw=1.8, ls=ls,
            marker="o", markersize=3.5, alpha=0.9, label=lab)
    ax.plot(p[0, 0], p[0, 1], color=col, marker="*", markersize=14, zorder=5)

ax.set_xlabel("θ₁"); ax.set_ylabel("θ₂")
ax.set_title("(b) 三种优化器轨迹 (★ 起点)",
             fontsize=11, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)

fig.suptitle("Fig 3.1 | GD 直线下降 / SGD 抖动 / Adam 自适应步长",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_3_1_optimizers")
print("saved fig_3_1_optimizers")
