"""Fig 2.3 — 梯度场 + 梯度下降轨迹 (2D 损失曲面)."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()

# Loss: L(x, y) = (x-1)^2 + 3*(y-0.5)^2 + 0.5*sin(2x)
def L(x, y):
    return (x - 1)**2 + 3*(y - 0.5)**2 + 0.5*np.sin(2*x)

def grad(x, y):
    return np.array([2*(x - 1) + np.cos(2*x), 6*(y - 0.5)])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

# Contour + gradient field
ax = axes[0]
xx = np.linspace(-2, 4, 120)
yy = np.linspace(-2, 3, 100)
XX, YY = np.meshgrid(xx, yy)
ZZ = L(XX, YY)
cs = ax.contourf(XX, YY, ZZ, levels=20, cmap="Blues_r", alpha=0.85)
ax.contour(XX, YY, ZZ, levels=15, colors=PALETTE["INK"], linewidths=0.3, alpha=0.4)
plt.colorbar(cs, ax=ax, shrink=0.7).set_label("L(x, y)", fontsize=9)

# Gradient arrows (subsampled)
xxs = np.linspace(-2, 4, 16)
yys = np.linspace(-2, 3, 12)
Xs, Ys = np.meshgrid(xxs, yys)
Gx, Gy = np.zeros_like(Xs), np.zeros_like(Ys)
for i in range(Xs.shape[0]):
    for j in range(Xs.shape[1]):
        g = grad(Xs[i, j], Ys[i, j])
        # negative gradient direction (descent)
        Gx[i, j], Gy[i, j] = -g[0], -g[1]
ax.quiver(Xs, Ys, Gx, Gy, color=PALETTE["WARN"], alpha=0.65, scale=80,
          width=0.0035, headwidth=4)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("(a) 梯度场：每箭头 = -∇L 指向'下坡最陡方向'",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.set_xlim(-2, 4)
ax.set_ylim(-2, 3)

# GD trajectory comparison: high lr vs low lr vs momentum
ax = axes[1]
ax.contour(XX, YY, ZZ, levels=20, colors=PALETTE["MUTED"], linewidths=0.4, alpha=0.5)

# Plain GD
def gd(lr, steps=40, start=(3.5, 2.5)):
    path = [np.array(start, dtype=float)]
    for _ in range(steps):
        p = path[-1]
        path.append(p - lr * grad(*p))
    return np.array(path)

# Momentum (heavy ball)
def momentum(lr, beta=0.85, steps=40, start=(3.5, 2.5)):
    path = [np.array(start, dtype=float)]
    v = np.zeros(2)
    for _ in range(steps):
        p = path[-1]
        v = beta * v - lr * grad(*p)
        path.append(p + v)
    return np.array(path)

paths = [
    (gd(0.04, 60), "学习率 0.04 (太小，慢)", PALETTE["WAVE2"], "-"),
    (gd(0.25, 30), "学习率 0.25 (恰当)", PALETTE["PRIMARY"], "-"),
    (gd(0.45, 25), "学习率 0.45 (太大，震荡)", PALETTE["WARN"], "--"),
    (momentum(0.15, 0.85, 30), "Momentum (lr 0.15, β=0.85)", PALETTE["SUCCESS"], "-"),
]
for p, label, col, ls in paths:
    ax.plot(p[:, 0], p[:, 1], color=col, lw=1.8,
            marker="o", markersize=3, alpha=0.85, label=label, linestyle=ls)
    ax.plot(p[0, 0], p[0, 1], color=col, marker="*", markersize=12, zorder=5)

# Mark global minimum
ax.plot(1.0 + 0.05, 0.5, "k*", markersize=14, label="近似最优", color="black")

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("(b) 不同优化器的下降轨迹",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])
ax.legend(loc="upper left", fontsize=8.5)
ax.set_xlim(-1.5, 4)
ax.set_ylim(-1, 3)
ax.grid(True, color=PALETTE["GRID"], alpha=0.5, lw=0.3)

fig.suptitle("Fig 2.3 | 梯度告诉你'往哪走'，学习率决定'走多远'",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.02)
plt.tight_layout()
save_pub(fig, "fig_2_3_gradient")
print("saved fig_2_3_gradient")
