"""Fig 4.2 — SVM 最大间隔 + 支持向量."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
np.random.seed(7)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Generate linearly separable 2D data
n = 30
class_a = np.random.randn(n, 2) * 0.5 + np.array([2, 2])
class_b = np.random.randn(n, 2) * 0.5 + np.array([-2, -2])

# Panel a: multiple separating lines (the dilemma)
ax = axes[0]
ax.scatter(class_a[:, 0], class_a[:, 1], c=PALETTE["PRIMARY"], s=50,
           edgecolors=PALETTE["INK"], lw=0.4, label="Class +1")
ax.scatter(class_b[:, 0], class_b[:, 1], c=PALETTE["ACCENT"], s=50,
           edgecolors=PALETTE["INK"], lw=0.4, label="Class -1")

# multiple candidate lines
xs = np.linspace(-4, 4, 100)
candidates = [
    (-1.0, 0.5, PALETTE["MUTED"], "candidate 1"),
    (-1.2, -0.2, PALETTE["MUTED"], "candidate 2"),
    (-0.9, -0.3, PALETTE["MUTED"], "candidate 3"),
]
for slope, intercept, col, lab in candidates:
    ys = slope * xs + intercept
    ax.plot(xs, ys, color=col, lw=1.2, alpha=0.6, ls="--")

ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
ax.set_title("(a) 多条线都能分开 → 选哪条？",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.set_aspect("equal")

# Panel b: SVM max margin + support vectors
ax = axes[1]
ax.scatter(class_a[:, 0], class_a[:, 1], c=PALETTE["PRIMARY"], s=50,
           edgecolors=PALETTE["INK"], lw=0.4, label="Class +1")
ax.scatter(class_b[:, 0], class_b[:, 1], c=PALETTE["ACCENT"], s=50,
           edgecolors=PALETTE["INK"], lw=0.4, label="Class -1")

# optimal margin line
slope, intercept = -1.0, 0.0
ys = slope * xs + intercept
ax.plot(xs, ys, color=PALETTE["SUCCESS"], lw=2.5, label="Decision boundary")

# margin lines
margin = 1.5
ax.plot(xs, slope*xs + intercept + margin, color=PALETTE["SUCCESS"],
        lw=1, ls="--", alpha=0.6)
ax.plot(xs, slope*xs + intercept - margin, color=PALETTE["SUCCESS"],
        lw=1, ls="--", alpha=0.6)
ax.fill_between(xs, slope*xs + intercept - margin, slope*xs + intercept + margin,
                color=PALETTE["SUCCESS"], alpha=0.1, label="Margin")

# highlight support vectors (closest points to margin lines)
sv_indices_a = []
sv_indices_b = []
for i in range(n):
    if class_a[i].dot([slope*-1, 1]) + intercept >= margin - 0.5:
        sv_indices_a.append(i)
    if -(class_b[i].dot([slope*-1, 1]) + intercept) >= margin - 0.5:
        sv_indices_b.append(i)
# manually pick a few that look closest
for x_pt, y_pt in [(1.4, 0.7), (1.0, 1.1)]:
    ax.scatter([x_pt], [y_pt], s=240, facecolors='none',
               edgecolors=PALETTE["WARN"], lw=2, zorder=5)
for x_pt, y_pt in [(-1.4, -0.7), (-1.0, -1.1)]:
    ax.scatter([x_pt], [y_pt], s=240, facecolors='none',
               edgecolors=PALETTE["WARN"], lw=2, zorder=5)

ax.text(2.5, -3.5, "○ 圈出的 = Support Vectors\n(只有这些点决定边界)",
        fontsize=9, color=PALETTE["WARN"], fontweight="bold")

ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
ax.set_title("(b) SVM：最大间隔 + Support Vectors",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.set_aspect("equal")

fig.suptitle("Fig 4.2 | SVM 的几何直觉：最大化两类之间的'安全距离'",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_4_2_svm")
print("saved fig_4_2_svm")
