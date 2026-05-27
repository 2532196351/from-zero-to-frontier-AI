"""Fig 12.5 — Diffusion 三视角：SDE / ODE / Flow Matching."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))

# Panel (a): Forward + Reverse process
ax = axes[0, 0]
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

# Forward: x_0 → noise
np.random.seed(11)
n_pts = 8
xs = np.linspace(0.5, 11.5, n_pts)
ax.text(0.5, 4.5, "(a) 正向: 数据 → 噪声  (加噪)  /  反向: 噪声 → 数据  (去噪)",
        ha="left", va="bottom", fontsize=11, fontweight="bold",
        color=PALETTE["INK"])

# Generate progressive noise patches
for i, x in enumerate(xs):
    bb = FancyBboxPatch((x - 0.4, 2.0), 0.8, 0.8,
                        boxstyle="round,pad=0.02,rounding_size=0.04",
                        facecolor=PALETTE["WAVE2"], alpha=1 - i/n_pts * 0.9,
                        edgecolor=PALETTE["INK"], linewidth=0.5)
    ax.add_patch(bb)
    # add increasing noise dots
    n_dots = i * 6
    if n_dots > 0:
        dx = np.random.uniform(-0.35, 0.35, n_dots)
        dy = np.random.uniform(-0.35, 0.35, n_dots) + 2.4
        ax.scatter(x + dx, dy, color=PALETTE["WARN"], s=5, alpha=0.8)
    ax.text(x, 1.5, f"t={i/(n_pts-1):.2f}", ha="center", va="center",
            fontsize=8, color=PALETTE["MUTED"])

# arrows
ax.annotate("", xy=(11, 3.5), xytext=(1, 3.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.5))
ax.text(6, 3.7, "正向 (forward, 无参数)", ha="center", va="center",
        fontsize=9, color=PALETTE["WARN"], fontweight="bold")

ax.annotate("", xy=(1, 0.9), xytext=(11, 0.9),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["PRIMARY"], lw=1.5))
ax.text(6, 0.7, "反向 (reverse, 学一个去噪网络 ε_θ)", ha="center", va="center",
        fontsize=9, color=PALETTE["PRIMARY"], fontweight="bold")

# Panel (b): SDE view
ax = axes[0, 1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(b) SDE 视角 (Song & Ermon)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

ax.text(5, 4.0, "Forward SDE:",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["WARN"])
ax.text(5, 3.4,
        r"$dx = f(x, t)\,dt + g(t)\,dW_t$",
        ha="center", va="center", fontsize=12, color=PALETTE["INK"])

ax.text(5, 2.6, "Reverse-time SDE:",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["PRIMARY"])
ax.text(5, 1.8,
        r"$dx = [f(x,t) - g(t)^2 \nabla_x \log p_t(x)]\,dt + g(t)\,d\bar{W}_t$",
        ha="center", va="center", fontsize=11.5, color=PALETTE["INK"])

ax.text(5, 0.7,
        "需要 score $\\nabla_x \\log p_t(x)$ → 用神经网络拟合",
        ha="center", va="center", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Panel (c): ODE view (probability flow)
ax = axes[1, 0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(c) ODE 视角 (Probability Flow)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

ax.text(5, 4.0, "Probability Flow ODE:",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(5, 3.3,
        r"$dx = \left[f(x,t) - \frac{1}{2}g(t)^2 \nabla_x \log p_t(x)\right]\,dt$",
        ha="center", va="center", fontsize=11.5, color=PALETTE["INK"])

ax.text(5, 2.2, "✓ 确定性轨迹 (无随机)\n✓ 可逆 → 像 Flow\n✓ 高阶求解器 (DDIM, DPM-Solver) → 更少步数",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

# Panel (d): Flow Matching view
ax = axes[1, 1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("(d) Flow Matching 视角 (Lipman 2023)",
             fontsize=11, fontweight="bold", color=PALETTE["INK"])

ax.text(5, 4.0, "直接学速度场 v_θ:",
        ha="center", va="center", fontsize=10,
        fontweight="bold", color=PALETTE["ACCENT"])
ax.text(5, 3.3,
        r"$L_{FM} = \mathbb{E}_{t, x_t}\|v_\theta(x_t, t) - u_t(x_t)\|^2$",
        ha="center", va="center", fontsize=11.5, color=PALETTE["INK"])

ax.text(5, 2.0, "✓ 不需要 score → 数学更直观\n"
                "✓ 训练简单：MSE 回归\n"
                "✓ 与 Diffusion 等价但更通用\n"
                "✓ Sora, Stable Diffusion 3 用此",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_DIVE"],
                  edgecolor=PALETTE["ACCENT"], linewidth=1))

fig.suptitle("Fig 12.5 | Diffusion 模型的三种数学视角：殊途同归",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_12_5_diffusion")
print("saved fig_12_5_diffusion")
