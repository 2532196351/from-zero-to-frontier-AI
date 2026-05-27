"""Fig 13.4 — PPO clipping 损失曲线."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(11, 5.5))

# ρ = π_new / π_old, A > 0 case
rho = np.linspace(0, 2.5, 500)
eps = 0.2

# vanilla PG surrogate (A>0)
adv_pos = 1.0
vanilla_pos = rho * adv_pos

# clipped (A>0): min(ρ·A, clip(ρ, 1-ε, 1+ε)·A)
clipped_pos = np.minimum(rho * adv_pos,
                          np.clip(rho, 1-eps, 1+eps) * adv_pos)

# vanilla PG surrogate (A<0)
adv_neg = -1.0
vanilla_neg = rho * adv_neg

# clipped (A<0): max for negative
clipped_neg = np.maximum(rho * adv_neg,
                          np.clip(rho, 1-eps, 1+eps) * adv_neg)

ax.plot(rho, vanilla_pos, color=PALETTE["WAVE2"], lw=1.5, ls="--",
        label="Vanilla A>0 (无 clip)", alpha=0.7)
ax.plot(rho, clipped_pos, color=PALETTE["SUCCESS"], lw=2.5,
        label="PPO Clipped A>0")

ax.plot(rho, vanilla_neg, color=PALETTE["WAVE1"], lw=1.5, ls="--",
        label="Vanilla A<0 (无 clip)", alpha=0.7)
ax.plot(rho, clipped_neg, color=PALETTE["WARN"], lw=2.5,
        label="PPO Clipped A<0")

# clipping zones
ax.axvspan(1-eps, 1+eps, color=PALETTE["BOX_INTU"], alpha=0.3)
ax.axvline(1, color=PALETTE["INK"], lw=0.6, ls=":", alpha=0.5)
ax.axvline(1-eps, color=PALETTE["MUTED"], lw=0.8, ls=":", alpha=0.7)
ax.axvline(1+eps, color=PALETTE["MUTED"], lw=0.8, ls=":", alpha=0.7)

ax.text(1, 2.8, "trust\nregion\n[1-ε, 1+ε]",
        ha="center", fontsize=8.5, color=PALETTE["SUCCESS"],
        fontweight="bold")

# annotations
ax.annotate("clipped: 防止 ρ\n变化过大",
            xy=(1.7, 1.2), xytext=(2.0, 2.2),
            fontsize=9, color=PALETTE["SUCCESS"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1))

ax.annotate("clipped: 防止 ρ\n下降过快",
            xy=(0.5, -0.5), xytext=(0.1, -2.0),
            fontsize=9, color=PALETTE["WARN"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1))

ax.axhline(0, color=PALETTE["INK"], lw=0.5)
ax.set_xlabel(r"$\rho = \pi_{new}/\pi_{old}$")
ax.set_ylabel("PPO Surrogate Loss")
ax.set_title("Fig 13.4 | PPO Clipping：把策略变化锁在信任域 [1−ε, 1+ε] (ε=0.2)",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=9.5)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

ax.text(0.5, -2.8,
        "PPO 的核心创新：用 clip 实现简单的'信任域'，比 TRPO 的二阶法快 + 稳",
        ha="center", fontsize=9.5, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_13_4_ppo_clip")
print("saved fig_13_4_ppo_clip")
