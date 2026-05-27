"""Fig 3.3 — 学习率 schedule: warmup / cosine / step decay."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(13, 5))

T = 1000
t = np.arange(T)
peak_lr = 3e-4

# Constant
const = np.full(T, peak_lr)

# Step decay
step = np.full(T, peak_lr)
step[T//3:2*T//3] = peak_lr * 0.1
step[2*T//3:] = peak_lr * 0.01

# Cosine with warmup (Vaswani 2017 → Llama)
warmup = 50
warmup_lr = (t / warmup) * peak_lr
warmup_lr[t >= warmup] = peak_lr
cosine = warmup_lr * np.cos((t - warmup)/(T - warmup) * np.pi/2)**2
cosine[:warmup] = warmup_lr[:warmup]
cosine = np.where(t < warmup, warmup_lr, peak_lr * 0.5*(1 + np.cos(np.pi * (t - warmup) / (T - warmup))))

# Inverse sqrt (original Transformer)
inv_sqrt = peak_lr * np.minimum(1/np.sqrt(np.maximum(t, 1)), t/(warmup * np.sqrt(warmup)))
# normalize
inv_sqrt = inv_sqrt / inv_sqrt.max() * peak_lr

ax.plot(t, const, color=PALETTE["MUTED"], lw=1.5, ls="--",
        label="Constant (基线)", alpha=0.8)
ax.plot(t, step, color=PALETTE["WAVE1"], lw=2, label="Step decay (1990s)")
ax.plot(t, cosine, color=PALETTE["PRIMARY"], lw=2.5,
        label="Cosine + Warmup (当代主流)")
ax.plot(t, inv_sqrt, color=PALETTE["ACCENT"], lw=2,
        label="Inverse Sqrt (Transformer 原版)")

ax.axvline(warmup, color=PALETTE["WARN"], lw=0.8, ls=":")
ax.text(warmup + 10, peak_lr*0.5, "warmup 结束",
        fontsize=8.5, color=PALETTE["WARN"], style="italic")

ax.set_xlabel("训练步数")
ax.set_ylabel("学习率 η_t")
ax.set_title("Fig 3.3 | 学习率 schedule：Warmup + Cosine 是当代 LLM 训练的标配",
             fontsize=12, fontweight="bold")
ax.legend(loc="upper right", fontsize=9.5)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# annotation
ax.text(T*0.5, peak_lr*1.05,
        "▎Warmup 防止训练前期 Adam 二阶矩 v 估计不准导致的不稳定；\n"
        "    Cosine 让学习率平滑衰减，结束时落在 3e-5 附近 → 进入精修阶段。",
        ha="center", va="bottom", fontsize=9, color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.6))

plt.tight_layout()
save_pub(fig, "fig_3_3_lr_schedule")
print("saved fig_3_3_lr_schedule")
