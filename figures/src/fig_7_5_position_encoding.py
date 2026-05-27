"""Fig 7.5 — 位置编码：Sinusoidal / RoPE / ALiBi 三种方案的衰减曲线."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2),
                         gridspec_kw={"width_ratios": [1.4, 1]})

# Left panel: attention score vs distance (3 methods)
ax = axes[0]
distances = np.arange(0, 4096)

# Sinusoidal: oscillates, weak distance signal
sinus = 0.5 * np.cos(distances / 50.) * np.exp(-distances / 2000)

# RoPE: gradually decaying oscillation
rope = np.exp(-distances / 1000) * np.cos(distances / 30.) * 0.8 + np.exp(-distances/1500) * 0.2

# ALiBi: linear bias (negative score)
alibi = -distances * 0.0008

# NoPE: no signal (purely attention learns)
nope = np.zeros_like(distances).astype(float) + 0.1 * np.random.RandomState(0).randn(len(distances)) * np.exp(-distances/3000)

ax.plot(distances, sinus, color=PALETTE["WAVE2"], lw=1.5,
        label="Sinusoidal (Vaswani 2017)")
ax.plot(distances, rope, color=PALETTE["PRIMARY"], lw=1.8,
        label="RoPE (Su et al. 2021)")
ax.plot(distances, alibi, color=PALETTE["ACCENT"], lw=1.8,
        label="ALiBi (Press et al. 2022)")
ax.plot(distances, nope, color=PALETTE["MUTED"], lw=1.2,
        label="NoPE (Kazemnejad 2023)", alpha=0.7, linestyle=":")

ax.axhline(0, color=PALETTE["INK"], lw=0.6, zorder=1)
ax.axvline(2048, color=PALETTE["WARN"], lw=0.8, ls="--", alpha=0.6)
ax.text(2048, ax.get_ylim()[1]*0.9, "训练\n最大长度",
        ha="left", va="top", fontsize=8.5, color=PALETTE["WARN"],
        style="italic")

ax.set_xlabel("token 之间的相对距离")
ax.set_ylabel("注意力分数偏置 / 调制")
ax.set_xlim(0, 4096)
ax.set_title("(a) 四种位置编码对 attention 分数的影响", fontsize=11)
ax.legend(loc="lower right", fontsize=8.5)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Right panel: extrapolation comparison
ax = axes[1]

methods = ["Sinusoidal", "Learned\nAbsolute", "RoPE", "RoPE\n+ YaRN", "ALiBi", "NoPE"]
extrap_ratio = [1.5, 1.0, 2.0, 8.0, 16.0, 32.0]  # how many ×training length they extrapolate
colors = [PALETTE["WAVE2"], PALETTE["WAVE1"], PALETTE["PRIMARY"],
          PALETTE["WAVE3"], PALETTE["ACCENT"], PALETTE["MUTED"]]

bars = ax.barh(range(len(methods)), extrap_ratio, color=colors,
               alpha=0.85, edgecolor=PALETTE["INK"], linewidth=0.6)
for i, (m, r) in enumerate(zip(methods, extrap_ratio)):
    ax.text(r + 0.5, i, f"{r}×", va="center", fontsize=9,
            color=PALETTE["INK"], fontweight="bold")

ax.set_yticks(range(len(methods)))
ax.set_yticklabels(methods, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("外推长度 / 训练长度 比值")
ax.set_title("(b) 长度外推能力 (主流报告值)", fontsize=11)
ax.set_xlim(0, 38)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.axvline(1, color=PALETTE["WARN"], lw=0.8, ls="--", alpha=0.6)

# overall title + caption
fig.suptitle("Fig 7.5 | 四种位置编码方案的对比：表达能力 vs 长度外推",
             fontsize=12, fontweight="bold", color=PALETTE["INK"],
             y=1.01)

plt.tight_layout()
save_pub(fig, "fig_7_5_position_encoding")
print("saved fig_7_5_position_encoding")
