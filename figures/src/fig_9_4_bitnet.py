"""Fig 9.4 — BitNet b1.58 三值权重 + 推理 FLOP 节省."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel a: weight distribution comparison
ax = axes[0]
np.random.seed(2)

precisions = [
    ("FP32", 32, np.random.randn(200), PALETTE["WAVE1"]),
    ("FP16/BF16", 16, np.random.randn(200), PALETTE["WAVE2"]),
    ("INT8", 8, np.round(np.random.randn(200) * 64), PALETTE["PRIMARY"]),
    ("INT4 / GPTQ", 4, np.round(np.random.randn(200) * 4), PALETTE["WAVE3"]),
    ("BitNet b1.58", 1.58, np.random.choice([-1, 0, 1], 200, p=[0.35, 0.3, 0.35]),
     PALETTE["ACCENT"]),
]

for i, (name, bits, vals, col) in enumerate(precisions):
    y = 4.5 - i * 0.9
    ax.hist(vals, bins=30, density=True,
            bottom=y, color=col, alpha=0.7,
            edgecolor=PALETTE["INK"], lw=0.2)
    ax.text(-5, y + 0.15, name, ha="right", va="center",
            fontsize=10, color=col, fontweight="bold")
    ax.text(5, y + 0.15, f"{bits} bits", ha="left", va="center",
            fontsize=9, color=PALETTE["MUTED"])

ax.set_xlim(-6, 7.5)
ax.set_ylim(-0.5, 5.5)
ax.set_xlabel("权重值")
ax.set_title("(a) 权重精度演进：FP32 → BitNet b1.58 (三值)",
             fontsize=11, fontweight="bold")
ax.set_yticks([])

# Panel b: memory/speed savings
ax = axes[1]
methods = ["FP32", "FP16", "INT8", "INT4", "BitNet"]
mem_GB = [280, 140, 70, 35, 11]  # 70B model
speed_x = [1, 2, 4, 8, 30]  # relative inference speed
colors = [PALETTE["WAVE1"], PALETTE["WAVE2"], PALETTE["PRIMARY"],
          PALETTE["WAVE3"], PALETTE["ACCENT"]]

x_pos = np.arange(len(methods))
width = 0.35

ax.bar(x_pos - width/2, mem_GB, width, color=colors, alpha=0.7,
       edgecolor=PALETTE["INK"], lw=0.4, label="内存 (GB)")
ax2 = ax.twinx()
ax2.bar(x_pos + width/2, speed_x, width, color=colors, alpha=0.95,
        edgecolor=PALETTE["INK"], lw=0.4, label="推理速度 (×)")

ax.set_xticks(x_pos)
ax.set_xticklabels(methods, fontsize=10)
ax.set_ylabel("70B 模型权重内存 (GB)", color=PALETTE["PRIMARY"])
ax2.set_ylabel("推理速度 (FP32=1×)", color=PALETTE["ACCENT"])
ax.set_title("(b) 70B 模型内存 vs 推理速度",
             fontsize=11, fontweight="bold")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax2.spines["top"].set_visible(False)

for x, m in zip(x_pos - width/2, mem_GB):
    ax.text(x, m + 5, f"{m}", ha="center", fontsize=8.5,
            color=PALETTE["INK"], fontweight="bold")
for x, s in zip(x_pos + width/2, speed_x):
    ax2.text(x, s + 0.5, f"{s}×", ha="center", fontsize=8.5,
             color=PALETTE["INK"], fontweight="bold")

fig.suptitle("Fig 9.4 | BitNet b1.58 (Wang 2024)：用 log₂(3)≈1.58 bits 存权重，速度 30×",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_9_4_bitnet")
print("saved fig_9_4_bitnet")
