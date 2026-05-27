"""Fig 8.2 — 预训练数据清洗 pipeline：从原始爬虫到 high-quality token 的漏斗."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                         gridspec_kw={"width_ratios": [1.6, 1]})

# Panel (a): funnel of data filtering
ax = axes[0]
stages = [
    ("原始爬虫", 100, 100, "Common Crawl 250TB", PALETTE["MUTED"]),
    ("语言识别 + 去重 (MinHash/SimHash)", 92, 30, "150TB → 50TB", PALETTE["WAVE2"]),
    ("质量打分 (kenLM / classifier)", 85, 18, "30TB → 12TB", PALETTE["PRIMARY"]),
    ("安全过滤 (毒性/PII/版权)", 75, 14, "10TB", PALETTE["WARN"]),
    ("数据混合 + 学科平衡", 65, 12, "+ 代码 / 数学 / 多语言", PALETTE["ACCENT"]),
    ("最终 token 化", 50, 10, "~10-15 T tokens", PALETTE["SUCCESS"]),
]

y_top = 11
for i, (name, w_pct, h_y, info, col) in enumerate(stages):
    y = y_top - i * 1.7
    # funnel trapezoid
    w_top = w_pct / 100 * 8
    if i + 1 < len(stages):
        w_bot = stages[i+1][1] / 100 * 8
    else:
        w_bot = w_top * 0.7
    cx = 4
    pts = np.array([
        [cx - w_top/2, y + 0.85],
        [cx + w_top/2, y + 0.85],
        [cx + w_bot/2, y - 0.85],
        [cx - w_bot/2, y - 0.85],
    ])
    poly = Polygon(pts, facecolor=col, edgecolor=PALETTE["INK"],
                   linewidth=0.7, alpha=0.88)
    ax.add_patch(poly)
    ax.text(cx, y, name, ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")
    # info on right
    ax.text(9, y, info, ha="left", va="center",
            fontsize=9, color=PALETTE["INK"], style="italic")

ax.set_xlim(-1, 13.5)
ax.set_ylim(-1, 12.5)
ax.set_title("(a) 数据清洗漏斗：250 TB → 10 T tokens",
             fontsize=11.5, fontweight="bold", color=PALETTE["INK"])
ax.axis("off")

# Panel (b): quality scoring distribution
ax = axes[1]
np.random.seed(7)
# Synthetic quality score distribution (skewed toward low)
scores = np.concatenate([
    np.random.beta(1.5, 6, 5000) * 100,
    np.random.beta(4, 4, 2000) * 100 + 10,
])
ax.hist(scores, bins=40, color=PALETTE["PRIMARY"], alpha=0.7,
        edgecolor=PALETTE["INK"], linewidth=0.3)
ax.axvline(50, color=PALETTE["WARN"], lw=2, linestyle="--",
           label="质量阈值 (典型)")
ax.fill_betweenx([0, 600], 50, 100,
                  color=PALETTE["SUCCESS"], alpha=0.15)
ax.text(75, 480, "保留\n(高质量)", ha="center", va="center",
        fontsize=10, color=PALETTE["SUCCESS"], fontweight="bold")
ax.text(25, 480, "丢弃", ha="center", va="center",
        fontsize=10, color=PALETTE["WARN"], fontweight="bold")

ax.set_xlabel("质量得分 (kenLM / classifier 输出)")
ax.set_ylabel("token 数 (M)")
ax.set_title("(b) 典型质量分布：~70% 数据被丢弃",
             fontsize=11.5, fontweight="bold", color=PALETTE["INK"])
ax.legend(fontsize=9)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 8.2 | 预训练数据清洗 pipeline：质量 > 数量",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], y=1.01)
plt.tight_layout()
save_pub(fig, "fig_8_2_data_pipeline")
print("saved fig_8_2_data_pipeline")
